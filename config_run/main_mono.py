"""Train and evaluate one ChairMan policy with Stable Baselines3 PPO."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import re

import torch
import yaml
from loguru import logger as log
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed

from metasim.cfg.scenario import ScenarioCfg
from metasim.wrapper.gym_vec_env import MetaSimVecEnv

if __package__:
    from .main_multi import get_cameras_from_config, get_sensors_from_config
    from .SB3_chairman_mono_env import ChairmanMonoVecEnv, configure_task_rewards
    from .separate_evaluation import evaluate_rollouts, save_evaluation
    from .stage_diagnostics import save_stage_diagnostics
else:
    from main_multi import get_cameras_from_config, get_sensors_from_config
    from SB3_chairman_mono_env import ChairmanMonoVecEnv, configure_task_rewards
    from separate_evaluation import evaluate_rollouts, save_evaluation
    from stage_diagnostics import save_stage_diagnostics


def load_config(name):
    configs = Path(__file__).parent / "configs"
    path = Path(name)
    if not path.is_file():
        path = configs / path.with_suffix(".yaml")
    with (configs / "chairman_mono" / "common.yaml").open(encoding="utf-8") as stream:
        defaults = yaml.safe_load(stream)
    with path.open(encoding="utf-8") as stream:
        overrides = yaml.safe_load(stream)
    config = {**defaults, **overrides}
    config["reward_weights"] = {**defaults["reward_weights"], **overrides.get("reward_weights", {})}
    delta_overrides = overrides.get("action_delta", {})
    config["action_delta"] = {
        group: {**defaults["action_delta"].get(group, {}), **delta_overrides.get(group, {})}
        for group in (defaults["action_delta"] | delta_overrides)
    }
    if config["train_or_eval"] != "train":
        config.setdefault("num_eval_stages", config.get("eval_goal_stage") or 6)
    return config


def build_env(config):
    if config.get("task") != "chairmanseparate":
        raise ValueError("ChairMan mono uses task: chairmanseparate")
    if config["robots"] != ["g1_with_hands"] or config.get("fix_base_link", False):
        raise ValueError("ChairMan mono requires a mobile g1_with_hands")
    mode = config["train_or_eval"]
    start = config.get("eval_start_stage") if mode != "train" else None
    goal = config.get("eval_goal_stage") if mode != "train" else None
    if start is not None and (type(start) is not int or not 0 <= start <= 5):
        raise ValueError("eval_start_stage must be an integer from 0 to 5 or null")
    if goal is not None and (type(goal) is not int or not (start or 0) < goal <= 6):
        raise ValueError("eval_goal_stage must be above eval_start_stage and at most 6")

    scenario = ScenarioCfg(
        task=config["task"], robots=list(config["robots"]), sim=config["sim"],
        num_envs=int(config["num_envs"]), headless=bool(config["headless"]),
        render_ground=bool(config.get("render_ground", True)),
        try_add_table=bool(config.get("try_add_table", config["add_table"])),
        sensors=get_sensors_from_config(config.get("sensors", {})),
        cameras=get_cameras_from_config(config.get("cameras", {})),
        force=bool(config.get("force", False)),
        force_x_min=float(config.get("force_x_min", 0)), force_x_max=float(config.get("force_x_max", 0)),
        force_y_min=float(config.get("force_y_min", 0)), force_y_max=float(config.get("force_y_max", 0)),
    )
    scenario.env_spacing = float(config["env_spacing"])
    scenario.robots[0].fix_base_link = False
    task = scenario.task
    task.randomization_seed = int(config["seed"])
    task.decimation = int(config["decimation"])
    task.reset_to_stage0 = bool(config["reset_to_stage0"])
    task.use_snapshot_curriculum = bool(config["use_snapshot_curriculum"])
    task.snapshot_save_probability = float(config["snapshot_save_probability"])
    task.eval_start_stage = start
    task.eval_goal_stage = goal
    task.curriculum_max_stage = None if goal is None else goal - 1
    task.collect_stage_diagnostics = mode in ("eval", "eval_ppo")
    task.log_termination_reasons = bool(config.get("log_termination_reasons", True))
    task.verbose_motion_diagnostics = bool(config.get("verbose_motion_diagnostics", False))
    task.visualize_reach_waypoints = bool(config.get("visualize_reach_waypoints", False))
    task.visualize_center_of_mass = bool(config.get("visualize_center_of_mass", False))
    configure_task_rewards(task, config["reward_weights"])

    base = MetaSimVecEnv(scenario, task_name=config["task"], num_envs=scenario.num_envs, sim=config["sim"])
    try:
        return ChairmanMonoVecEnv(base, config["action_delta"])
    except Exception:
        base.close()
        raise


def log_stage_transitions(infos):
    transitions = Counter((info["stage_before"], info["stage_after"]) for info in infos
                          if info.get("stage_changed"))
    for (before, after), count in sorted(transitions.items()):
        log.info("Stage {} -> {} in {} environments", before, after, count)


class TrainingMetrics(BaseCallback):
    def __init__(self, env, config):
        super().__init__()
        self.mono_env = env
        self.log_transitions = bool(config["log_stage_transitions"])
        self.reward_names = {name for name, weight in config["reward_weights"].items() if float(weight)}

    def _on_rollout_start(self):
        self.reward_sums = {}
        self.steps = 0

    def _on_step(self):
        self.steps += 1
        for name, term in self.mono_env.last_reward_terms.items():
            if name in self.reward_names or name.startswith("PolicyDeltaAction/"):
                self.reward_sums[name] = self.reward_sums.get(name, 0.0) + term.mean()
        if self.log_transitions:
            log_stage_transitions(self.locals["infos"])
        return True

    def _on_rollout_end(self):
        if self.reward_sums:
            means = (torch.stack(tuple(self.reward_sums.values())) / self.steps).cpu().tolist()
            for name, value in zip(self.reward_sums, means):
                self.logger.record(f"reward/{name}", value)


def train(config, env):
    initial_lr = float(config["learning_rate"])
    learning_rate = initial_lr
    if config["learning_schedule"] == "linear":
        final_lr = float(config["final_learning_rate"])

        def learning_rate(progress):
            return final_lr + (initial_lr - final_lr) * progress
    elif config["learning_schedule"] != "constant":
        raise ValueError("learning_schedule must be linear or constant")

    run = Path(config["model_save_path"]) / datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S_%f_chairman_mono")
    run.mkdir(parents=True, exist_ok=False)
    with (run / "config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    ppo_keys = (
        "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range", "ent_coef",
        "vf_coef", "max_grad_norm", "target_kl", "normalize_advantage",
    )
    model = PPO(
        "MlpPolicy", env, learning_rate=learning_rate,
        policy_kwargs={
            "net_arch": {"pi": config["net_arch_pi"], "vf": config["net_arch_vf"]},
            "log_std_init": float(config["log_std_init"]),
        },
        device=config.get("device", "auto"), seed=config["seed"], verbose=1,
        tensorboard_log=str(run / "tensorboard"),
        **{key: config[key] for key in ppo_keys},
    )
    callbacks = [TrainingMetrics(env, config)]
    if config["model_save_freq"] > 0:
        callbacks.append(CheckpointCallback(
            save_freq=max(1, config["model_save_freq"] // env.num_envs),
            save_path=str(run), name_prefix="model",
        ))
    num_parameters = sum(parameter.numel() for parameter in model.policy.parameters())
    log.info("Training ChairMan mono with {:,} policy parameters in {}", num_parameters, run)
    model.learn(total_timesteps=int(config["total_timesteps"]), callback=callbacks)
    model.save(run / "model_final.zip")
    log.info("Saved final PPO model to {}", run / "model_final.zip")
    return run


def evaluation_models(config, video=False):
    if not config.get("load_model_path"):
        raise ValueError("Set load_model_path to a ChairMan mono run directory or a .zip model")
    path = Path(config["load_model_path"])
    checkpoint = config.get("load_model_checkpoint")
    if path.is_file():
        if checkpoint is not None:
            raise ValueError("Set load_model_checkpoint only when load_model_path is a directory")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"PPO model or run directory not found: {path}")
    final = path / "model_final.zip"
    if checkpoint is not None:
        selected = final if str(checkpoint) == "final" else path / f"model_{int(checkpoint)}_steps.zip"
        if not selected.is_file():
            raise FileNotFoundError(f"PPO checkpoint not found: {selected}")
        return [selected]
    numbered = []
    for candidate in path.glob("model_*_steps.zip"):
        match = re.fullmatch(r"model_(\d+)_steps\.zip", candidate.name)
        if match:
            numbered.append((int(match[1]), candidate))
    models = [candidate for _, candidate in sorted(numbered)]
    if video:
        if final.is_file():
            return [final]
        if models:
            return [models[-1]]
    stride = config.get("eval_checkpoint_stride", 1)
    if type(stride) is not int or stride < 1:
        raise ValueError("eval_checkpoint_stride must be a positive integer")
    models = models[::stride]
    if final.is_file():
        models.append(final)
    if not models:
        raise FileNotFoundError(f"No PPO checkpoints in {path}")
    return models


def rollout(config, env, model, *, frame_callback=None, stage_records=None):
    env.seed(config["seed"])

    def on_step(infos):
        if config["log_stage_transitions"]:
            log_stage_transitions(infos)
        if frame_callback is not None:
            frame_callback()

    return evaluate_rollouts(
        env, lambda obs: model.predict(obs, deterministic=True)[0],
        int(config["eval_episodes"]), int(config["eval_max_steps"]),
        num_stages=int(config["num_eval_stages"]),
        count_timeouts=bool(config.get("eval_count_timeouts_as_failures", True)),
        step_callback=on_step, stage_records=stage_records,
    )


def evaluate(config, env, models):
    rows, report = [], []
    for path in models:
        set_random_seed(config["seed"])
        model = PPO.load(path, env=env, device=config.get("device", "auto"))
        stage_records = []
        result = rollout(config, env, model, stage_records=stage_records)
        row = dict(checkpoint=path.stem, x_step=model.num_timesteps,
                   eval_goal_stage=config.get("eval_goal_stage"), **result)
        rows.append(row)
        report.append((row, stage_records))
        log.info("{}: {} episodes, reward {:.4f}, success {:.2%}",
                 path.stem, result["episodes_finished"], result["mean_reward"], result["success_rate"])
    output = config.get("eval_output_dir") or models[0].parent
    num_stages = int(config["num_eval_stages"])
    save_evaluation(rows, output, "eval_ppo_mono", "PPO training transitions", num_stages, title="ChairMan mono")
    save_stage_diagnostics(report, output, "eval_ppo_mono", num_stages, title="ChairMan mono")


def evaluate_video(config, env, path):
    import imageio.v2 as imageio

    model = PPO.load(path, env=env, device=config.get("device", "auto"))
    output = Path(config["video_save_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    slowdown = int(config.get("video_slowdown", 1))
    fps = int(config.get("video_fps", 30))
    if slowdown < 1 or fps < 1:
        raise ValueError("video_slowdown and video_fps must be positive")
    with imageio.get_writer(output, fps=fps) as writer:
        def capture_frame():
            cameras = env.env.env.handler.get_states().cameras
            if not cameras:
                raise RuntimeError("The simulator returned no camera frames")
            frame = torch.cat([cam.rgb[0] for cam in cameras.values()], dim=1).cpu().numpy()
            for _ in range(slowdown):
                writer.append_data(frame)

        result = rollout(config, env, model, frame_callback=capture_frame)
    log.info("Saved {}. {} episodes, reward {:.4f}, success {:.2%}",
             output, result["episodes_finished"], result["mean_reward"], result["success_rate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Config name such as chairman_mono/train_ppo or path to a YAML file")
    config = load_config(parser.parse_args().config)
    mode = config["train_or_eval"]
    if mode not in ("train", "eval", "eval_ppo", "eval_video"):
        parser.error(f"Unsupported ChairMan mono mode: {mode}")
    video = mode == "eval_video"
    if video and (config["num_envs"] != 1 or not config.get("cameras")):
        parser.error("eval_video requires one environment and a camera")
    models = None if mode == "train" else evaluation_models(config, video=video)
    set_random_seed(config["seed"])
    env = build_env(config)
    try:
        if mode == "train":
            train(config, env)
        elif video:
            evaluate_video(config, env, models[0])
        else:
            evaluate(config, env, models)
    finally:
        env.close()


if __name__ == "__main__":
    main()
