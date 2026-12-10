"""Train and evaluate six simultaneous ChairMan body-part PPO policies."""
from __future__ import annotations
import os
import sys
from pathlib import Path
import numpy as np
import torch
from loguru import logger as log
from metasim.cfg.scenario import ScenarioCfg
from metasim.wrapper.gym_vec_env import MetaSimVecEnv
try:
    from .main_multi import load_config_from_yaml, get_cameras_from_config, get_sensors_from_config
    from .SB3_chairman_separate import StableBaseline3VecEnv, POLICY_NAMES
    from .separate_ppo_trainer import SeparatePPOTrainer, load_policy_router, resolve_policy_bundle
    from .separate_evaluation import evaluate_rollouts, ppo_checkpoints, save_evaluation
    from .stage_diagnostics import save_stage_diagnostics
    from .utils import ObsSaver
except ImportError:
    from main_multi import load_config_from_yaml, get_cameras_from_config, get_sensors_from_config
    from SB3_chairman_separate import StableBaseline3VecEnv, POLICY_NAMES
    from separate_ppo_trainer import SeparatePPOTrainer, load_policy_router, resolve_policy_bundle
    from separate_evaluation import evaluate_rollouts, ppo_checkpoints, save_evaluation
    from stage_diagnostics import save_stage_diagnostics
    from utils import ObsSaver


def log_stage_transitions(stage_before, stage_after, changed, source="ChairMan separate"):
    """Print one compact line for each stage transition present in a batch."""
    before = torch.as_tensor(stage_before).detach().cpu().numpy().astype(np.int64)
    after = torch.as_tensor(stage_after).detach().cpu().numpy().astype(np.int64)
    changed_mask = torch.as_tensor(changed).detach().cpu().numpy().astype(bool)
    changed_ids = np.flatnonzero(changed_mask)
    if changed_ids.size == 0:
        return

    transition_pairs = np.stack((before[changed_ids], after[changed_ids]), axis=1)
    for old_stage, new_stage in np.unique(transition_pairs, axis=0):
        pair_ids = changed_ids[
            (before[changed_ids] == old_stage) & (after[changed_ids] == new_stage)
        ]
        shown_ids = ", ".join(str(int(env_id)) for env_id in pair_ids[:20])
        suffix = ", ..." if pair_ids.size > 20 else ""
        log.info(
            "{} stage change {} -> {}: {} env(s) [ids: {}{}]",
            source,
            int(old_stage),
            int(new_stage),
            int(pair_ids.size),
            shown_ids,
            suffix,
        )


def build_env(config):
    if config.get("task") != "chairmanseparate":
        raise ValueError("main_separate.py requires task: chairmanseparate")
    mode = config.get("train_or_eval", "train")
    start_stage = config.get('eval_start_stage')
    preview_policy = None
    if mode == 'preview_nyx':
        if start_stage is not None and (type(start_stage) is not int or not 0 <= start_stage <= 5):
            raise ValueError('For preview_nyx, eval_start_stage must be an integer from 0 to 5 or null')
        try:
            from .nyx_preview_policy import PreviewPolicySettings
        except ImportError:
            from nyx_preview_policy import PreviewPolicySettings
        preview_policy = PreviewPolicySettings.from_config(config)
    if mode == 'preview_nyx' and int(config.get('num_envs',1)) != 1:
        raise ValueError('preview_nyx requires num_envs: 1')
    recurrent_training = mode in ("train_dagger_new", "load_and_train_dagger_new")
    recurrent_mode = recurrent_training or mode in ('eval_dagger_new', 'eval_dagger_new_video')
    goal_stage = config.get("eval_goal_stage") if mode in ("eval", "eval_ppo", "eval_video") else None
    if goal_stage is not None:
        if type(goal_stage) is not int or not 1 <= goal_stage <= 6:
            raise ValueError("eval_goal_stage must be an integer from 1 to 6 or null")
        if int(config.get("eval_start_stage") or 0) >= goal_stage:
            raise ValueError("eval_start_stage must be below eval_goal_stage")
    target_stage = config.get('dagger_target_stage') if recurrent_mode else None
    if target_stage is not None and (isinstance(target_stage, bool) or not isinstance(target_stage, int)
                                     or not 0 <= target_stage <= 5):
        raise ValueError('dagger_target_stage must be an integer from 0 to 5')
    if target_stage is not None and config.get('eval_start_stage', 0) is not None:
        if int(config.get('eval_start_stage', 0)) > target_stage:
            raise ValueError('eval_start_stage exceeds dagger_target_stage')
    scenario = ScenarioCfg(
        task=config["task"], robots=config["robots"], sim=config.get("sim", "genesis"),
        num_envs=int(config.get("num_envs", 1)), headless=bool(config.get("headless", False)),
        render_ground=config.get('render_ground',True),
        try_add_table=bool(config.get("try_add_table", config.get("add_table", True))),
        sensors=get_sensors_from_config(config.get("sensors", {})),
        cameras=get_cameras_from_config(config.get("cameras", {})),
        force=bool(config.get("force", False)),
        force_x_min=float(config.get("force_x_min", 0)), force_x_max=float(config.get("force_x_max", 0)),
        force_y_min=float(config.get("force_y_min", 0)), force_y_max=float(config.get("force_y_max", 0)),
    )
    scenario.env_spacing = float(config.get("env_spacing", 4.0))
    scenario.robots[0].fix_base_link = bool(config.get("fix_base_link", False))
    scenario.task.decimation = int(config.get("decimation", 1))
    scenario.task.reset_to_stage0 = bool(config.get("reset_to_stage0", not recurrent_training))
    scenario.task.use_snapshot_curriculum = bool(config.get("use_snapshot_curriculum", recurrent_training))
    scenario.task.snapshot_save_probability = float(config.get("snapshot_save_probability", 0.0))
    scenario.task.eval_start_stage = start_stage
    scenario.task.eval_goal_stage = goal_stage
    scenario.task.log_termination_reasons = bool(config.get("log_termination_reasons", True))
    scenario.task.log_reward_components = True
    scenario.task.collect_stage_diagnostics = mode in ("eval", "eval_ppo", "eval_dagger", "eval_dagger_new")
    scenario.task.train_stage = None
    scenario.task.curriculum_max_stage = goal_stage - 1 if goal_stage is not None else target_stage
    scenario.task.dagger_target_stage = target_stage
    policy_specs = config.get('policies', {})
    if preview_policy is not None and preview_policy.enabled and 'policies' not in config:
        source = config.get('nyx_preview_robot_camera_config', 'chairman_separate/train_dagger')
        policy_specs = load_config_from_yaml(source).get('policies', {})
    scenario.task.separate_policy_specs = policy_specs
    scenario.task.verbose_motion_diagnostics = bool(config.get("verbose_motion_diagnostics", False))
    scenario.task.visualize_reach_waypoints = bool(config.get("visualize_reach_waypoints", False))
    scenario.task.visualize_center_of_mass = bool(config.get("visualize_center_of_mass", False))
    if mode in ("train_dagger", "load_and_train_dagger", "train_dagger_new", "load_and_train_dagger_new"):
        # Training does not need task reward calculation, but checkers and
        # stage transitions remain active for the six-policy teacher.
        scenario.dagger = 1
        scenario.defer_camera_rendering = (
            config.get("sim", "genesis") == "genesis"
            and bool(config.get("dagger_defer_camera_rendering", True))
        )
    elif mode in ("eval_dagger", "eval_dagger_video", "eval_dagger_new", "eval_dagger_new_video"):
        scenario.dagger = 2
    elif mode == 'preview_nyx':
        scenario.dagger = 1
        scenario.defer_camera_rendering = True
        from metasim.utils.nyx_ruler import RulerSettings
        scenario.nyx_preview_ruler = config.get('nyx_ruler',{})
        RulerSettings(**scenario.nyx_preview_ruler)
        if config.get('nyx_preview_controls', False) and 'nyx_preview_calibration_camera' in config:
            scenario.nyx_preview_calibration_camera = config['nyx_preview_calibration_camera']
            scenario.nyx_preview_camera_name = config.get('nyx_preview_camera_name')
    if scenario.robots[0].name != "g1_with_hands" or scenario.robots[0].fix_base_link:
        raise ValueError("Separate ChairMan requires mobile g1_with_hands and fix_base_link: false")
    base = MetaSimVecEnv(scenario, task_name=config["task"],
                         num_envs=int(config.get("num_envs", 1)), sim=config.get("sim", "genesis"))
    # Static calibration skips locomotion. Playback uses the normal action/reset pipeline.
    static_preview = preview_policy is not None and not preview_policy.enabled
    return base, base if static_preview else StableBaseline3VecEnv(base)

def eval_ppo(config, env):
    paths, manifest = resolve_policy_bundle(config.get("load_model_path"),
                                          config.get("load_model_checkpoint"))
    root = Path(next(iter(paths.values()))).parent.parent
    checkpoints = ppo_checkpoints(
        paths, manifest, config.get("load_model_checkpoint"),
        stride=config.get("eval_checkpoint_stride", 1))
    rows = []
    report = []
    num_stages = int(config.get("num_eval_stages", 6))
    goal_stage = config.get("eval_goal_stage")
    if goal_stage is not None:
        log.info("PPO evaluation goal: complete stage {} and reach stage {}", goal_stage - 1, goal_stage)
    def log_transitions(infos):
        if bool(config.get("log_stage_transitions", True)):
            log_stage_transitions(
                [info.get("stage_before", -1) for info in infos],
                [info.get("completed_stage", -1) + 1 for info in infos],
                [info.get("stage_changed", False) for info in infos], source="Evaluation")
    for step, label in checkpoints:
        stage_records = []
        router, _ = load_policy_router(env, str(root),
                                      device="cuda" if torch.cuda.is_available() else "cpu",
                                      checkpoint=label)
        result = evaluate_rollouts(
            env, lambda obs: router.predict(obs, deterministic=True),
            int(config.get("eval_episodes", env.num_envs)), int(config.get("eval_max_steps", 6000)),
            num_stages=num_stages,
            count_timeouts=bool(config.get("eval_count_timeouts_as_failures", True)),
            step_callback=log_transitions, stage_records=stage_records)
        row = dict(checkpoint=label, x_step=step, eval_goal_stage=goal_stage, **result)
        rows.append(row)
        report.append((row, stage_records))
        log.info("PPO eval {}: episodes={}, mean reward={:.4f}, success={:.2%}",
                 label, result["episodes_finished"], result["mean_reward"], result["success_rate"])
    output = config.get("eval_output_dir", root)
    save_evaluation(rows, output, "eval_ppo", "PPO training transitions", num_stages)
    save_stage_diagnostics(report, output, "eval_ppo", num_stages)
    return rows


def evaluate(config, env, video=False):
    if not video:
        return eval_ppo(config, env)
    router, manifest = load_policy_router(
        env, config.get("load_model_path"),
        device="cuda" if torch.cuda.is_available() else "cpu",
        checkpoint=config.get("load_model_checkpoint"))
    log.info("Loaded six-policy bundle at {} transitions", manifest.get("global_timesteps", 0))
    max_steps = int(config.get("eval_max_steps", 6000))
    episodes_target = int(config.get("eval_episodes", env.num_envs))
    obs = env.reset()
    returns = np.zeros(env.num_envs, dtype=np.float64)
    lengths = np.zeros(env.num_envs, dtype=np.int64)
    finished_returns, successes = [], []
    saver = None
    if video:
        path = config.get("video_save_path", "./config_run/output/chairman_separate.mp4")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        saver = ObsSaver(video_path=path)
    for step in range(max_steps):
        action = router.predict(obs, deterministic=True)
        obs, reward, done, infos = env.step(action)
        if bool(config.get("log_stage_transitions", True)):
            log_stage_transitions(
                [info.get("stage_before", -1) for info in infos],
                [info.get("stage_after", -1) for info in infos],
                [info.get("stage_changed", False) for info in infos],
                source="Evaluation",
            )
        returns += np.asarray(reward); lengths += 1
        if saver is not None:
            states = env.env.env.handler.get_states()
            for _ in range(int(config.get("video_slowdown", 1))): saver.add(states)
        for index in np.flatnonzero(done):
            finished_returns.append(float(returns[index]))
            successes.append(bool(infos[index].get("is_success", False)))
            returns[index] = 0; lengths[index] = 0
            if len(finished_returns) >= episodes_target: break
        if len(finished_returns) >= episodes_target: break
    if saver is not None:
        saver.save(); log.info("Saved evaluation video to {}", config.get("video_save_path"))
    mean_return = float(np.mean(finished_returns)) if finished_returns else 0.0
    success_rate = float(np.mean(successes)) if successes else 0.0
    log.info("Evaluation: episodes={}, mean reward={:.4f}, success={:.2%}",
             len(finished_returns), mean_return, success_rate)

def main():
    config_name = sys.argv[1] if len(sys.argv) == 2 else "chairman_separate/eval_ppo_video"
    if len(sys.argv) > 2: raise SystemExit("Usage: python config_run/main_separate.py [config/name]")
    config = load_config_from_yaml(config_name)
    if "dagger_torch_threads" in config:
        threads = int(config["dagger_torch_threads"])
        if threads <= 0:
            raise ValueError("dagger_torch_threads must be positive")
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    log.info("Loaded config {} for policies {}", config_name, POLICY_NAMES)
    mode = config.get("train_or_eval", "train")
    if mode == "load_and_train" and not config.get("load_model_path"):
        raise ValueError(
            "load_and_train requires load_model_path pointing to a "
            "ChairMan separate run directory"
        )
    base, env = build_env(config)
    try:
        if mode == 'preview_nyx':
            try:
                from .nyx_preview import preview_nyx
            except ImportError:
                from nyx_preview import preview_nyx
            preview_nyx(config,base,env)
        elif mode in ("train", "load_and_train"):
            stage_logger = (
                log_stage_transitions
                if bool(config.get("log_stage_transitions", True))
                else None
            )
            trainer = SeparatePPOTrainer(
                env, config,
                resume_path=config.get("load_model_path") if mode == "load_and_train" else None,
                resume_checkpoint=config.get("load_model_checkpoint"),
                stage_transition_logger=stage_logger)
            trainer.learn()
        elif mode in ("eval", "eval_ppo"):
            evaluate(config, env, video=False)
        elif mode == "eval_video":
            evaluate(config, env, video=True)
        elif mode in ("train_dagger_new", "load_and_train_dagger_new", "eval_dagger_new", "eval_dagger_new_video"):
            try:
                from .dagger_recurrent.runner import run_dagger
            except ImportError:
                from dagger_recurrent.runner import run_dagger
            run_dagger(config, base, env)
        elif mode in (
            "train_dagger",
            "load_and_train_dagger",
            "eval_dagger",
            "eval_dagger_video",
        ):
            try:
                from .separate_dagger import run_dagger
            except ImportError:
                from separate_dagger import run_dagger
            run_dagger(config, base, env)
        else:
            raise ValueError(f"Unsupported separate-policy mode: {mode}")
    finally:
        env.close()

if __name__ == "__main__":
    main()
