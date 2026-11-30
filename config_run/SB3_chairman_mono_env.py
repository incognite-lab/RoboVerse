"""One SB3 policy for the full ChairMan task with the existing G1 leg controller."""

from __future__ import annotations

import math

import numpy as np
import torch
from gymnasium import spaces

from metasim.cfg.checkers.stages_chairman import chairman_random_generator

if __package__:
    from .SB3_chairman_multi_env import ChairmanMultiVecEnv
    from .SB3_chairman_separate import ACTION_HISTORY_LENGTH, ChairmanStepDiagnostics, chairman_action_groups
else:
    from SB3_chairman_multi_env import ChairmanMultiVecEnv
    from SB3_chairman_separate import ACTION_HISTORY_LENGTH, ChairmanStepDiagnostics, chairman_action_groups


def configure_task_rewards(task, reward_weights):
    """Evaluate the same stateful rewards once, with a single set of weights."""
    names = [type(reward).__name__ for reward in task.reward_functions]
    weights = {name: float(weight) for name, weight in reward_weights.items()}
    if unknown := weights.keys() - set(names):
        raise ValueError(f"Unknown ChairMan reward terms: {sorted(unknown)}")
    if not all(math.isfinite(weight) for weight in weights.values()):
        raise ValueError("reward_weights must all be finite")
    task.reward_weights = [weights.get(name, 0.0) for name in names]
    task.log_reward_components = True


class StableBaseline3VecEnv(ChairmanStepDiagnostics, ChairmanMultiVecEnv):
    """Expose one observation, one physical action vector and one scalar reward per env."""

    def __init__(self, env, action_delta):
        super().__init__(env)
        action_dim = self.action_space.shape[0]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self._physical_observation_shape[0] + ACTION_HISTORY_LENGTH * action_dim,),
            dtype=np.float32,
        )
        self.action_history = torch.zeros(
            (self.num_envs, ACTION_HISTORY_LENGTH, action_dim),
            dtype=torch.float32, device=self.torch_device,
        )
        self._delta_groups = {}
        action_groups = chairman_action_groups(self.action_names)
        for group, settings in action_delta.items():
            if group not in action_groups or not action_groups[group]:
                raise ValueError(f"Unknown or empty action_delta group: {group}")
            weight, scale = float(settings["weight"]), float(settings["scale"])
            if not math.isfinite(weight) or not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"action_delta.{group} requires a finite weight and a positive finite scale")
            if weight:
                indices = torch.tensor(action_groups[group], device=self.torch_device)
                self._delta_groups[group] = (indices, weight, scale)
        self._episode_rewards = np.zeros(self.num_envs, dtype=np.float64)
        self._episode_lengths = np.zeros(self.num_envs, dtype=np.int64)
        self.last_reward_terms = {}
        self._actions = None

    def get_attr(self, attr_name, indices=None):
        value = getattr(self, attr_name) if hasattr(self, attr_name) else getattr(self.env.env.handler, attr_name)
        return [value for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    def add_extra_to_obs_torch(self, obs):
        physical_obs = super().add_extra_to_obs_torch(obs)
        return torch.cat((physical_obs, self.action_history.flatten(1)), dim=1)

    def _reset_motion_state_torch(self, env_ids=None):
        super()._reset_motion_state_torch(env_ids)
        if env_ids is None:
            self.action_history.zero_()
        else:
            self.action_history.index_fill_(0, env_ids, 0.0)

    def _before_torch_auto_reset(self, obs, dones, timeout):
        done_ids = dones.nonzero(as_tuple=True)[0]
        terminal_obs = {}
        if done_ids.numel():
            selected = self.add_extra_to_obs_torch(obs).index_select(0, done_ids).cpu().numpy()
            terminal_obs = dict(zip(done_ids.tolist(), selected))
        diagnostics = {}
        task = self.env.env.handler.task
        if getattr(task, "collect_stage_diagnostics", False):
            infos = [{} for _ in range(self.num_envs)]
            self._collect_step_diagnostics(infos, dones, timeout)
            diagnostics = {index: info for index, info in enumerate(infos) if info}
        return {"terminal_observations": terminal_obs, "stage_diagnostics": diagnostics}

    @torch.no_grad()
    def torch_step(self, actions):
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.torch_device)
        expected_shape = (self.num_envs, self.action_space.shape[0])
        if actions.shape != expected_shape:
            raise ValueError(f"Expected mono actions with shape {expected_shape}, got {tuple(actions.shape)}")
        actions = actions.clamp(self._action_low_torch, self._action_high_torch)
        change = (actions - self.action_history[:, 0]).abs()
        delta_terms = {
            f"PolicyDeltaAction/{group}": weight * (change[:, indices].mean(dim=1) / scale).clamp(max=1.0)
            for group, (indices, weight, scale) in self._delta_groups.items()
        }
        self.action_history[:, 1].copy_(self.action_history[:, 0])
        self.action_history[:, 0].copy_(actions.detach())

        obs, rewards, dones, metadata = super().torch_step(actions)
        for contribution in delta_terms.values():
            rewards = rewards + contribution
        self.last_reward_terms = {**metadata["reward_terms"], **delta_terms}
        metadata["reward_terms"] = self.last_reward_terms
        return obs, rewards, dones, metadata

    def reset(self):
        self._actions = None
        self._episode_rewards.fill(0.0)
        self._episode_lengths.fill(0)
        if self._seeds[0] is not None:
            handler = self.env.env.handler
            handler.task.randomization_seed = self._seeds[0]
            chairman_random_generator(handler).manual_seed(self._seeds[0])
        self._reset_seeds()
        self._reset_options()
        return self.torch_reset().cpu().numpy()

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        if self._actions is None:
            raise RuntimeError("Call step_async before step_wait")
        actions, self._actions = self._actions, None
        obs, rewards, dones, meta = self.torch_step(actions)
        rewards = rewards.cpu().numpy()
        dones = dones.cpu().numpy()
        self._episode_rewards += rewards
        self._episode_lengths += 1

        before, after, completed, success, truncated = torch.stack((
            meta["stage_before"], meta["stage_after_event"], meta["completed_stage"],
            meta["task_success"], meta["timeout"] & ~meta["unsuccessful"] & ~meta["task_success"],
        )).cpu().numpy()
        infos = [{} for _ in range(self.num_envs)]
        task = self.env.env.handler.task
        report_ids = range(self.num_envs) if getattr(task, "collect_stage_diagnostics", False) else (
            np.flatnonzero(dones | (completed >= 0))
        )
        for index in report_ids:
            info = infos[index]
            info.update(
                stage_before=int(before[index]), stage_after=int(after[index]),
                completed_stage=int(completed[index]), stage_changed=bool(completed[index] >= 0),
            )
            info["TimeLimit.truncated"] = bool(truncated[index])
            info.update(meta["stage_diagnostics"].get(index, {}))
            if dones[index]:
                info["terminal_observation"] = meta["terminal_observations"][index]
                info["is_success"] = bool(success[index])
                info["episode"] = {"r": self._episode_rewards[index], "l": self._episode_lengths[index]}
        self._episode_rewards[dones] = 0.0
        self._episode_lengths[dones] = 0
        return obs.cpu().numpy(), rewards, dones, infos


ChairmanMonoVecEnv = StableBaseline3VecEnv
