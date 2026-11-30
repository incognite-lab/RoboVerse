"""Fixed evaluation quotas inside the same vectorized ChairMan simulation."""
from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import torch
from loguru import logger as log

from metasim.cfg.checkers.stages_chairman import chairman_evaluation_banks


class InlineStageEvaluation:
    """Reserve the last slots only while a snapshot of the policy is evaluated."""

    def __init__(self, env, handler, student, controller, config):
        if not all(hasattr(handler, name) for name in ('pack_state_batch', 'set_packed_state_batch')):
            raise ValueError('Inline evaluation requires packed partial resets')
        self.env = env
        self.handler = handler
        self.count = int(config.get('dagger_stage_eval_num_envs', 50))
        self.episodes = int(config.get('dagger_eval_episodes', 32))
        self.interval = int(config.get('dagger_eval_every', 500))
        self.max_steps = int(config.get('dagger_eval_max_steps', 6000))
        self.prefix_interval = int(config.get('dagger_prefix_eval_every', 2500))
        self.retry_interval = int(config.get('dagger_teacher_eval_retry_steps', 5000))
        self.controller = controller
        self.target_stage = controller.stages.stop - 1
        groups = len(controller.stages) + bool(self.prefix_interval)
        if (not groups <= self.count < env.num_envs or self.episodes < controller.min_attempts
                or min(self.interval, self.max_steps, self.retry_interval) <= 0 or self.prefix_interval < 0):
            raise ValueError('Invalid inline evaluation slots, quotas or intervals')
        self.train_count = env.num_envs - self.count
        self.slots = slice(self.train_count, env.num_envs)
        self.ids = torch.arange(self.train_count, env.num_envs, device=handler.device)
        self.starts = torch.full((env.num_envs,), -1, device=handler.device, dtype=torch.long)
        self.targets = torch.full_like(self.starts, -1)
        self.generator = torch.Generator(device=handler.device).manual_seed(
            int(config.get('dagger_new_seed', 0)) + 2027
        )
        self.banks = {}
        self.active_stages = ()
        self.active = False
        self.next_step = controller.warmup_end
        self.next_teacher = self.next_step
        self.next_prefix = self.next_step
        self.policy = deepcopy(student).eval().requires_grad_(False)

    def maybe_start(self, student, step):
        if self.active or step < self.next_step:
            return False
        pending = [stage for stage in self.controller.stages if stage not in self.controller.reference]
        groups = []
        if pending and step >= self.next_teacher:
            new_stages = [stage for stage in pending if stage not in self.banks]
            if new_stages:
                self.banks.update(chairman_evaluation_banks(self.handler, new_stages))
                missing = [stage for stage in new_stages if stage > 0 and stage not in self.banks]
                if missing:
                    log.warning('Inline evaluation will retry stages without restart snapshots: {}', missing)
            groups = [stage for stage in pending if stage == 0 or stage in self.banks]
            self.next_teacher = step + self.retry_interval
        self.expert = bool(groups)
        if not self.expert:
            groups = list(self.controller.reference)
            if self.prefix_interval and step >= self.next_prefix:
                groups.append(-1)
                self.next_prefix = step + self.prefix_interval
            if not groups:
                self.next_step = step + self.interval
                return False
            self.policy.load_state_dict(student.state_dict())

        self.groups = {}
        self.remaining = np.empty(self.count, dtype=np.int64)
        self.successes = np.zeros(self.count, dtype=np.int64)
        self.finished = np.zeros(self.count, dtype=np.int64)
        starts = np.empty(self.count, dtype=np.int64)
        targets = np.empty_like(starts)
        for stage, slots in zip(groups, np.array_split(np.arange(self.count), len(groups))):
            self.groups[stage] = slots
            # Fix per-slot quotas before the rollout. Fast failures cannot
            # consume extra episodes at the expense of slower attempts.
            quotient, remainder = divmod(self.episodes, len(slots))
            self.remaining[slots] = quotient
            self.remaining[slots[:remainder]] += 1
            starts[slots] = max(0, stage)
            targets[slots] = self.target_stage if stage < 0 else stage

        self.active_stages = tuple(sorted(set(starts.tolist())))
        self.starts[self.slots] = torch.as_tensor(starts, device=self.starts.device)
        self.targets[self.slots] = torch.as_tensor(targets, device=self.targets.device)
        self.start_step = step
        self.deadline = step + self.max_steps * math.ceil(self.episodes / min(map(len, self.groups.values())))
        self.active = True
        self.handler.task.dagger_inline_evaluation = self
        return True

    def observe(self, dones, successes, step):
        done = dones & (self.remaining > 0)
        self.finished += done
        self.successes += done & successes
        self.remaining -= done
        if self.remaining.any() and step < self.deadline:
            return None
        rows = {}
        for stage, slots in self.groups.items():
            attempts = int(self.finished[slots].sum())
            successes = int(self.successes[slots].sum())
            capped = int(self.remaining[slots].sum())
            rows[stage] = dict(successes=successes, failures=attempts - successes,
                               attempts=attempts, capped_attempts=capped, censored=capped,
                               success_rate=successes / attempts if attempts else None)
        self.next_step = step + self.interval
        if self.expert:
            self.next_teacher = step + self.retry_interval
        self.close()
        return rows

    def close(self):
        if self.active:
            self.starts.fill_(-1)
            self.targets.fill_(-1)
            del self.handler.task.dagger_inline_evaluation
            self.active = False
