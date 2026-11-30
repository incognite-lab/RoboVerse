"""Exercise inline evaluation, recurrent replay gaps, and per-stage beta."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import runner
from .buffer import SequenceBuffer
from .stage_beta import StageAdaptiveBeta
from .test_pipeline import FakeEnvironment, TinyStudent


class InlineEnvironment(FakeEnvironment):
    num_envs = 6
    torch_device = 'cpu'

    def __init__(self):
        super().__init__()
        self.handler.device = 'cpu'
        self.handler.task = SimpleNamespace()
        self.handler.pack_state_batch = self.handler.set_packed_state_batch = object()
        self.robot.joint_pos = self.robot.joint_pos.repeat(3, 1)
        self.robot.joint_vel = self.robot.joint_vel.repeat(3, 1)
        self.robot.body_state = self.robot.body_state.repeat(3, 1, 1)
        self.states.cameras['camera0'].rgb = self.states.cameras['camera0'].rgb.repeat(3, 1, 1, 1)
        self.stages = torch.zeros(self.num_envs, dtype=torch.long)
        self.resets = []
        self.probes = []

    def torch_reset(self, env_ids=None):
        self.resets.append(None if env_ids is None else env_ids.tolist())
        probe = getattr(self.handler.task, 'dagger_inline_evaluation', None)
        if probe is None:
            self.stages[slice(None) if env_ids is None else env_ids] = 0
        else:
            self.stages[env_ids] = probe.starts[env_ids]
        return torch.zeros(self.num_envs, 43)

    def get_current_stages_torch(self):
        return self.stages.clone()

    def get_current_stages(self):
        return self.stages.numpy().copy()

    def torch_step(self, actions, *, track_action_history):
        self.steps += 1
        self.actions.append(actions.clone())
        result = torch.full_like(self.stages, -1)
        dones = torch.zeros(self.num_envs, dtype=torch.bool)
        probe = getattr(self.handler.task, 'dagger_inline_evaluation', None)
        if probe:
            dones[probe.slots] = True
            result[probe.slots] = probe.targets[probe.slots]
            self.probes.append((self.steps, probe.start_step, probe.expert, tuple(probe.groups)))
        return torch.zeros(self.num_envs, 43), torch.zeros(self.num_envs), dones, dict(
            stage_after=self.stages.clone(), completed_stage=result, task_success=dones.clone(),
            timeout=torch.zeros_like(dones),
        )


class InlineEvaluationTest(unittest.TestCase):
    def test_rollout_keeps_collecting_and_updating_during_frozen_student_probe(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        env = InlineEnvironment()
        teacher = SimpleNamespace(predict_torch=lambda obs, deterministic: torch.full((6, 34), .2))
        observed_updates = []
        real_update = runner.train_sequence_step

        def tracked_update(student, *args, **kwargs):
            probe = getattr(env.handler.task, 'dagger_inline_evaluation', None)
            if probe and not probe.expert:
                frozen = {key: value.clone() for key, value in probe.policy.state_dict().items()}
                if probe.start_step == env.steps - 1:
                    for key, value in student.state_dict().items():
                        torch.testing.assert_close(frozen[key], value)
                value = real_update(student, *args, **kwargs)
                self.assertTrue(any(not torch.equal(student.state_dict()[key], tensor)
                                    for key, tensor in frozen.items()))
                for key, tensor in probe.policy.state_dict().items():
                    torch.testing.assert_close(tensor, frozen[key])
                observed_updates.append(env.steps)
                return value
            return real_update(student, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(patch.object(runner, '_device', return_value='cpu'))
            stack.enter_context(patch.object(runner, 'load_policy_router', return_value=(teacher, {})))
            stack.enter_context(patch.object(runner, 'RecurrentVisionStudent', TinyStudent))
            stack.enter_context(patch.object(runner, 'train_sequence_step', side_effect=tracked_update))
            worker = stack.enter_context(patch.object(runner, 'StageProbeProcess'))
            stack.enter_context(patch(
                'config_run.dagger_recurrent.inline_evaluation.chairman_evaluation_banks',
                return_value={1: {}},
            ))
            config = dict(train_or_eval='train_dagger_new', expert_model_path='fake',
                          model_save_path=directory, tensorboard_log=directory + '/logs', total_timesteps=17,
                          dagger_image_width=32, dagger_image_height=32, dagger_new_hidden_size=8,
                          dagger_store_per_step=6, dagger_buffer_steps=8, dagger_train_every=1,
                          dagger_updates_per_train=1, dagger_min_train_sample_ratio=0, dagger_log_every=2,
                          dagger_new_sequence_length=2, dagger_new_burn_in=1, dagger_new_batch_size=1,
                          beta_schedule='stage_adaptive', dagger_target_stage=1, dagger_teacher_warmup_steps=2,
                          dagger_stage_eval_num_envs=2, dagger_eval_episodes=3, dagger_beta_min_stage_attempts=2,
                          dagger_eval_every=2, dagger_prefix_eval_every=0)
            runner.run_dagger(config, env.base, env)
            self.assertEqual(env.steps, 17)
            self.assertEqual(env.resets[0], None)
            self.assertTrue(all(rows == [4, 5] for rows in env.resets[1:]))
            self.assertTrue(observed_updates)
            self.assertTrue(all(groups == (0, 1) for _, _, _, groups in env.probes))
            self.assertLess(len(env.probes), env.steps)
            self.assertFalse(hasattr(env.handler.task, 'dagger_inline_evaluation'))
            worker.assert_not_called()
            rows = [json.loads(line) for line in
                    (Path(directory) / 'recurrent/training_evaluations.jsonl').read_text().splitlines()]
            self.assertTrue(all(row['attempts'] == 3 and row['result_step'] - row['step'] == 3 for row in rows))
            self.assertEqual({row['policy'] for row in rows}, {'teacher', 'student'})

    def test_replay_rejects_windows_crossing_evaluation_even_after_ring_wrap(self):
        buffer = SequenceBuffer(7, 2, (3, 1, 1), 1, (1, 2), sparse_slots=True)
        for step in range(10):
            count = 1 if step in (4, 5, 7) else 2
            inputs = (torch.zeros(count, 3, 1, 1, dtype=torch.uint8), torch.zeros(count, 42))
            actions = torch.full((count, 34), float(step))
            actions[1:] += 100
            buffer.add(inputs, actions, torch.zeros(1, count, 2), torch.zeros(count, dtype=torch.bool))
            buffer.record_demonstrations(torch.arange(count), torch.zeros(count, dtype=torch.bool))
        _, labels, *_ = buffer.sample(1024, 2, burn_in=1)
        self.assertTrue(torch.all(labels[:, :, 0] < 100))
        self.assertTrue(torch.all(labels[:, :, 0].diff() == 1))
        self.assertEqual(buffer.size, 11)

    def test_beta_changes_only_the_confirmed_stage_and_ignores_duplicate_or_capped_results(self):
        beta = StageAdaptiveBeta(dict(dagger_target_stage=1, dagger_teacher_warmup_steps=0))
        def row(successes, capped=0):
            return dict(successes=successes, attempts=32, capped_attempts=capped, censored=capped)

        beta.set_reference({0: row(32), 1: row(32)})
        beta.observe({0: row(32), 1: row(0)}, 1)
        beta.observe({0: row(32), 1: row(0)}, 1)
        self.assertEqual(beta.values(1), [.65, .65])
        beta.observe({0: row(32), 1: row(0, 1)}, 2)
        self.assertEqual(beta.values(2), [.50, .65])
        beta.observe({1: row(0)}, 3)
        beta.observe({1: row(0)}, 4)
        self.assertAlmostEqual(beta.values(4)[1], .70)
        self.assertGreater(beta.replay_weights()[1], beta.replay_weights()[0])
        resumed = StageAdaptiveBeta(dict(dagger_target_stage=1), beta.state_dict(), start_step=5)
        self.assertEqual(resumed.reference, {})
        self.assertEqual(resumed.values(5), beta.values(5))
