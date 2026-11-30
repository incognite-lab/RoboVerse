import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from metasim.cfg.checkers.checkers import _ChairManChecker
from metasim.cfg.checkers.stages_chairman import (
    _cached_stage0_batch,
    _randomize_stage0_batch,
    reset_chairman,
)


class ChairmanStage0ResetRandomizationTest(unittest.TestCase):
    @staticmethod
    def _handler():
        joints = [
            SimpleNamespace(name="root_joint"),
            SimpleNamespace(name="floor_slide_x"),
            SimpleNamespace(name="floor_slide_y"),
            SimpleNamespace(name="floor_rotate_z"),
        ]
        return SimpleNamespace(
            task=SimpleNamespace(randomization_seed=0), device=torch.device('cpu'),
            robot=SimpleNamespace(name="g1_with_hands"),
            object_inst_dict={"chair": SimpleNamespace(joints=joints)},
        )

    @staticmethod
    def _batch(count=128):
        return {
            "g1_with_hands": {
                "pos": torch.zeros(count, 3),
                "qpos": torch.zeros(count, 41),
            },
            "chair": {
                "joint_pos": torch.zeros(count, 3),
                "qpos": torch.zeros(count, 3),
            },
        }

    def test_randomizes_each_row_in_stage0_ranges(self):
        batch = self._batch()
        _randomize_stage0_batch(self._handler(), batch)

        robot = batch["g1_with_hands"]
        chair = batch["chair"]
        self.assertTrue(
            torch.all((-4.0 <= robot["pos"][:, 0]) & (robot["pos"][:, 0] <= -2.0))
        )
        self.assertTrue(
            torch.all((-1.2 <= robot["pos"][:, 1]) & (robot["pos"][:, 1] <= 1.2))
        )
        self.assertTrue(torch.equal(robot["pos"][:, :2], robot["qpos"][:, :2]))
        self.assertTrue(
            torch.all(
                (0.5 <= chair["joint_pos"][:, 0])
                & (chair["joint_pos"][:, 0] <= 1.0)
            )
        )
        self.assertTrue(
            torch.all(
                (-0.2 <= chair["joint_pos"][:, 1])
                & (chair["joint_pos"][:, 1] <= 0.2)
            )
        )
        self.assertTrue(
            torch.all(
                (1.27 <= chair["joint_pos"][:, 2])
                & (chair["joint_pos"][:, 2] <= 1.87)
            )
        )
        self.assertTrue(torch.equal(chair["joint_pos"], chair["qpos"]))
        self.assertGreater(torch.unique(robot["pos"][:, 0]).numel(), 1)
        self.assertGreater(torch.unique(chair["joint_pos"][:, 0]).numel(), 1)

    def test_cached_template_draws_new_values_on_every_reset(self):
        handler = self._handler()
        handler.device = torch.device("cpu")
        handler.task = SimpleNamespace()
        handler.pack_state_batch = lambda _states: self._batch(count=1)
        env_ids = torch.arange(128)

        first = _cached_stage0_batch(handler, env_ids)
        second = _cached_stage0_batch(handler, env_ids)

        self.assertFalse(
            torch.equal(
                first["g1_with_hands"]["pos"], second["g1_with_hands"]["pos"]
            )
        )
        self.assertFalse(
            torch.equal(
                first["chair"]["joint_pos"], second["chair"]["joint_pos"]
            )
        )

    def test_mixed_partial_reset_keeps_eval_snapshot_and_untouched_rows_separate(self):
        handler = self._handler()
        handler.num_envs = 4
        reward = SimpleNamespace(actual_stage=torch.tensor([2, 2, 3, 4]),
                                 completed_stages=torch.ones(4, dtype=torch.long))
        snapshot = self._batch(count=1)
        snapshot['g1_with_hands']['pos'].fill_(9.)
        handler.task.reward_functions = [reward]
        handler.task.reset_to_stage0 = True
        handler.task.dagger_inline_evaluation = SimpleNamespace(
            starts=torch.tensor([-1, 2, -1, -1]), active_stages=(2,),
            banks={2: snapshot}, generator=torch.Generator().manual_seed(1),
        )
        handler.pack_state_batch = lambda _states: self._batch(count=1)
        handler.get_states = lambda: None
        poses = torch.full((4, 3), 50.)

        def install(batch, env_ids):
            poses[env_ids] = batch['g1_with_hands']['pos']

        handler.set_packed_state_batch = install
        with patch('metasim.cfg.checkers.stages_chairman.BUFFER_INITIALIZED', True):
            reset_chairman(handler, [1, 0])
        self.assertEqual(reward.actual_stage.tolist(), [0, 2, 3, 4])
        self.assertEqual(reward.completed_stages.tolist(), [0, 0, 1, 1])
        self.assertEqual(poses[1].tolist(), [9., 9., 9.])
        self.assertTrue(-4. <= poses[0, 0] <= -2.)
        self.assertTrue(torch.all(poses[2:] == 50.))

    def test_inline_goal_is_per_slot_and_eval_progress_never_seeds_curriculum(self):
        handler = self._handler()
        handler.num_envs = 3
        handler.get_states = lambda: None
        handler.task.reward_functions = [SimpleNamespace(
            actual_stage=torch.zeros(3, dtype=torch.long),
            completed_stages=torch.zeros(3, dtype=torch.long),
        )]
        handler.task.dagger_target_stage = 4
        handler.task.snapshot_save_probability = 1.
        handler.task.dagger_inline_evaluation = SimpleNamespace(targets=torch.tensor([-1, 0, 4]))
        checker = _ChairManChecker()
        stage_checks = {f'stege{stage}_chacker': lambda states, handler, mask: (torch.zeros_like(mask), mask)
                        for stage in range(6)}
        with patch.multiple('metasim.cfg.checkers.stages_chairman', **stage_checks), patch(
                'metasim.cfg.checkers.stages_chairman.save_snapshots_chairman', return_value=[]) as save:
            checker.check(handler)
        self.assertEqual(handler.task.just_finished.tolist(), [False, True, False])
        self.assertEqual(handler.task.completed_stage_events.tolist(), [0, 0, 0])
        self.assertEqual(save.call_args.args[1].tolist(), [0])


if __name__ == "__main__":
    unittest.main()
