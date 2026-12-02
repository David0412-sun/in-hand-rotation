"""CPU checks for the goal teacher; no Isaac Gym or rendering is needed."""

import math
from pathlib import Path
import unittest

import torch

from _support import load_file


ROOT = Path(__file__).resolve().parents[1]
MODULE = load_file(
    "goal_orientation_under_test", ROOT / "isaacgymenvs/utils/goal_orientation_task.py")
GoalOrientationTask = MODULE.GoalOrientationTask


def quaternion(axis, degrees):
    axis = torch.as_tensor(axis, dtype=torch.float32)
    axis = axis / torch.linalg.vector_norm(axis)
    radians = math.radians(degrees) / 2
    return torch.cat((axis * math.sin(radians), torch.tensor([math.cos(radians)])))


class GoalOrientationTaskTests(unittest.TestCase):
    def make_task(self, count=4, **overrides):
        options = {"target_seed": 42, "target_mode": "fixed",
                   "target_quaternion_xyzw": [0., 0., 0., 1.], "hold_seconds": 0.3}
        options.update(overrides)
        task = GoalOrientationTask(options, count, "cpu", 0.1)
        pose = torch.zeros((count, 7))
        pose[:, :3] = torch.tensor([0.02, -0.07, 0.11])
        pose[:, 3:7] = quaternion([0, 1, 0], 45)
        task.reset(torch.arange(count), pose)
        return task, pose

    def step(self, task, pose, linear=None, angular=None, position=None, valid=None):
        count = task.num_envs
        return task.update(pose,
                           torch.zeros(count, 3) if linear is None else linear,
                           torch.zeros(count, 3) if angular is None else angular,
                           torch.zeros(count) if position is None else position,
                           torch.ones(count, dtype=torch.bool) if valid is None else valid)

    def at_goal(self, task, pose):
        result = pose.clone()
        result[:, 3:7] = task.target_quaternion
        return result

    def test_geodesic_identity_half_turn_sign_and_scale(self):
        identity = torch.tensor([0., 0., 0., 1.])
        values = torch.stack((identity, -identity, quaternion([1, 0, 0], 180),
                              quaternion([0, 1, 0], 90), quaternion([1, 2, 3], 1e-3)))
        goal = identity.expand_as(values)
        angles = torch.rad2deg(MODULE.quaternion_distance(goal, values))
        torch.testing.assert_close(angles, torch.tensor([0., 0., 180., 90., 1e-3]), atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(MODULE.quaternion_distance(goal, values),
                                   MODULE.quaternion_distance(-goal, -values * 3), atol=2e-7, rtol=1e-5)
        half = torch.tensor([[1., 0., 0., 0.], [-1., 0., 0., 0.]])
        torch.testing.assert_close(MODULE.canonical_quaternion(half)[0],
                                   MODULE.canonical_quaternion(half)[1])

    def test_relative_quaternion_is_base_frame_left_correction(self):
        current = quaternion([1, 0, 0], 70)[None]
        correction = quaternion([0, 0, 1], 35)[None]
        target = MODULE.quaternion_multiply(correction, current)
        relative = MODULE.relative_quaternion(target, current)
        torch.testing.assert_close(relative, correction, atol=2e-7, rtol=1e-5)
        torch.testing.assert_close(MODULE.quaternion_multiply(relative, current), target, atol=2e-7, rtol=1e-5)
        opposite_order = MODULE.quaternion_multiply(current, correction)
        self.assertGreater(MODULE.quaternion_distance(target, opposite_order).item(), 0.1)

    def test_goal_is_fixed_and_progress_uses_current_step(self):
        task, pose = self.make_task()
        goal = task.target_quaternion.clone()
        old = task.previous_error.clone()
        pose[:, 3:7] = quaternion([0, 1, 0], 20)
        result = self.step(task, pose)
        torch.testing.assert_close(result["progress_reward"], 4 * (old - math.radians(20)))
        task.set_training_epoch(4000)
        for _ in range(4):
            self.step(task, self.at_goal(task, pose))
        torch.testing.assert_close(task.target_quaternion, goal)
        torch.testing.assert_close(result["target_quaternion"], goal)

    def test_stable_hold_requires_consecutive_steps_and_all_gates(self):
        task, pose = self.make_task(count=4)
        pose = self.at_goal(task, pose)
        linear, angular, position = torch.zeros(4, 3), torch.zeros(4, 3), torch.zeros(4)
        linear[1, 0] = 0.031
        angular[2, 2] = 0.401
        position[3] = 0.015
        for _ in range(3):
            result = self.step(task, pose, linear, angular, position)
        self.assertEqual(task.success.tolist(), [True, False, False, False])
        self.assertEqual(result["achieved"].tolist(), [True, False, False, False])
        self.assertEqual(task.hold_steps.tolist(), [3, 0, 0, 0])
        self.step(task, pose)
        self.assertEqual(task.hold_steps.tolist(), [3, 1, 1, 1])
        away = pose.clone()
        away[1, 3:7] = quaternion([1, 0, 0], 11)
        self.step(task, away)
        result = self.step(task, pose)
        self.assertFalse(result["achieved"][1])
        self.assertTrue(result["achieved"][2:].all())
        self.assertEqual(task.hold_steps[1].item(), 1)

    def test_success_and_hold_rewards_cannot_be_farmed(self):
        task, pose = self.make_task(count=1, terminal_on_success=False)
        target = self.at_goal(task, pose)
        paid_hold, paid_bonus = 0., 0.
        for _ in range(2):
            paid_hold += self.step(task, target)["hold_reward"].item()
        self.step(task, pose)  # Interrupted hold, then a fresh attempt.
        for _ in range(4):
            result = self.step(task, target)
            paid_hold += result["hold_reward"].item()
            paid_bonus += result["success_bonus"].item()
        self.assertAlmostEqual(paid_hold, 0.15, places=6)
        self.assertEqual(paid_bonus, 10.)
        self.assertFalse(result["terminal_success"].any())
        leaving = self.step(task, pose)
        self.assertLess(leaving["progress_reward"].item(), 0)
        for _ in range(4):
            result = self.step(task, target)
            self.assertEqual(result["success_bonus"].item(), 0.)
            self.assertEqual(result["hold_reward"].item(), 0.)
        self.assertTrue(task.success.item())
        self.assertFalse(result["goal_timeout"].item())

    def test_timeout_once_and_success_precedes_timeout(self):
        task, pose = self.make_task(count=2, target_timeout_seconds=0.3)
        pose[0, 3:7] = task.target_quaternion[0]
        for _ in range(3):
            result = self.step(task, pose)
        self.assertEqual(result["achieved"].tolist(), [True, False])
        self.assertEqual(result["terminal_success"].tolist(), [True, False])
        self.assertEqual(result["goal_timeout"].tolist(), [False, True])
        self.assertEqual(result["timeout_penalty"].tolist(), [0., -2.])
        result = self.step(task, pose)
        self.assertEqual(result["timeout_penalty"].tolist(), [0., 0.])
        self.assertEqual(result["reward"][1].item(), 0.)

    def test_invalid_states_pay_no_rewards_and_keep_outputs_finite(self):
        task, pose = self.make_task(count=6)
        pose = self.at_goal(task, pose)
        pose[0, 0] = float("nan")
        pose[1, 3:7] = 0
        linear, angular = torch.zeros(6, 3), torch.zeros(6, 3)
        linear[2, 0] = float("inf")
        angular[3, 1] = float("nan")
        position = torch.zeros(6)
        position[4] = float("nan")
        valid = torch.ones(6, dtype=torch.bool)
        valid[5] = False
        result = self.step(task, pose, linear, angular, position, valid)
        self.assertTrue((result["reward"] == 0).all())
        self.assertFalse(result["stable"].any())
        self.assertFalse(task.success.any())
        self.assertTrue(torch.isfinite(task.observation(pose, torch.zeros(6, 3))).all())
        for value in result.values():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.isfinite(value).all())

    def test_reset_changes_only_selected_environments(self):
        task, pose = self.make_task(count=5, target_mode="random")
        self.step(task, self.at_goal(task, pose))
        names = ("target_quaternion", "success", "hold_steps", "max_paid_hold_steps", "goal_age",
                 "initial_error", "previous_error", "best_error", "sampled_max_angle_deg", "timed_out")
        previous = {name: getattr(task, name).clone() for name in names}
        task.set_training_epoch(2001)
        task.reset(torch.tensor([1, 3]), pose)
        for name in names:
            torch.testing.assert_close(getattr(task, name)[[0, 2, 4]], previous[name][[0, 2, 4]])
        self.assertEqual(task.goal_age[[1, 3]].tolist(), [0, 0])
        self.assertEqual(task.hold_steps[[1, 3]].tolist(), [0, 0])
        self.assertEqual(task.sampled_max_angle_deg.tolist(), [30., 120., 30., 120., 30.])

    def test_private_rng_is_reproducible_and_does_not_consume_global_rng(self):
        torch.manual_seed(12345)
        rng = torch.get_rng_state().clone()
        a, pose = self.make_task(count=64, target_mode="random")
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        b, _ = self.make_task(count=64, target_mode="random")
        torch.testing.assert_close(a.target_quaternion, b.target_quaternion)
        a.reset(torch.tensor([3, 8, 22]), pose)
        b.reset(torch.tensor([3, 8, 22]), pose)
        torch.testing.assert_close(a.target_quaternion, b.target_quaternion)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_curriculum_bounds_and_fixed_goal_independence(self):
        task, pose = self.make_task(count=2048, target_mode="random")
        for epoch, maximum in ((1, 30), (1000, 30), (1001, 60), (2001, 120), (3001, 180)):
            old_target = task.target_quaternion.clone()
            task.set_training_epoch(epoch)
            torch.testing.assert_close(task.target_quaternion, old_target)
            task.reset(torch.arange(task.num_envs), pose)
            angles = torch.rad2deg(MODULE.quaternion_distance(task.target_quaternion, pose[:, 3:7]))
            self.assertGreaterEqual(angles.min().item(), 15 - 1e-4)
            self.assertLessEqual(angles.max().item(), maximum + 1e-4)
            self.assertGreater(angles.max().item(), maximum - 1)
        fixed, pose = self.make_task(count=2, target_quaternion_xyzw=[0, 0, 2, 0])
        fixed.set_training_epoch(3001)
        fixed.reset(torch.arange(2), pose)
        torch.testing.assert_close(fixed.target_quaternion, torch.tensor([[0., 0., 1., 0.]] * 2))

    def test_full_so3_sampling_uses_haar_angle_distribution(self):
        task, pose = self.make_task(count=10000, target_mode="random", curriculum_enabled=False,
                                   min_angle_deg=0, max_angle_deg=180)
        relative = MODULE.relative_quaternion(task.target_quaternion, pose[:, 3:7])
        angles = MODULE.quaternion_distance(task.target_quaternion, pose[:, 3:7])
        expected_under_90 = (math.pi / 2 - 1) / math.pi
        actual_under_90 = (angles < math.pi / 2).float().mean().item()
        self.assertAlmostEqual(actual_under_90, expected_under_90, delta=0.015)
        axes = relative[:, :3] / torch.linalg.vector_norm(relative[:, :3], dim=-1, keepdim=True)
        torch.testing.assert_close(axes.mean(0), torch.zeros(3), atol=0.025, rtol=0)
        torch.testing.assert_close(axes.square().mean(0), torch.full((3,), 1 / 3), atol=0.02, rtol=0)

    def test_observation_channels_are_fresh_and_sign_invariant(self):
        task, pose = self.make_task(count=2)
        reference = pose[:, :3] + torch.tensor([0.001, -0.002, 0.003])
        observed = task.observation(pose, reference)
        self.assertEqual(observed.shape, (2, 14))
        torch.testing.assert_close(observed[:, :4], task.target_quaternion)
        torch.testing.assert_close(observed[:, 4:8], MODULE.relative_quaternion(task.target_quaternion, pose[:, 3:7]))
        torch.testing.assert_close(observed[:, 8:11], reference - pose[:, :3])
        torch.testing.assert_close(observed[:, 11:], torch.zeros(2, 3))
        flipped = pose.clone()
        flipped[:, 3:7] *= -1
        torch.testing.assert_close(task.observation(flipped, reference), observed)
        goal_pose = self.at_goal(task, pose)
        self.step(task, goal_pose)
        observed = task.observation(goal_pose, reference)
        torch.testing.assert_close(observed[:, 4:8], torch.tensor([[0., 0., 0., 1.]] * 2))
        torch.testing.assert_close(observed[:, 11], torch.full((2,), 1 / 3))
        torch.testing.assert_close(observed[:, 12], torch.full((2,), 1 / task.timeout_steps))

    def test_configuration_and_reset_validation(self):
        invalid = ({"min_angle_deg": 31}, {"max_angle_deg": 181}, {"rotation_tolerance_deg": 0},
                   {"target_seed": True}, {"target_mode": "other"}, {"target_quaternion_xyzw": [0, 0, 0, 0]},
                   {"target_quaternion_xyzw": [float("nan"), 0, 0, 1]},
                   {"curriculum_epochs": [2, 10]}, {"curriculum_max_angles_deg": [30, 20, 120, 180]},
                   {"hold_seconds": 30}, {"timeout_penalty": 1}, {"position_tolerance": 0})
        for config in invalid:
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.make_task(**config)
        task, pose = self.make_task()
        pose[2, 3:7] = 0
        with self.assertRaises(ValueError):
            task.reset(torch.tensor([2]), pose)
        task.reset(torch.tensor([1]), pose)
        with self.assertRaises(ValueError):
            task.set_training_epoch(-1)


if __name__ == "__main__":
    unittest.main()
