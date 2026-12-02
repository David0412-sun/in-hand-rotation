"""CPU regressions for changing orientation goals without resetting physics."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from _support import extract_class as extract_methods, load_file


ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / "isaacgymenvs/tasks/rapid_hand_rotation.py"
MODULE = load_file(
    "interactive_goal_task_under_test", ROOT / "isaacgymenvs/utils/goal_orientation_task.py")
GoalOrientationTask = MODULE.GoalOrientationTask
VIEWER_MODULE = load_file(
    "interactive_goal_viewer_under_test", ROOT / "isaacgymenvs/utils/goal_pose_viewer.py")
GOAL_BUFFERS = ("target_quaternion", "initial_error", "previous_error", "best_error",
                "sampled_max_angle_deg", "hold_steps", "max_paid_hold_steps", "goal_age",
                "success", "timed_out")


def quaternion(axis, degrees):
    axis = torch.as_tensor(axis, dtype=torch.float32)
    axis = axis / torch.linalg.vector_norm(axis)
    half = math.radians(degrees) / 2
    return torch.cat((axis * math.sin(half), torch.tensor([math.cos(half)])))


def extract_class(methods, base=object, namespace=None):
    """Execute the real environment method ASTs without importing Isaac Gym."""
    context = {"torch": torch, "np": np, "math": math}
    context.update(namespace or {})
    return extract_methods(ENV_FILE, "RapidHandRotation", "InteractiveEnv", methods,
                           base=base, namespace=context)


def make_reward_env(interactive):
    env = extract_class(["_compute_goal_orientation_reward"])()
    count = 5
    env.cfg = {"env": {"dropHeightLocal": -.02, "maxObjectDistance": .18,
                       "fingerDistancePenaltyScale": 0., "actionPenaltyScale": 0.,
                       "velocityPenaltyScale": 0.}}
    env.device = env.rl_device = "cpu"
    env.num_envs = count
    env.goal_interactive_enabled = interactive
    env._goal_success_records = {}
    env.rotation_control_dt = .1
    env.object_state = torch.zeros(count, 13)
    env.object_state[:, 6] = 1.
    env.object_pos = env.object_state[:, :3]
    env.object_reference_local = torch.zeros(count, 3)
    env._object_states_in_hand_frame = lambda states: states.clone()
    env.palm_normal_local = torch.tensor([0., 0., 1.]).expand(count, -1)
    env.rigid_body_state_tensor = torch.zeros(count * 5, 13)
    env.fingertip_body_indices = torch.arange(count * 5).reshape(count, 5)
    env.dof_state = torch.zeros(count, 20, 2)
    env.dof_vel = env.dof_state[:, :, 1]
    env.tactile_forces = torch.zeros(count, 15, 3)
    env.tactile_force_norm = torch.zeros(count, 15)
    env.tactile_contacts = torch.zeros(count, 15)
    env.actions = torch.zeros(count, 20)
    env.goal_orientation_task = GoalOrientationTask(dict(
        target_mode="fixed", target_quaternion_xyzw=[0., 0., 0., 1.],
        hold_seconds=.1, target_timeout_seconds=.2), count, "cpu", .1)
    env.goal_orientation_task.reset(torch.arange(count), env.object_state[:, :7])
    env.goal_orientation_position_distance = .01
    env.goal_orientation_terminal = torch.zeros(count, dtype=torch.bool)
    env.reset_buf = torch.zeros(count, dtype=torch.long)
    env.rew_buf = torch.zeros(count)
    env.progress_buf = torch.ones(count, dtype=torch.long)
    env.max_episode_length = 250
    env.obs_buf = torch.full((count, 259), -17.)
    env.states_buf = torch.full((count, 155), -19.)
    env.obs_slices = {"orientation_goal": slice(245, 259)}
    env.state_slices = {"orientation_goal": slice(141, 155)}
    env.extras = {"episode": {"stale": 1}}
    # Success, goal timeout, episode horizon, physical drop, invalid physics.
    env.object_state[1:3, 3:7] = quaternion([0, 1, 0], 90)
    env.goal_orientation_task.goal_age[1] = 1
    env.progress_buf[2] = 251
    env.object_state[3, 2] = -.1
    env.object_state[4, 7] = float("nan")
    return env


class RetargetTests(unittest.TestCase):
    def make_task(self, count=4, **overrides):
        config = dict(target_seed=42, target_mode="fixed", hold_seconds=.2,
                      target_quaternion_xyzw=[0., 0., 0., 1.])
        config.update(overrides)
        task = GoalOrientationTask(config, count, "cpu", .1)
        pose = torch.zeros(count, 7)
        pose[:, :3] = torch.tensor([.02, -.07, .11])
        pose[:, 3:7] = quaternion([1, 2, 3], 50)
        task.reset(torch.arange(count), pose)
        return task, pose

    def step(self, task, pose):
        return task.update(pose, torch.zeros(task.num_envs, 3), torch.zeros(task.num_envs, 3),
                           torch.zeros(task.num_envs), torch.ones(task.num_envs, dtype=torch.bool))

    def snapshot(self, task):
        return {name: getattr(task, name).clone() for name in GOAL_BUFFERS}

    def test_manual_retarget_changes_only_selected_goal_and_reinitializes_errors(self):
        task, pose = self.make_task()
        for name in ("hold_steps", "max_paid_hold_steps", "goal_age"):
            getattr(task, name).fill_(7)
        task.success.fill_(True)
        task.timed_out.fill_(True)
        before, pose_before = self.snapshot(task), pose.clone()
        ids = torch.tensor([3, 1])
        targets = torch.stack((quaternion([1, 0, 0], 80), quaternion([0, 1, 0], -40))) * 3
        targets_before = targets.clone()
        task.set_training_epoch(2001)
        task.retarget(ids, pose, target_quaternions=targets)
        for name in GOAL_BUFFERS:
            torch.testing.assert_close(getattr(task, name)[[0, 2]], before[name][[0, 2]])
        torch.testing.assert_close(task.target_quaternion[ids], MODULE.canonical_quaternion(targets))
        errors = MODULE.quaternion_distance(targets, pose[ids, 3:7])
        for name in ("initial_error", "previous_error", "best_error"):
            torch.testing.assert_close(getattr(task, name)[ids], errors)
        for name in ("hold_steps", "max_paid_hold_steps", "goal_age", "success", "timed_out"):
            self.assertFalse(getattr(task, name)[ids].any(), name)
        torch.testing.assert_close(task.sampled_max_angle_deg[ids], torch.full((2,), 120.))
        torch.testing.assert_close(pose, pose_before, rtol=0, atol=0)
        torch.testing.assert_close(targets, targets_before, rtol=0, atol=0)

    def test_success_then_new_goal_can_hold_and_earn_bonus_again(self):
        task, pose = self.make_task(count=1, terminal_on_success=False)
        pose[:, 3:7] = task.target_quaternion
        self.step(task, pose)
        result = self.step(task, pose)
        self.assertTrue(task.success.item())
        self.assertEqual(result["success_bonus"].item(), task.success_scale)
        self.assertEqual(self.step(task, pose)["success_bonus"].item(), 0.)
        goal_b = quaternion([0, 1, 0], 75)[None]
        before = pose.clone()
        task.retarget(torch.tensor([0]), pose, target_quaternions=goal_b)
        torch.testing.assert_close(pose, before, rtol=0, atol=0)
        self.assertFalse(task.success.item())
        result = self.step(task, pose)
        self.assertEqual(result["progress_reward"].item(), 0.)
        self.assertEqual(result["success_bonus"].item(), 0.)
        self.assertEqual(task.hold_steps.item(), 0)
        pose[:, 3:7] = goal_b  # A later physical pose reaching the newly requested goal.
        first, second = self.step(task, pose), self.step(task, pose)
        self.assertAlmostEqual(first["hold_reward"].item() + second["hold_reward"].item(),
                               task.hold_scale * task.hold_required)
        self.assertEqual(second["success_bonus"].item(), task.success_scale)
        self.assertTrue(task.success.item())
        self.assertEqual(self.step(task, pose)["success_bonus"].item(), 0.)

    def test_timed_out_goal_can_be_rearmed_without_changing_the_object(self):
        task, pose = self.make_task(count=1, target_timeout_seconds=.2)
        self.step(task, pose)
        self.step(task, pose)
        self.assertTrue(task.timed_out.item())
        before = pose.clone()
        task.retarget([0], pose, target_quaternions=pose[:, 3:7])
        self.assertFalse(task.timed_out.item())
        self.assertEqual(task.goal_age.item(), 0)
        torch.testing.assert_close(pose, before, rtol=0, atol=0)
        self.step(task, pose)
        self.assertTrue(self.step(task, pose)["achieved"].item())

    def test_random_retarget_uses_current_pose_even_with_fixed_reset_configuration(self):
        task, pose = self.make_task(count=32)
        other, other_pose = self.make_task(count=32)
        pose[:, 3:7] = quaternion([1, 0, 0], 95)
        other_pose[:, 3:7] = quaternion([0, 1, 0], -65)
        before = pose.clone()
        ids = torch.arange(task.num_envs)
        task.retarget(ids, pose)
        other.retarget(ids, other_pose)
        deltas = MODULE.relative_quaternion(task.target_quaternion, pose[:, 3:7])
        other_deltas = MODULE.relative_quaternion(other.target_quaternion, other_pose[:, 3:7])
        torch.testing.assert_close(deltas, other_deltas, atol=2e-7, rtol=1e-5)
        angles = torch.rad2deg(MODULE.quaternion_distance(task.target_quaternion, pose[:, 3:7]))
        self.assertGreaterEqual(angles.min().item(), 15 - 1e-4)
        self.assertLessEqual(angles.max().item(), 30 + 1e-4)
        self.assertFalse(torch.allclose(task.target_quaternion, task.fixed_target_quaternion.expand_as(deltas)))
        torch.testing.assert_close(pose, before, rtol=0, atol=0)

    def test_retarget_uses_private_rng_and_manual_commands_do_not_consume_it(self):
        task, pose = self.make_task(count=8)
        other, _ = self.make_task(count=8)
        global_before = torch.get_rng_state().clone()
        private_before = task._target_generator.get_state().clone()
        task.retarget([2], pose, target_quaternions=quaternion([1, 0, 0], 90)[None])
        self.assertTrue(torch.equal(task._target_generator.get_state(), private_before))
        task.retarget([7, 3], pose)
        other.retarget([7, 3], pose)
        torch.testing.assert_close(task.target_quaternion[[7, 3]], other.target_quaternion[[7, 3]])
        self.assertTrue(torch.equal(torch.get_rng_state(), global_before))

    def test_sign_and_scale_equivalent_targets_have_identical_task_state(self):
        task, pose = self.make_task(count=2)
        targets = torch.stack((quaternion([1, 2, 3], 73), torch.tensor([1., 0., 0., 0.])))
        task.retarget([0, 1], pose, target_quaternions=targets)
        expected = self.snapshot(task)
        task.retarget([0, 1], pose, target_quaternions=-targets * 7)
        for name in GOAL_BUFFERS:
            torch.testing.assert_close(getattr(task, name), expected[name], atol=2e-7, rtol=1e-5)
        flipped_pose = pose.clone()
        flipped_pose[:, 3:7] *= -1
        torch.testing.assert_close(task.observation(pose, pose[:, :3]),
                                   task.observation(flipped_pose, pose[:, :3]))

    def test_invalid_requests_are_rejected_before_any_task_or_rng_mutation(self):
        task, pose = self.make_task(count=3)
        invalid_pose = pose.clone()
        invalid_pose[1, 3:7] = 0
        nan_pose = pose.clone()
        nan_pose[1, 0] = float("nan")
        requests = [
            ([-1], pose, None), ([3], pose, None), ([[1]], pose, None),
            ([1], pose[:, :6], None), ([1], invalid_pose, None), ([1], nan_pose, None),
            ([1], pose, torch.zeros(1, 4)),
            ([1], pose, torch.tensor([[0., 0., float("nan"), 1.]])),
            ([1], pose, torch.tensor([[0., 0., 0., float("inf")]])),
            ([1], pose, torch.tensor([0., 0., 0., 1.])),
            ([2, 1], pose, torch.tensor([[0., 0., 0., 1.]])),
        ]
        for ids, current, targets in requests:
            with self.subTest(ids=ids, pose_shape=current.shape, targets=targets):
                before = self.snapshot(task)
                private_before = task._target_generator.get_state().clone()
                global_before = torch.get_rng_state().clone()
                with self.assertRaises((ValueError, TypeError)):
                    task.retarget(ids, current, target_quaternions=targets)
                for name in GOAL_BUFFERS:
                    torch.testing.assert_close(getattr(task, name), before[name], rtol=0, atol=0)
                self.assertTrue(torch.equal(task._target_generator.get_state(), private_before))
                self.assertTrue(torch.equal(torch.get_rng_state(), global_before))

    def test_unselected_invalid_pose_is_ignored_and_empty_retarget_is_noop(self):
        task, pose = self.make_task(count=3)
        pose[2] = float("nan")
        before = self.snapshot(task)
        private_before = task._target_generator.get_state().clone()
        task.retarget([], pose)
        for name in GOAL_BUFFERS:
            torch.testing.assert_close(getattr(task, name), before[name], rtol=0, atol=0)
        self.assertTrue(torch.equal(task._target_generator.get_state(), private_before))
        task.retarget([0], pose)
        for name in GOAL_BUFFERS:
            torch.testing.assert_close(getattr(task, name)[[1, 2]], before[name][[1, 2]], rtol=0, atol=0)

    def test_training_resets_preserve_fixed_and_random_target_behavior(self):
        fixed, pose = self.make_task(count=2)
        fixed.retarget([0], pose, target_quaternions=quaternion([0, 0, 1], 120)[None])
        fixed.reset([0], pose)
        torch.testing.assert_close(fixed.target_quaternion[0], fixed.fixed_target_quaternion)
        random_a, pose = self.make_task(count=16, target_mode="random")
        random_b, _ = self.make_task(count=16, target_mode="random")
        random_a.reset([4, 8, 1], pose)
        random_b.retarget([4, 8, 1], pose)
        for name in GOAL_BUFFERS:
            torch.testing.assert_close(getattr(random_a, name), getattr(random_b, name))


class InteractiveTerminalTests(unittest.TestCase):
    def test_interactive_success_timeout_and_horizon_preserve_the_episode(self):
        env = make_reward_env(interactive=True)
        before = env.object_state.clone()
        env._compute_goal_orientation_reward()
        self.assertEqual(env.reset_buf.tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(env.goal_orientation_terminal.tolist(), [False, False, False, True, True])
        self.assertEqual(env.goal_orientation_task.success.tolist(), [True, False, False, False, False])
        self.assertTrue(env.goal_orientation_task.timed_out[1].item())
        self.assertTrue(torch.isfinite(env.rew_buf).all())
        torch.testing.assert_close(env.object_state, before, equal_nan=True, rtol=0, atol=0)
        expected = env.goal_orientation_task.observation(env.object_state[:, :7], env.object_reference_local)
        torch.testing.assert_close(env.obs_buf[:, 245:], expected)
        torch.testing.assert_close(env.states_buf[:, 141:], expected)
        self.assertTrue((env.obs_buf[:, :245] == -17).all())
        self.assertTrue((env.states_buf[:, :141] == -19).all())

    def test_training_mode_keeps_success_timeout_and_episode_limit_resets(self):
        env = make_reward_env(interactive=False)
        env._compute_goal_orientation_reward()
        self.assertEqual(env.reset_buf.tolist(), [1, 1, 1, 1, 1])
        self.assertEqual(env.goal_orientation_terminal.tolist(), [True, True, False, True, True])
        self.assertEqual(env.goal_orientation_result["terminal_success"].tolist(),
                         [True, False, False, False, False])


class InteractiveCommandTests(unittest.TestCase):
    def setUp(self):
        # Keep the real imported helpers while bypassing the package's GPU imports.
        shim = patch.dict(sys.modules, {
            "isaacgymenvs.utils.goal_orientation_task": MODULE,
            "isaacgymenvs.utils.goal_pose_viewer": VIEWER_MODULE})
        shim.start()
        self.addCleanup(shim.stop)

    def make_env(self, base=object, extra_methods=()):
        methods = ["_queue_goal_pose_command", "_apply_goal_pose_commands", "_goal_pose_env_id"]
        env = extract_class(methods + list(extra_methods), base=base)()
        env.device = env.rl_device = "cpu"
        env.num_envs = 3
        env.goal_interactive_enabled = True
        env._goal_pose_commands = []
        env._goal_interactive_generation = {}
        env._goal_target_indices = {}
        env._goal_previous_targets = {}
        env._goal_success_records = {}
        env.goal_pose_config = {"env_id": -1}
        env.hand_camera = SimpleNamespace(selected_id=1)
        env.rotation_control_dt = .1
        env.root_state_tensor = torch.arange(39, dtype=torch.float32).reshape(3, 13) * .01
        env.root_state_tensor[:, 3:7] = quaternion([1, 0, 0], 55)
        env.object_indices = torch.arange(3)
        env.object_reference_local = torch.tensor([[.02, -.03, .04]]).expand(3, -1).clone()
        # A nonidentity BASE transform catches use of raw/world orientation.
        inverse = quaternion([0, 1, 0], -35).expand(3, -1)
        def local(states):
            result = states.clone()
            result[:, :3] -= torch.tensor([.2, -.1, .3])
            result[:, 3:7] = MODULE.quaternion_multiply(inverse, states[:, 3:7])
            return result
        env._object_states_in_hand_frame = local
        env.goal_orientation_task = GoalOrientationTask(dict(target_mode="fixed", target_seed=42), 3, "cpu", .1)
        env.goal_orientation_task.reset(torch.arange(3), local(env.root_state_tensor)[:, :7])
        env.obs_buf = torch.full((3, 259), -17.)
        env.states_buf = torch.full((3, 155), -19.)
        env.obs_slices = {"orientation_goal": slice(245, 259)}
        env.state_slices = {"orientation_goal": slice(141, 155)}
        goal = env.goal_orientation_task.observation(local(env.root_state_tensor)[:, :7], env.object_reference_local)
        env.obs_buf[:, 245:] = goal
        env.states_buf[:, 141:] = goal
        env.dof_state_tensor = torch.full((60, 2), .27)
        env.prev_targets = torch.full((3, 20), .31)
        env.cur_targets = torch.full((3, 20), .32)
        env.actions = torch.full((3, 20), .33)
        env.obs_history = torch.full((3, 4, 58), .34)
        env.progress_buf = torch.tensor([260, 350, 410])
        env.reset_buf = torch.zeros(3, dtype=torch.long)
        env.timeout_buf = torch.zeros(3, dtype=torch.bool)
        env.goal_orientation_terminal = torch.zeros(3, dtype=torch.bool)
        env.gym = SimpleNamespace()  # Any attempt to write physics is an error.
        return env

    def protected(self, env):
        names = ("root_state_tensor", "dof_state_tensor", "prev_targets", "cur_targets", "actions",
                 "obs_history", "progress_buf", "object_reference_local", "reset_buf", "timeout_buf")
        return {name: getattr(env, name).clone() for name in names}

    def test_manual_command_is_deferred_bound_to_env_and_changes_only_goal_observations(self):
        env = self.make_env()
        task = env.goal_orientation_task
        task.target_quaternion[1] = quaternion([1, 0, 0], 65)
        old_goal = task.target_quaternion.clone()
        protected, old_obs, old_states = self.protected(env), env.obs_buf.clone(), env.states_buf.clone()
        command = dict(kind="rotate", env_id=1, axis=[0., 0., 1.], angle_deg=30.)
        env._queue_goal_pose_command(command)
        command["axis"][0] = 999  # Queue owns its payload, including mutable arrays.
        command["angle_deg"] = 180
        env.hand_camera.selected_id = 2
        torch.testing.assert_close(task.target_quaternion, old_goal)
        self.assertTrue(env._apply_goal_pose_commands())
        expected = MODULE.quaternion_multiply(quaternion([0, 0, 1], 30), old_goal[1])
        torch.testing.assert_close(task.target_quaternion[1], MODULE.canonical_quaternion(expected))
        torch.testing.assert_close(task.target_quaternion[[0, 2]], old_goal[[0, 2]])
        for name, value in protected.items():
            torch.testing.assert_close(getattr(env, name), value, rtol=0, atol=0)
        torch.testing.assert_close(env.obs_buf[:, :245], old_obs[:, :245], rtol=0, atol=0)
        torch.testing.assert_close(env.states_buf[:, :141], old_states[:, :141], rtol=0, atol=0)
        local = env._object_states_in_hand_frame(env.root_state_tensor)
        goal = task.observation(local[:, :7], env.object_reference_local)
        torch.testing.assert_close(env.obs_buf[:, 245:], goal)
        torch.testing.assert_close(env.states_buf[:, 141:], goal)
        self.assertFalse(env._apply_goal_pose_commands())

    def test_absolute_euler_and_random_goals_use_base_frame(self):
        env = self.make_env()
        env._queue_goal_pose_command(dict(kind="euler", env_id=1, angles_deg=[25., -40., 70.]))
        env._apply_goal_pose_commands()
        expected = MODULE.quaternion_multiply(quaternion([0, 0, 1], 70),
            MODULE.quaternion_multiply(quaternion([0, 1, 0], -40), quaternion([1, 0, 0], 25)))
        torch.testing.assert_close(env.goal_orientation_task.target_quaternion[1], expected)
        env._queue_goal_pose_command(dict(kind="random", env_id=1))
        env._apply_goal_pose_commands()
        local = env._object_states_in_hand_frame(env.root_state_tensor)
        angle = torch.rad2deg(MODULE.quaternion_distance(
            env.goal_orientation_task.target_quaternion[1], local[1, 3:7])).item()
        self.assertGreaterEqual(angle, 15 - 1e-4)
        self.assertLessEqual(angle, 30 + 1e-4)
        self.assertEqual(env._goal_target_indices, {1: 3})

    def test_command_from_before_physical_reset_is_discarded(self):
        env = self.make_env()
        env._queue_goal_pose_command(dict(kind="random", env_id=1))
        before = env.goal_orientation_task.target_quaternion.clone()
        private_before = env.goal_orientation_task._target_generator.get_state().clone()
        env._goal_interactive_generation[1] = 1
        self.assertFalse(env._apply_goal_pose_commands())
        torch.testing.assert_close(env.goal_orientation_task.target_quaternion, before)
        self.assertTrue(torch.equal(private_before, env.goal_orientation_task._target_generator.get_state()))
        self.assertEqual(env._goal_target_indices, {})
        self.assertEqual(env._goal_pose_commands, [])

    def test_new_goal_retains_success_measurements_from_achievement_time(self):
        env = self.make_env()
        env.goal_orientation_task.success[1] = True
        env.goal_orientation_task.goal_age[1] = 1234
        record = dict(rotation_error_deg=2.5, position_error_mm=1.2, age_seconds=4.7)
        env._goal_success_records[1] = record.copy()
        env._queue_goal_pose_command(dict(kind="random", env_id=1))
        env._apply_goal_pose_commands()
        self.assertEqual(env._goal_previous_targets[1], dict(record, status="SUCCESS"))
        self.assertNotIn(1, env._goal_success_records)
        self.assertFalse(env.goal_orientation_task.success[1].item())
        self.assertEqual(env.goal_orientation_task.goal_age[1].item(), 0)

    def test_invalid_commands_never_enter_the_queue_or_change_state(self):
        env = self.make_env()
        invalid = [dict(kind="random", env_id=-1), dict(kind="random", env_id=3),
                   dict(kind="random", env_id=True), dict(kind="random", env_id=1.5),
                   dict(kind="other", env_id=1),
                   dict(kind="rotate", env_id=1, axis=[0, 0, 0], angle_deg=5),
                   dict(kind="rotate", env_id=1, axis=[0, 0, 1], angle_deg=float("nan")),
                   dict(kind="euler", env_id=1, angles_deg=[0, float("inf"), 0]),
                   dict(kind="euler", env_id=1, angles_deg=[0, 1])]
        before = env.goal_orientation_task.target_quaternion.clone()
        for command in invalid:
            with self.subTest(command=command), self.assertRaises(ValueError):
                env._queue_goal_pose_command(command)
            self.assertEqual(env._goal_pose_commands, [])
            torch.testing.assert_close(env.goal_orientation_task.target_quaternion, before)
        env.goal_interactive_enabled = False
        with self.assertRaises(ValueError):
            env._queue_goal_pose_command(dict(kind="random", env_id=1))

    def test_step_commits_after_physics_and_returns_fresh_goal_without_reset(self):
        events = []
        class FakePhysics:
            def step(self, actions):
                events.append("physics")
                self.root_state_tensor[:, 3:7] = quaternion([0, 1, 0], 80)
                return self._pack_observations(), self.rew_buf, self.reset_buf, {"time_outs": self.timeout_buf}
        env = self.make_env(base=FakePhysics, extra_methods=["step"])
        env.dataset_collector = None
        env.six_face_enabled = False
        env.goal_orientation_enabled = True
        env.hand_camera = None
        env.goal_pose_enabled = False
        env.goal_pose_panel = None
        env.rotation_stall_enabled = False
        env.rew_buf = torch.tensor([1., 2., 3.])
        env._pack_observations = lambda: {"obs": env.obs_buf.clone()}
        def forbidden_reset(*args, **kwargs):
            self.fail("Changing the goal must not reset physics or recompute history")
        env.reset_idx = forbidden_reset
        env.compute_observations = forbidden_reset
        env._queue_goal_pose_command(dict(kind="random", env_id=1))
        obs, rewards, dones, _ = env.step(torch.zeros(3, 20))
        self.assertEqual(events, ["physics"])
        self.assertEqual(dones.tolist(), [0, 0, 0])
        self.assertEqual(rewards.tolist(), [1., 2., 3.])
        torch.testing.assert_close(obs["obs"][:, 245:249], env.goal_orientation_task.target_quaternion)
        actual = env._object_states_in_hand_frame(env.root_state_tensor)
        angle = torch.rad2deg(MODULE.quaternion_distance(
            env.goal_orientation_task.target_quaternion[1], actual[1, 3:7])).item()
        self.assertGreaterEqual(angle, 15 - 1e-4)
        self.assertLessEqual(angle, 30 + 1e-4)

    def test_step_rewards_the_completed_goal_before_committing_the_next_goal(self):
        class FakePhysics:
            def step(self, actions):
                self._compute_goal_orientation_reward()
                self.timeout_buf = ((self.progress_buf >= self.max_episode_length - 1)
                                    & (self.reset_buf != 0))
                return self._pack_observations(), self.rew_buf, self.reset_buf, {"time_outs": self.timeout_buf}
        env = self.make_env(base=FakePhysics, extra_methods=["step", "_compute_goal_orientation_reward"])
        env.__dict__.update(make_reward_env(interactive=True).__dict__)
        env.object_state.zero_()
        env.object_state[:, 6] = 1
        env.root_state_tensor = env.object_state
        env.object_indices = torch.arange(env.num_envs)
        env.goal_orientation_task.reset(torch.arange(env.num_envs), env.object_state[:, :7])
        env.progress_buf.fill_(350)  # Target changes remain usable past the original horizon.
        env.timeout_buf = torch.zeros(env.num_envs, dtype=torch.bool)
        env.dataset_collector = None
        env.six_face_enabled = False
        env.goal_orientation_enabled = True
        env.hand_camera = None
        env.goal_pose_enabled = False
        env.goal_pose_panel = None
        env.rotation_stall_enabled = False
        env._pack_observations = lambda: {"obs": env.obs_buf.clone()}
        def forbidden_reset(*args, **kwargs):
            self.fail("Success, horizon, and a new target must preserve the physical episode")
        env.reset_idx = forbidden_reset
        env.compute_observations = forbidden_reset
        env._queue_goal_pose_command(dict(kind="euler", env_id=1, angles_deg=[0., 0., 90.]))
        before = env.root_state_tensor.clone()
        obs, rewards, dones, infos = env.step(torch.zeros(env.num_envs, 20))
        task = env.goal_orientation_task
        self.assertEqual(dones.tolist(), [0] * env.num_envs)
        self.assertFalse(infos["time_outs"].any())
        self.assertEqual(env.goal_orientation_result["achieved"].tolist(), [True] * env.num_envs)
        torch.testing.assert_close(rewards, torch.full((env.num_envs,),
            task.success_scale + task.hold_scale - task.step_penalty))
        self.assertFalse(task.success[1].item())
        self.assertEqual(task.goal_age[1].item(), 0)
        self.assertEqual(env._goal_previous_targets[1]["status"], "SUCCESS")
        self.assertEqual(env._goal_previous_targets[1]["age_seconds"], .1)
        torch.testing.assert_close(obs["obs"][1, 245:249], quaternion([0, 0, 1], 90))
        torch.testing.assert_close(env.root_state_tensor, before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
