#!/usr/bin/env python
"""CPU-only checks for goal/ground-truth pose display, without Gym or Tk."""

import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from _support import extract_class, load_file


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "isaacgymenvs/utils/goal_pose_viewer.py"
viewer = load_file("goal_pose_viewer_for_test", MODULE_PATH)


def state(**overrides):
    result = dict(env_id=2, half_extent=0.0375,
                  rotation_tolerance_deg=10.0, position_tolerance_mm=15.0,
                  max_linear_speed=0.03, max_angular_speed=0.4,
                  hold_seconds=0.2, hold_required_seconds=0.5,
                  age_seconds=1.5, success=False, timed_out=False, valid=True)
    result.update(overrides)
    return result


def identity_inputs():
    actual = np.array([0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0.])
    hand = np.array([0., 0., 0., 0., 0., 0., 1.])
    reference = np.zeros(3)
    target = np.array([0., 0., 0., 1.])
    env_hand = np.zeros(3)
    return actual, hand, reference, target, env_hand


def snapshot(overrides=None, **state_overrides):
    values = list(identity_inputs())
    for index, value in (overrides or {}).items():
        values[index] = value
    return viewer.pose_snapshot(*values, state(**state_overrides))


class QuaternionTests(unittest.TestCase):
    def test_xyzw_matrix_rotates_local_x_towards_y(self):
        half = math.sqrt(0.5)
        quaternion = np.array([0., 0., half, half])
        expected = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        np.testing.assert_allclose(viewer.quaternion_matrix(quaternion), expected, atol=1e-7)
        np.testing.assert_allclose(viewer.quaternion_matrix(-7 * quaternion), expected, atol=1e-7)

    def test_hamilton_product_applies_right_rotation_first(self):
        half = math.sqrt(0.5)
        around_x = np.array([half, 0., 0., half])
        around_z = np.array([0., 0., half, half])
        product = viewer.quaternion_product(around_x, around_z)
        expected = viewer.quaternion_matrix(around_x) @ viewer.quaternion_matrix(around_z)
        np.testing.assert_allclose(viewer.quaternion_matrix(product), expected, atol=1e-7)

    def test_invalid_quaternions_raise_instead_of_drawing_identity(self):
        for value in ([0., 0., 0., 0.], [math.nan, 0., 0., 1.], [0., math.inf, 0., 1.]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                viewer.quaternion_matrix(value)


class PoseSnapshotTests(unittest.TestCase):
    def test_rotated_hand_and_grid_offset_are_converted_once(self):
        half = math.sqrt(0.5)
        hand_quaternion = np.array([-half, 0., 0., half])
        actual_local_quaternion = np.array([0., 0., half, half])
        hand_rotation = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
        hand_position = np.array([4., 7., 0.3])
        env_hand_position = np.array([0., 0., 0.3])
        actual_local_position = np.array([0.01, -0.05, 0.1])
        reference = np.array([0.005, -0.0715, 0.11])
        actual = np.zeros(13)
        actual[:3] = hand_position + hand_rotation @ actual_local_position
        actual[3:7] = viewer.quaternion_product(hand_quaternion, actual_local_quaternion)
        actual[7:10] = hand_rotation @ np.array([0.01, 0.02, 0.])
        actual[10:13] = hand_rotation @ np.array([0.1, 0., 0.2])
        result = viewer.pose_snapshot(actual, np.r_[hand_position, hand_quaternion],
                                      reference, [0., 0., 0., 1.], env_hand_position, state())
        np.testing.assert_allclose(result["actual_position"], actual_local_position, atol=1e-7)
        np.testing.assert_allclose(result["target_position"], reference, atol=1e-7)
        np.testing.assert_allclose(viewer.quaternion_matrix(result["actual_quaternion"]),
                                   viewer.quaternion_matrix(actual_local_quaternion), atol=1e-7)
        np.testing.assert_allclose(result["actual_position_env"],
                                   env_hand_position + hand_rotation @ actual_local_position, atol=1e-7)
        np.testing.assert_allclose(result["target_position_env"],
                                   [0.005, 0.11, 0.3715], atol=1e-7)
        np.testing.assert_allclose(viewer.quaternion_matrix(result["target_quaternion_env"]),
                                   hand_rotation, atol=1e-7)
        np.testing.assert_allclose(viewer.quaternion_matrix(result["actual_quaternion_env"]),
                                   viewer.quaternion_matrix(actual[3:7]), atol=1e-7)
        self.assertAlmostEqual(result["rotation_error_deg"], 90.0, places=5)
        self.assertAlmostEqual(result["position_error_mm"],
                               1000 * np.linalg.norm(actual_local_position - reference), places=5)
        self.assertAlmostEqual(result["linear_speed"], math.sqrt(0.0005), places=7)
        self.assertAlmostEqual(result["angular_speed"], math.sqrt(0.05), places=7)

    def test_quaternion_sign_does_not_change_orientation_error(self):
        half = math.sqrt(0.5)
        actual, hand, reference, target, env_hand = identity_inputs()
        actual[3:7] = [0., 0., half, half]
        positive = viewer.pose_snapshot(actual, hand, reference, target, env_hand, state())
        negative = viewer.pose_snapshot(actual, hand, reference, -target, env_hand, state())
        self.assertAlmostEqual(positive["rotation_error_deg"], 90.0, places=5)
        self.assertAlmostEqual(negative["rotation_error_deg"], 90.0, places=5)
        actual[3:7] = -target
        equivalent = viewer.pose_snapshot(actual, hand, reference, target, env_hand, state())
        self.assertAlmostEqual(equivalent["rotation_error_deg"], 0.0, places=7)

    def test_snapshot_and_geometry_do_not_mutate_inputs(self):
        values = list(identity_inputs())
        before = [value.copy() for value in values]
        status = state()
        before_status = copy.deepcopy(status)
        result = viewer.pose_snapshot(*values, status)
        viewer.scene_lines(result, 0.1)
        for value, original in zip(values, before):
            np.testing.assert_array_equal(value, original)
        self.assertEqual(status, before_status)
        # A displayed frame must remain independent of the live simulation buffers.
        values[0][:3] = 9
        values[3][:] = [1., 0., 0., 0.]
        np.testing.assert_array_equal(result["actual_position"], before[0][:3])
        np.testing.assert_array_equal(result["target_quaternion"], before[3])

    def test_new_reset_target_and_cleared_hold_are_immediately_visible(self):
        values = list(identity_inputs())
        first = viewer.pose_snapshot(*values, state(hold_seconds=0.5, success=True))
        values[3][:] = [1., 0., 0., 0.]
        second = viewer.pose_snapshot(*values, state(hold_seconds=0., age_seconds=0., success=False))
        self.assertAlmostEqual(first["rotation_error_deg"], 0.)
        self.assertAlmostEqual(second["rotation_error_deg"], 180.)
        np.testing.assert_allclose(second["target_quaternion"], [1., 0., 0., 0.])
        self.assertEqual(second["hold_seconds"], 0.)
        self.assertFalse(second["success"])
        self.assertEqual(second["age_seconds"], 0.)

    def test_stability_requires_orientation_position_and_both_speed_gates(self):
        self.assertTrue(snapshot()["stable"])
        actual = identity_inputs()[0]
        actual[0] = 0.02
        self.assertFalse(snapshot({0: actual})["stable"])
        actual = identity_inputs()[0]
        actual[7] = 0.031
        self.assertFalse(snapshot({0: actual})["stable"])
        actual = identity_inputs()[0]
        actual[10] = 0.401
        self.assertFalse(snapshot({0: actual})["stable"])
        self.assertFalse(snapshot({3: [0., 0., math.sqrt(0.5), math.sqrt(0.5)]})["stable"])
        self.assertFalse(snapshot(valid=False)["stable"])
        self.assertFalse(snapshot(timed_out=True)["stable"])

    def test_invalid_pose_is_displayable_without_invalid_line_vertices(self):
        for bad_value in ("position_nan", "quaternion_zero", "velocity_inf"):
            actual = identity_inputs()[0]
            if bad_value == "position_nan":
                actual[0] = math.nan
            elif bad_value == "quaternion_zero":
                actual[3:7] = 0
            else:
                actual[7] = math.inf
            with self.subTest(bad_value=bad_value):
                # Validity must be checked from the pose, even if the caller's
                # previous control-step status still says it was valid.
                result = snapshot({0: actual}, valid=True)
                self.assertFalse(result["valid"])
                self.assertFalse(result["stable"])
                vertices, colors = viewer.scene_lines(result, 0.1)
                self.assertTrue(np.isfinite(vertices).all())
                self.assertTrue(np.isfinite(colors).all())


class SceneGeometryTests(unittest.TestCase):
    def test_scene_has_finite_lines_colors_and_both_pose_axes(self):
        half = math.sqrt(0.5)
        result = snapshot({2: np.array([0.2, 0., 0.]), 3: [0., 0., half, half]})
        vertices, colors = viewer.scene_lines(result, 0.1)
        self.assertEqual(vertices.ndim, 3)
        self.assertEqual(vertices.shape[1:], (2, 3))
        self.assertEqual(colors.shape, (len(vertices), 3))
        self.assertGreaterEqual(len(vertices), 36)
        self.assertTrue(np.isfinite(vertices).all())
        self.assertTrue(np.isfinite(colors).all())
        self.assertTrue(((colors >= 0) & (colors <= 1)).all())
        flattened = vertices.reshape(-1, 3)
        # In a top-down XY schematic, target +X must point upward (+Y),
        # while ground-truth +X points right. This catches transposed rotations.
        for expected_tip in ([0.1, 0., 0.], [0., 0.1, 0.], [0., 0., 0.1],
                             [0.2, 0.1, 0.], [0.1, 0., 0.], [0.2, 0., 0.1]):
            self.assertTrue(np.any(np.all(np.isclose(flattened, expected_tip, atol=1e-7), axis=-1)),
                            "Missing axis tip {}".format(expected_tip))
        yellow = (colors[:, 0] > .5) & (colors[:, 1] > .5) & (colors[:, 2] < .4)
        cyan = (colors[:, 0] < .4) & (colors[:, 1] > .5) & (colors[:, 2] > .5)
        self.assertEqual(int(yellow.sum()), 12, "The actual bounding box has twelve solid edges")
        self.assertGreater(int(cyan.sum()), 12, "The target bounding box uses dashed edges")
        actual_box = vertices[yellow].reshape(-1, 3)
        np.testing.assert_allclose(actual_box.min(axis=0), [-0.0375] * 3, atol=1e-7)
        np.testing.assert_allclose(actual_box.max(axis=0), [0.0375] * 3, atol=1e-7)


def extract_environment(methods, parent=object):
    """Compile actual method ASTs without importing Isaac Gym or its package."""
    path = ROOT / "isaacgymenvs/tasks/rapid_hand_rotation.py"
    return extract_class(path, "RapidHandRotation", "ExtractedEnv", methods, base=parent,
                         namespace={"torch": torch, "np": np, "math": math})


class GoalPoseEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Environment = extract_environment([
            "_goal_pose_env_id", "_goal_pose_snapshot", "_draw_goal_pose",
            "_record_goal_pose_terminal", "update_controller", "before_viewer_draw"])

    def setUp(self):
        self.module_patch = patch.dict(sys.modules,
                                      {"isaacgymenvs.utils.goal_pose_viewer": viewer})
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        env = self.env = self.Environment()
        env.goal_pose_enabled = True
        env.goal_pose_config = dict(env_id=-1, panel=False, axis_length=.1)
        env.cfg = {"env": {"handPosition": [0., 0., .3], "objectScale": 1.25}}
        env.hand_camera = SimpleNamespace(selected_id=1)
        env.hand_base_position = torch.tensor([[1., 2., .3], [4., 5., .3]], dtype=torch.float64)
        env.hand_base_quat = torch.tensor([[0., 0., 0., 1.]] * 2, dtype=torch.float64)
        env.object_reference_local = torch.tensor([[.02, .03, .04]] * 2, dtype=torch.float64)
        env.object_indices = torch.tensor([1, 3])
        env.root_state_tensor = torch.zeros(4, 13, dtype=torch.float64)
        env.root_state_tensor[:, 6] = 1
        env.root_state_tensor[env.object_indices, :3] = env.hand_base_position + env.object_reference_local
        env.rotation_control_dt = .1
        half = math.sqrt(.5)
        env.goal_orientation_task = SimpleNamespace(
            target_quaternion=torch.tensor([[0., 0., 0., 1.], [0., 0., half, half]], dtype=torch.float64),
            rotation_tolerance=math.radians(10), position_tolerance=.015,
            max_linear_speed=.03, max_angular_speed=.4, hold_required=5,
            hold_steps=torch.tensor([0, 2]), goal_age=torch.tensor([1, 7]),
            success=torch.tensor([False, False]), timed_out=torch.tensor([False, False]))
        # Deliberately inconsistent terminal data from the previous episode.
        env.goal_orientation_result = dict(
            target_quaternion=torch.tensor([[1., 0., 0., 0.]] * 2),
            target_error=torch.zeros(2), stable=torch.ones(2, dtype=torch.bool))
        env._goal_pose_previous = None
        env._goal_pose_roots_pending_reset = False
        env.goal_pose_panel = None
        env.sim, env.viewer, env.envs = "sim", "viewer", ["env0", "env1"]
        env.events = []
        env.gym = SimpleNamespace(
            refresh_actor_root_state_tensor=lambda sim: env.events.append(("refresh", sim)),
            add_lines=lambda *args: env.events.append(("lines", args)))
        env.reset_buf = torch.zeros(2, dtype=torch.long)
        env.obs_buf = torch.arange(12.).reshape(2, 6)
        env.states_buf = torch.arange(8.).reshape(2, 4)
        env.actions = torch.zeros(2, 20)
        env.rew_buf = torch.tensor([1., 2.])

    def test_snapshot_uses_current_target_and_current_root_not_stale_result(self):
        result = self.env._goal_pose_snapshot()
        self.assertEqual(result["env_id"], 1)
        self.assertAlmostEqual(result["rotation_error_deg"], 90.)
        np.testing.assert_allclose(result["target_quaternion"],
                                   self.env.goal_orientation_task.target_quaternion[1].numpy())
        np.testing.assert_allclose(result["actual_position"], [.02, .03, .04])
        self.assertAlmostEqual(result["hold_seconds"], .2)
        self.assertAlmostEqual(result["age_seconds"], .7)
        self.assertEqual(self.env.events, [("refresh", "sim")])

    def test_pending_reset_prevents_refresh_until_next_simulation(self):
        env = self.env
        env._goal_pose_roots_pending_reset = True
        env.goal_orientation_task.target_quaternion[1] = torch.tensor([1., 0., 0., 0.])
        env.goal_orientation_task.hold_steps[1] = 0
        env.goal_orientation_task.goal_age[1] = 0
        env._physics_substep = 0
        before = env.root_state_tensor.clone()
        result = env._goal_pose_snapshot()
        self.assertEqual(env.events, [])
        torch.testing.assert_close(env.root_state_tensor, before)
        self.assertAlmostEqual(result["rotation_error_deg"], 180.)
        self.assertEqual(result["hold_seconds"], 0.)
        self.assertEqual(result["age_seconds"], 0.)
        env.update_controller()  # In VecTask the next operation is simulate().
        self.assertFalse(env._goal_pose_roots_pending_reset)
        self.assertEqual(env._physics_substep, 1)
        env._goal_pose_snapshot()
        self.assertEqual(env.events, [("refresh", "sim")])

    def test_terminal_record_is_separate_and_does_not_mutate_policy_or_task_state(self):
        env = self.env
        env.reset_buf[1] = 1
        env.goal_orientation_task.success[1] = True
        names = ("root_state_tensor", "obs_buf", "states_buf", "actions", "rew_buf", "reset_buf")
        before = {name: getattr(env, name).clone() for name in names}
        task_before = {name: value.clone() for name, value in vars(env.goal_orientation_task).items()
                       if isinstance(value, torch.Tensor)}
        env._record_goal_pose_terminal()
        self.assertEqual(env.events, [], "Terminal recording uses the completed control-step cache")
        self.assertEqual(env._goal_pose_previous[0], 1)
        self.assertEqual(env._goal_pose_previous[1]["status"], "SUCCESS")
        self.assertAlmostEqual(env._goal_pose_previous[1]["rotation_error_deg"], 90.)
        for name, original in before.items():
            torch.testing.assert_close(getattr(env, name), original)
        for name, original in task_before.items():
            torch.testing.assert_close(getattr(env.goal_orientation_task, name), original)
        # Simulate a new episode; its status must not inherit terminal success.
        env.goal_orientation_task.success[1] = False
        env.goal_orientation_task.target_quaternion[1] = torch.tensor([1., 0., 0., 0.])
        live = env._goal_pose_snapshot(refresh=False)
        self.assertFalse(live["success"])
        self.assertAlmostEqual(live["rotation_error_deg"], 180.)
        self.assertEqual(live["previous_episode"]["status"], "SUCCESS")
        live["previous_episode"]["status"] = "edited copy"
        self.assertEqual(env._goal_pose_previous[1]["status"], "SUCCESS")

    def test_terminal_is_only_recorded_for_selected_environment(self):
        self.env.reset_buf[0] = 1
        self.env._record_goal_pose_terminal()
        self.assertIsNone(self.env._goal_pose_previous)
        self.env.reset_buf[1] = 1
        self.env.goal_orientation_task.timed_out[1] = True
        self.env._record_goal_pose_terminal()
        self.assertEqual(self.env._goal_pose_previous[1]["status"], "TIMEOUT")
        self.env.goal_pose_config["env_id"] = 0
        self.assertNotIn("previous_episode", self.env._goal_pose_snapshot(refresh=False))

    def test_draw_only_reads_state_and_adds_lines_to_selected_environment(self):
        env = self.env
        before_root, before_obs = env.root_state_tensor.clone(), env.obs_buf.clone()
        env._draw_goal_pose()
        self.assertEqual([event[0] for event in env.events], ["refresh", "lines"])
        viewer_handle, environment, count, vertices, colors = env.events[1][1]
        self.assertEqual((viewer_handle, environment), ("viewer", "env1"))
        self.assertEqual(vertices.shape, (count, 2, 3))
        self.assertEqual(colors.shape, (count, 3))
        torch.testing.assert_close(env.root_state_tensor, before_root)
        torch.testing.assert_close(env.obs_buf, before_obs)
        self.assertIsNone(env.goal_pose_panel)
        env.events.clear()
        env.viewer = None
        env._draw_goal_pose()
        self.assertEqual(env.events, [])

    def test_before_draw_clears_once_and_does_not_call_old_axis_refresh(self):
        env = self.env
        env._goal_pose_roots_pending_reset = True
        env.clear_viewer_overlays = lambda: env.events.append(("clear",))
        env.hand_camera.poll = lambda: env.events.append(("poll",))
        env.hand_camera.draw_selection = lambda: env.events.append(("selection",))
        env._draw_coordinate_axes = lambda: self.fail("Old axes must not refresh pending reset roots")
        env.before_viewer_draw()
        self.assertEqual([event[0] for event in env.events], ["clear", "poll", "selection", "lines"])

    def test_step_records_terminal_before_automatic_reset_replaces_target(self):
        class FakeBase:
            def step(base_env, actions):
                base_env.events.append(("physics",))
                return {"obs": base_env.obs_buf}, base_env.rew_buf, base_env.reset_buf, base_env.extras

        StepEnvironment = extract_environment([
            "step", "_goal_pose_env_id", "_goal_pose_snapshot", "_record_goal_pose_terminal"], FakeBase)
        env = StepEnvironment()
        env.__dict__.update(self.env.__dict__)
        env.dataset_collector = env.hand_camera = None
        env.goal_pose_config["env_id"] = 1
        env.six_face_enabled = env.rotation_stall_enabled = False
        env.goal_orientation_enabled = True
        env.goal_orientation_terminal = torch.tensor([False, True])
        env.timeout_buf = torch.tensor([False, False])
        env.rl_device = "cpu"
        env.reset_buf[1] = 1
        env.goal_orientation_task.success[1] = True
        env.extras = {"time_outs": env.timeout_buf}

        def reset(ids):
            self.assertEqual(ids.tolist(), [1])
            # The method must have already saved the old episode's result.
            self.assertEqual(env._goal_pose_previous[1]["status"], "SUCCESS")
            self.assertAlmostEqual(env._goal_pose_previous[1]["rotation_error_deg"], 90.)
            env.events.append(("reset",))
            env.goal_orientation_task.target_quaternion[1] = torch.tensor([1., 0., 0., 0.])
            env.goal_orientation_task.success[1] = False
            env.reset_buf[1] = 0
            env._goal_pose_roots_pending_reset = True

        env.reset_idx = reset
        env.compute_observations = lambda **kwargs: env.events.append(("observe", kwargs))
        env._pack_observations = lambda: {"obs": env.obs_buf.clone()}
        obs, rewards, dones, info = env.step(torch.zeros(2, 20))
        self.assertEqual([event[0] for event in env.events], ["physics", "reset", "observe"])
        self.assertEqual(dones.tolist(), [0, 1])
        self.assertEqual(rewards.tolist(), [1., 2.])
        current = env._goal_pose_snapshot()
        self.assertAlmostEqual(current["rotation_error_deg"], 180.)
        self.assertFalse(current["success"])
        self.assertEqual(current["previous_episode"]["status"], "SUCCESS")
        self.assertNotIn("refresh", [event[0] for event in env.events])


if __name__ == "__main__":
    unittest.main()
