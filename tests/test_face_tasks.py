"""CPU regression tests for six-face scheduling and face-twist rotation.

Run with ``python tests/test_face_tasks.py``. The geometry fixtures use a
camera at the origin looking along +Z and rotate each requested face toward it.
"""

import math
from pathlib import Path
import unittest

import torch

from _support import load_file


MODULE_PATH = Path(__file__).resolve().parents[1] / "isaacgymenvs/utils/six_face_task.py"
MODULE = load_file("six_face_task_under_test", MODULE_PATH)
SixFaceTask = MODULE.SixFaceTask


class FaceGeometryMixin:
    """Camera alignment and zero-velocity steps shared by both face tasks."""

    def face_camera(self, object_pose, face_ids):
        sine = math.sqrt(0.5)
        rotations = torch.tensor(((0, sine, 0, sine), (0, -sine, 0, sine),
                                  (-sine, 0, 0, sine), (sine, 0, 0, sine),
                                  (1, 0, 0, 0), (0, 0, 0, 1)), dtype=object_pose.dtype)
        object_pose[:, 3:] = rotations[face_ids]

    def step(self, task, object_pose, camera_pose, valid=None):
        zeros = torch.zeros(task.num_envs, 3)
        if valid is None:
            valid = torch.ones(task.num_envs, dtype=torch.bool)
        return task.update(object_pose, zeros, zeros, camera_pose,
                           torch.zeros(task.num_envs), valid)


class SixFaceTaskTests(FaceGeometryMixin, unittest.TestCase):
    def make_task(self, num_envs=32, **config):
        options = {"hold_seconds": 0.0, "repeat_cycles": True,
                   "target_selection": "random_unvisited", "target_seed": 1234}
        options.update(config)
        task = SixFaceTask(options, num_envs, "cpu", 0.1)
        object_pose = torch.zeros(num_envs, 7)
        object_pose[:, 2] = 0.5
        object_pose[:, 6] = 1.0
        camera_pose = torch.zeros_like(object_pose)
        camera_pose[:, 6] = 1.0
        task.reset(torch.arange(num_envs), object_pose, camera_pose)
        return task, object_pose, camera_pose

    def present_target(self, task, object_pose, camera_pose):
        self.face_camera(object_pose, task.goal_face)
        return self.step(task, object_pose, camera_pose)

    def test_random_selection_diversity_and_available_face_balance(self):
        task, object_pose, camera_pose = self.make_task(num_envs=2048)
        self.assertTrue(torch.all(task.goal_face == 5))
        result = self.step(task, object_pose, camera_pose)
        self.assertTrue(result["goal_changed"].all())
        counts = torch.bincount(task.goal_face, minlength=6)
        self.assertEqual(counts[5].item(), 0)
        # Every one of the five available faces, including the farthest face,
        # receives a similar share of this deterministic sample.
        self.assertTrue(torch.all(counts[:5] > 0.15 * task.num_envs))
        self.assertTrue(torch.all(counts[:5] < 0.25 * task.num_envs))

    def test_six_unique_faces_across_repeated_cycles(self):
        task, object_pose, camera_pose = self.make_task(num_envs=128)
        presented = []
        for step in range(24):
            result = self.present_target(task, object_pose, camera_pose)
            presented.append(result["target_face_before"])
            self.assertTrue(result["presented"].all())
            self.assertTrue(result["goal_changed"].all())
            self.assertFalse(result["terminal_success"].any())
            self.assertTrue(torch.all(result["covered_count"] == step % 6 + 1))
            self.assertTrue(torch.all(task.cycles_completed == (step + 1) // 6))
            self.assertEqual(result["completed"].all().item(), step % 6 == 5)
            if step % 6 == 5:
                self.assertFalse(task.covered.any())
                self.assertTrue(torch.all(task.goal_face != result["target_face_before"]))
        history = torch.stack(presented, dim=1)
        for cycle in range(4):
            faces = history[:, 6 * cycle:6 * (cycle + 1)]
            self.assertTrue(torch.equal(faces.sort(dim=1).values,
                                        torch.arange(6).expand(task.num_envs, -1)))
        self.assertGreater(torch.unique(history[:, :6], dim=0).shape[0], 30)

    def test_cycle_boundary_exclusion_does_not_mark_face_covered(self):
        task, object_pose, camera_pose = self.make_task()
        for _ in range(6):
            completed = self.present_target(task, object_pose, camera_pose)
        previous_last = completed["target_face_before"]
        self.assertFalse(task.covered.any())
        self.assertTrue(torch.all(task.goal_face != previous_last))
        next_cycle = []
        for _ in range(6):
            result = self.present_target(task, object_pose, camera_pose)
            next_cycle.append(result["target_face_before"])
            self.assertTrue(torch.all(result["face_bonus"] == task.face_scale))
        self.assertTrue(torch.all((torch.stack(next_cycle, dim=1)
                                  == previous_last[:, None]).sum(dim=1) == 1))
        self.assertTrue(result["completed"].all())

    def test_target_changes_only_after_success(self):
        task, object_pose, camera_pose = self.make_task(hold_seconds=0.3)
        initial_goal = task.goal_face.clone()
        for _ in range(task.hold_required - 1):
            result = self.step(task, object_pose, camera_pose)
            self.assertFalse(result["goal_changed"].any())
            self.assertTrue(torch.equal(task.goal_face, initial_goal))
        result = self.step(task, object_pose, camera_pose)
        self.assertTrue(result["goal_changed"].all())
        current_goal, covered = task.goal_face.clone(), task.covered.clone()
        # Keeping the old successful orientation cannot present the new face.
        for _ in range(8):
            result = self.step(task, object_pose, camera_pose)
            self.assertFalse(result["presented"].any())
            self.assertFalse(result["goal_changed"].any())
            self.assertTrue(torch.equal(task.goal_face, current_goal))
            self.assertTrue(torch.equal(task.covered, covered))
        self.face_camera(object_pose, task.goal_face)
        result = self.step(task, object_pose, camera_pose,
                           valid=torch.zeros(task.num_envs, dtype=torch.bool))
        self.assertFalse(result["goal_changed"].any())
        self.assertTrue(torch.equal(task.goal_face, current_goal))

    def test_mixed_success_batch_only_switches_successful_environments(self):
        task, object_pose, camera_pose = self.make_task()
        valid = torch.arange(task.num_envs) % 2 == 0
        old_goal = task.goal_face.clone()
        result = self.step(task, object_pose, camera_pose, valid)
        self.assertTrue(torch.equal(result["goal_changed"], valid))
        self.assertTrue(torch.all(task.goal_face[valid] != old_goal[valid]))
        self.assertTrue(torch.equal(task.goal_face[~valid], old_goal[~valid]))
        self.assertFalse(task.covered[~valid].any())

    def test_subset_reset_preserves_other_environments_and_rng(self):
        task, object_pose, camera_pose = self.make_task(num_envs=6)
        for _ in range(8):
            self.present_target(task, object_pose, camera_pose)
        selected = torch.tensor([1, 4])
        untouched = torch.tensor([0, 2, 3, 5])
        buffers = ("goal_face", "covered", "cycles_completed", "hold_steps",
                   "max_paid_hold_steps", "goal_age", "no_progress_steps",
                   "previous_error", "best_error", "stall_reference_error")
        before = {name: getattr(task, name).clone() for name in buffers}
        rng_before = task._target_generator.get_state().clone()
        orientations = task.goal_face.clone()
        orientations[selected] = torch.tensor([0, 2])
        self.face_camera(object_pose, orientations)
        task.reset(selected, object_pose, camera_pose)
        self.assertTrue(torch.equal(task.goal_face[selected], orientations[selected]))
        self.assertFalse(task.covered[selected].any())
        self.assertTrue(torch.all(task.cycles_completed[selected] == 0))
        self.assertTrue(torch.all(task.goal_age[selected] == 0))
        for name in buffers:
            self.assertTrue(torch.equal(getattr(task, name)[untouched], before[name][untouched]), name)
        self.assertTrue(torch.equal(task._target_generator.get_state(), rng_before))
        self.assertEqual(task.observation().shape, (6, 16))
        # A reset re-enables only the selected environments' unbonused face.
        result = self.step(task, object_pose, camera_pose)
        self.assertTrue(torch.all(result["face_bonus"][selected] == 0))
        self.assertTrue(torch.all(result["face_bonus"][untouched] == task.face_scale))

    def test_default_and_explicit_nearest_preserve_geometry_selection(self):
        default = SixFaceTask({"hold_seconds": 0, "repeat_cycles": True}, 8, "cpu", 0.1)
        explicit, object_pose, camera_pose = self.make_task(num_envs=8, target_selection="nearest")
        default.reset(torch.arange(8), object_pose, camera_pose)
        self.assertEqual(default.target_selection, "nearest")
        self.assertIsNone(default._target_generator)
        for _ in range(14):
            self.face_camera(object_pose, default.goal_face)
            errors, _ = default._geometry(object_pose, camera_pose)
            old_goal = default.goal_face.clone()
            default_result = self.step(default, object_pose, camera_pose)
            explicit_result = self.step(explicit, object_pose, camera_pose)
            unavailable = default.covered.clone()
            unavailable.scatter_(1, old_goal[:, None], True)
            expected = errors.masked_fill(unavailable, float("inf")).argmin(dim=1)
            self.assertTrue(torch.equal(default.goal_face, expected))
            self.assertTrue(torch.equal(default.goal_face, explicit.goal_face))
            self.assertTrue(torch.equal(default_result["reward"], explicit_result["reward"]))

    def test_same_seed_reproduces_with_unrelated_global_random_draws(self):
        first, first_pose, camera_pose = self.make_task()
        second, second_pose, _ = self.make_task()
        global_state = torch.random.get_rng_state().clone()
        try:
            for step in range(20):
                self.present_target(first, first_pose, camera_pose)
                torch.rand(17 + step)
                self.present_target(second, second_pose, camera_pose)
                self.assertTrue(torch.equal(first.goal_face, second.goal_face))
                if step == 7:
                    selected = torch.tensor([0, 3, 7])
                    first.reset(selected, first_pose, camera_pose)
                    second.reset(selected, second_pose, camera_pose)
                if step % 3 == 0:
                    self.step(first, first_pose, camera_pose)
                    self.step(second, second_pose, camera_pose)
                    self.assertTrue(torch.equal(first.goal_face, second.goal_face))
        finally:
            torch.random.set_rng_state(global_state)

    def test_seed_changes_schedule(self):
        first, object_pose, camera_pose = self.make_task(target_seed=100)
        second, _, _ = self.make_task(target_seed=101)
        self.step(first, object_pose, camera_pose)
        self.step(second, object_pose, camera_pose)
        self.assertTrue(torch.any(first.goal_face != second.goal_face))

    def test_private_rng_defaults_to_initial_seed_and_leaves_global_rng_unchanged(self):
        state = torch.random.get_rng_state().clone()
        initial_seed = torch.initial_seed()
        task, object_pose, camera_pose = self.make_task(target_seed=None)
        self.assertEqual(task.target_seed, initial_seed)
        for _ in range(8):
            self.present_target(task, object_pose, camera_pose)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        omitted = SixFaceTask({"target_selection": "random_unvisited"}, 1, "cpu", 0.1)
        self.assertEqual(omitted.target_seed, initial_seed)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))

    def test_switch_resets_error_baseline_without_artificial_progress_reward(self):
        for selection in ("nearest", "random_unvisited"):
            with self.subTest(target_selection=selection):
                task, object_pose, camera_pose = self.make_task(target_selection=selection)
                first = self.step(task, object_pose, camera_pose)
                self.assertTrue(torch.all(first["face_bonus"] == 0))
                self.assertTrue(torch.all(first["reward"] == 0))
                errors, _ = task._geometry(object_pose, camera_pose)
                expected = errors.gather(1, task.goal_face[:, None]).squeeze(1)
                for name in ("previous_error", "best_error", "stall_reference_error"):
                    self.assertTrue(torch.equal(getattr(task, name), expected))
                unchanged = self.step(task, object_pose, camera_pose)
                self.assertTrue(torch.all(unchanged["progress_reward"] == 0))
                successful = self.present_target(task, object_pose, camera_pose)
                self.assertTrue(torch.all(successful["face_bonus"] == task.face_scale))
                self.assertTrue(torch.all(successful["progress_reward"] > 0))
                unchanged = self.step(task, object_pose, camera_pose)
                self.assertTrue(torch.all(unchanged["progress_reward"] == 0))
                observation = task.observation()
                self.assertEqual(observation.shape, (task.num_envs, 16))
                self.assertTrue(torch.equal(observation[:, :6].argmax(dim=1), task.goal_face))
                self.assertTrue(torch.equal(observation[:, 6:12], task.covered.float()))

    def test_nonrepeating_cycle_finishes_without_sampling_failure(self):
        task, object_pose, camera_pose = self.make_task(repeat_cycles=False)
        for _ in range(6):
            result = self.present_target(task, object_pose, camera_pose)
        self.assertTrue(result["terminal_success"].all())
        self.assertFalse(result["goal_changed"].any())
        self.assertTrue(task.covered.all())
        final_goal = task.goal_face.clone()
        result = self.step(task, object_pose, camera_pose)
        self.assertFalse(result["presented"].any())
        self.assertTrue(torch.equal(task.goal_face, final_goal))

    def test_configuration_validation(self):
        for selection in (None, "random", "", 0):
            with self.subTest(target_selection=selection), self.assertRaisesRegex(ValueError, "target_selection"):
                self.make_task(target_selection=selection)
        for seed in (-1, 2**64, 1.5, "123", True, float("nan")):
            with self.subTest(target_seed=seed), self.assertRaisesRegex(ValueError, "target_seed"):
                self.make_task(target_seed=seed)
        for seed in (0, 2**64 - 1):
            task, _, _ = self.make_task(target_seed=seed)
            self.assertEqual(task.target_seed, seed)


class FaceTwistTests(FaceGeometryMixin, unittest.TestCase):
    def setup_task(self, count=1, **overrides):
        cfg = dict(hold_seconds=0, twist_offsets_deg=[30], target_seed=11)
        cfg.update(overrides)
        task = MODULE.FaceTwistTask(cfg, count, 'cpu', .1)
        obj = torch.zeros(count, 7)
        obj[:, 2], obj[:, 6] = .5, 1
        cam = torch.zeros_like(obj)
        cam[:, 6] = 1
        task.reset(torch.arange(count), obj, cam)
        return task, obj, cam

    @staticmethod
    def rotate_screen(obj, degrees):
        # Left-multiply by rotation about optical -Z (up is positive in the image).
        x, y, z, w = obj[:, 3:].clone().unbind(-1)
        rad = -torch.as_tensor(degrees, dtype=obj.dtype) * math.pi / 360.
        s, c = rad.sin(), rad.cos()
        obj[:, 3:] = torch.stack((c*x-s*y, c*y+s*x, c*z+s*w, c*w-s*z), dim=-1)

    def test_enter_hold_switch_and_snapshots(self):
        t, p, cam = self.setup_task(hold_seconds=.2)
        self.assertEqual(t.observation().shape, (1,18))
        self.assertEqual(t.observation()[0,-2:].tolist(), [0,0])
        enter = self.step(t,p,cam)
        self.assertFalse(enter['twist_active'].item())
        self.assertEqual(enter['twist_offset_deg'].item(),0)
        snapshot=t.twist_state()
        self.assertTrue(snapshot['twist_active'].item())
        self.assertFalse(enter['goal_changed'].item())
        self.assertEqual(enter['progress_reward'].item(),0)
        self.assertEqual(t.goal_age.item(),0)
        torch.testing.assert_close(t.observation()[0,-2:],torch.tensor([.5,math.sqrt(.75)]))
        self.rotate_screen(p,30)
        first=self.step(t,p,cam)
        self.assertTrue(first['stable'].item()); self.assertFalse(first['goal_changed'].item())
        final=self.step(t,p,cam)
        self.assertTrue(final['goal_changed'].item()); self.assertTrue(final['twist_active'].item())
        self.assertAlmostEqual(final['twist_current_angle_deg'].item(),30,places=4)
        self.assertAlmostEqual(final['twist_error_deg'].item(),0,places=4)
        self.assertFalse(t.twist_state()['twist_active'].item())
        self.assertAlmostEqual(snapshot['twist_error_deg'].item(),30,places=4)

    def test_wrapping_speed_and_invalid_frames(self):
        t,p,cam=self.setup_task(); self.rotate_screen(p,175)
        self.step(t,p,cam,torch.tensor([False]))
        self.assertFalse(t.twist_state()['twist_active'].item())
        self.step(t,p,cam)
        self.assertAlmostEqual(t.twist_state()['twist_target_angle_deg'].item(),-155,places=3)
        self.rotate_screen(p,30)
        zero=torch.zeros(1,3)
        fast=t.update(p,zero,torch.ones_like(zero),cam,torch.zeros(1),torch.tensor([True]))
        self.assertFalse(fast['presented'].item())
        self.assertTrue(self.step(t,p,cam)['presented'].item())

    def test_partial_reset_and_stall(self):
        t,p,c=self.setup_task(2,stall_seconds=.2,stall_grace_seconds=0.)
        self.step(t,p,c); self.step(t,p,c)
        t.reset(torch.tensor([0]),p,c)
        r=self.step(t,p,c)
        self.assertEqual(r['stalled'].tolist(),[False,True]);self.assertEqual(r['twist_active'].tolist(),[False,True])

    def test_six_faces_both_directions_and_cycles(self):
        n=24
        t,p,c=self.setup_task(n, twist_offsets_deg=[-30,30],target_selection='random_unvisited',repeat_cycles=True)
        seen=[]
        for k in range(12):
            self.face_camera(p,t.goal_face)
            self.step(t,p,c)
            state=t.twist_state(); self.assertTrue(state['twist_active'].all())
            self.assertEqual(torch.sign(state['twist_offset_deg']).unique().numel(),2)
            self.rotate_screen(p,state['twist_offset_deg'])
            r=self.step(t,p,c)
            self.assertTrue(r['presented'].all());seen.append(r['target_face_before']);self.assertEqual(r['completed'].all().item(),k%6==5)
        for j in (0,6):
            self.assertTrue(torch.equal(torch.stack(seen[j:j+6],1).sort(1).values,torch.arange(6).expand(n,-1)))


if __name__ == "__main__":
    unittest.main()
