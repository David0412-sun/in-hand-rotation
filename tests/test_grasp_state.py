#!/usr/bin/env python
"""CPU checks for grasp-bank validation, resets, and collection provenance.

Synthetic validation reports do not validate physics. Reset checks use extracted
methods and fake environments without importing Isaac Gym.
"""

import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

from _support import load_file


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "isaacgymenvs/utils/grasp_state_bank.py"
bank = load_file("grasp_state_bank", MODULE)


class GraspStateBankTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "candidates.npz"
        self.arrays = {
            "q": np.zeros((3, 20), dtype=np.float32),
            "targets": np.full((3, 20), .1, dtype=np.float32),
            "pose_hand": np.asarray([[0, -.07, .11, 0, 0, 0, 1]] * 3, dtype=np.float32),
            "source_sample_index": np.asarray([8, 15, 32]),
            "source_env_id": np.asarray([0, 1, 0]),
            "source_episode_id": np.asarray([2, 2, 3]),
            "source_episode_step": np.asarray([10, 20, 5]),
        }
        self.metadata = {
            "schema_name": bank.SCHEMA_NAME, "schema_version": 1,
            "count": 3, "pose_frame": "hand_BASE",
            "pose_layout": "position_xyz_m,quaternion_xyzw",
            "velocity_mode": "zero_on_reset", "joint_names": ["joint_" + str(i) for i in range(20)],
            "object_name": "test_block", "object_scale": 1.25,
            "mesh_sha256": "a" * 64, "hand_urdf_sha256": "b" * 64,
            "physics": {"friction": 1.0}, "validation_status": "candidate", "validation": None,
        }
        bank.write_grasp_bank(self.path, self.arrays, self.metadata)

    def report(self, n=2):
        return {"method": bank.VALIDATION_METHOD, "hold_steps": 20, "retest_steps": 20,
                "accepted_count": n, "zero_velocities_before_retest": True,
                "max_translation_drift_m": .003, "max_rotation_drift_deg": 5,
                "max_center_distance_m": .015, "note": "synthetic unit fixture only"}

    def test_candidates_are_rejected_for_reset_by_default(self):
        with self.assertRaisesRegex(ValueError, "has not passed"):
            bank.load_grasp_bank(self.path)
        arrays, metadata = bank.load_grasp_bank(self.path, require_validated=False)
        np.testing.assert_array_equal(arrays["source_sample_index"], [8, 15, 32])
        self.assertEqual(metadata["validation_status"], "candidate")

    def test_physical_identity_and_joint_order_must_match(self):
        expectations = [
            {"expected_joint_names": self.metadata["joint_names"][::-1]},
            {"expected_object_name": "other_block"}, {"expected_object_scale": 1.0},
            {"expected_mesh_sha256": "c" * 64}, {"expected_hand_urdf_sha256": "c" * 64},
            {"expected_physics": {"friction": .5}},
        ]
        for expected in expectations:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, "incompatible"):
                bank.load_grasp_bank(self.path, require_validated=False, **expected)

    def test_validator_keeps_selected_source_ids_and_settled_state(self):
        output = Path(self.directory.name) / "validated.npz"
        chosen = np.asarray([2, 0])
        states = {k: self.arrays[k][chosen].copy() for k in bank.STATE_ARRAYS}
        states["q"] += .02
        bank.write_validated_grasp_bank(output, self.path, states, chosen, self.report())
        loaded, metadata = bank.load_grasp_bank(output, expected_object_name="test_block")
        np.testing.assert_array_equal(loaded["source_sample_index"], [32, 8])
        np.testing.assert_array_equal(loaded["q"], states["q"])
        self.assertEqual(metadata["candidate_row_indices"], [2, 0])
        self.assertEqual(metadata["validation_status"], "validated")
        self.assertEqual(len(metadata["candidate_bank_sha256"]), 64)

    def test_report_cannot_skip_zero_velocity_retest(self):
        states = {k: self.arrays[k][:2] for k in bank.STATE_ARRAYS}
        for change in ({"retest_steps": 0}, {"zero_velocities_before_retest": False},
                       {"accepted_count": 99}, {"max_rotation_drift_deg": float("nan")}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bank.write_validated_grasp_bank(Path(self.directory.name) / "bad.npz", self.path,
                    states, [0, 1], dict(self.report(), **change))

    def test_nonfinite_and_nonnormalized_states_fail_before_save(self):
        for key, cell, value in (("q", (1, 3), float("nan")), ("pose_hand", (0, 6), 2.0)):
            arrays = {k: v.copy() for k, v in self.arrays.items()}
            arrays[key][cell] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                bank.write_grasp_bank(Path(self.directory.name) / "bad.npz", arrays, self.metadata)

    def test_metadata_pickle_objects_are_not_loaded(self):
        bad = Path(self.directory.name) / "object.npz"
        np.savez(bad, metadata_json=np.asarray({"unsafe": True}, dtype=object))
        with self.assertRaises(ValueError):
            bank.load_grasp_bank(bad)

    def test_sign_equivalent_rotations_do_not_consume_diversity_first(self):
        q = np.asarray([[0, 0, 0, 1], [0, 0, 0, -1], [1, 0, 0, 0]], dtype=float)
        for seed in range(4):
            selected = bank._farthest_rotation_indices(q, 2, seed)
            self.assertAlmostEqual(float(abs(np.dot(q[selected[0]], q[selected[1]]))), 0.0)

    def test_split_index_file_uses_requested_split(self):
        path = Path(self.directory.name) / "splits.json"
        path.write_text(json.dumps({"indices": {"train": [1, 5], "val": [2, 3]}}))
        np.testing.assert_array_equal(bank._selected_sample_indices(path, "train"), [1, 5])
        with self.assertRaisesRegex(ValueError, "no split"):
            bank._selected_sample_indices(path, "test")



def quat_mul(a, b):
    av, bv = a[..., :3], b[..., :3]
    return torch.cat((a[..., 3:] * bv + b[..., 3:] * av + torch.cross(av, bv, dim=-1),
                      a[..., 3:] * b[..., 3:] - (av * bv).sum(-1, keepdim=True)), -1)


def quat_apply(q, v):
    twice_cross = 2 * torch.cross(q[..., :3], v, dim=-1)
    return v + q[..., 3:] * twice_cross + torch.cross(q[..., :3], twice_cross, dim=-1)


def extracted_method(path, class_name, method_name, namespace):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    code = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = dict(namespace)
    exec(compile(code, str(path), 'exec'), namespace)
    return namespace[method_name]


class FakeGym:
    def __init__(self):
        self.calls = []

    def _record(self, kind, tensor, ids, count):
        self.calls.append((kind, tensor.clone(), ids.clone(), count))

    def set_actor_root_state_tensor_indexed(self, sim, tensor, ids, count):
        self._record('root', tensor, ids, count)

    def set_dof_state_tensor_indexed(self, sim, tensor, ids, count):
        self._record('dof', tensor, ids, count)

    def set_dof_position_target_tensor_indexed(self, sim, tensor, ids, count):
        self._record('targets', tensor, ids, count)


class FakeSixFace:
    def __init__(self, count):
        self.calls = []
        self.covered = torch.ones(count, 6, dtype=torch.bool)
        self.cycles_completed = torch.full((count,), 3)

    def reset(self, ids, poses, cameras):
        self.calls.append((ids.clone(), poses.clone()))
        self.covered[ids] = False
        self.cycles_completed[ids] = 0


class FakeEnv:
    def __init__(self, bank=True, probability=1.):
        self.device = 'cpu'
        self.num_envs, self.num_actions, self.num_objects = 4, 20, 1
        self.cfg = {'env': {'resetDofPositionNoise': .03, 'objectPositionNoise': .002}}
        self.default_dof_pos = torch.linspace(-.1, .1, 20)
        self.dof_lower_limits, self.dof_upper_limits = torch.full((20,), -2.), torch.full((20,), 2.)
        self.dof_state = torch.full((4, 20, 2), .8)
        self.dof_state_tensor = self.dof_state.reshape(-1, 2)
        self.dof_pos, self.dof_vel = self.dof_state[..., 0], self.dof_state[..., 1]
        self.prev_targets = torch.full((4, 20), .7)
        self.cur_targets = torch.full((4, 20), .6)
        self.actions = torch.full((4, 20), .5)
        self.hand_base_position = torch.tensor([[10., 20., 30.], [100., 200., 300.],
                                                [-100., 5., 7.], [1., 2., 3.]])
        z = np.sqrt(.5)
        self.hand_base_quat = torch.tensor([[0., 0., z, z]] * 4, dtype=torch.float32)
        self.hand_base_inverse_quat = self.hand_base_quat.clone()
        self.hand_base_inverse_quat[:, :3] *= -1
        self.object_init_state = torch.zeros(4, 13)
        self.object_init_state[:, :3] = self.hand_base_position + torch.tensor([-.3, .2, .4])
        self.object_init_state[:, 3:7] = self.hand_base_quat
        self.object_init_state[:, 7:13] = 7.
        self.object_indices = torch.tensor([1, 3, 5, 7])
        self.hand_indices = torch.tensor([0, 2, 4, 6])
        self.root_state_tensor = torch.full((8, 13), -9.)
        self.root_state_tensor[self.object_indices] = self.object_init_state
        self.grasp_reset_bank = None
        if bank:
            self.grasp_reset_bank = {
                'q': torch.stack((torch.full((20,), .4), torch.full((20,), -.6))),
                'targets': torch.stack((torch.full((20,), .45), torch.full((20,), -.55))),
                'pose_hand': torch.tensor([[.2, .3, .4, 0., 0., 0., 1.],
                                           [.5, -.2, .1, 1., 0., 0., 0.]]),
            }
        self.grasp_reset_probability = probability
        self.grasp_reset_ids = torch.tensor([-1, 0, 1, -1])
        self.six_face_task = FakeSixFace(4)
        self.six_face_terminal = torch.ones(4, dtype=torch.bool)
        self.six_face_camera_pose = torch.zeros(4, 7)
        self.rotation_stall_enabled = self.pose_rotation_reward = False
        self.tactile_forces = torch.ones(4, 15, 3)
        self.tactile_force_norm = torch.ones(4, 15)
        self.tactile_contacts = torch.ones(4, 15)
        self.obs_history = torch.ones(4, 4, 58)
        self._history_needs_reset = torch.zeros(4, dtype=torch.bool)
        self.progress_buf = torch.full((4,), 32)
        self.randomize_buf = torch.full((4,), 22)
        self.reset_buf = torch.ones(4, dtype=torch.long)
        self.timeout_buf = torch.ones(4, dtype=torch.bool)
        self.dataset_collector = SimpleNamespace(on_reset=lambda ids: self.collector_resets.append(ids.clone()))
        self.collector_resets = []
        self.gym, self.sim = FakeGym(), object()

    def _object_states_in_hand_frame(self, states):
        result = states.clone()
        result[:, :3] = quat_apply(self.hand_base_inverse_quat, states[:, :3] - self.hand_base_position)
        result[:, 3:7] = quat_mul(self.hand_base_inverse_quat, states[:, 3:7])
        return result


FakeEnv._reset_root_actor_ids = extracted_method(
    ROOT / 'isaacgymenvs/tasks/rapid_hand_rotation.py', 'RapidHandRotation', '_reset_root_actor_ids',
    {'torch': torch})


FakeEnv.reset_idx = extracted_method(
    ROOT / 'isaacgymenvs/tasks/rapid_hand_rotation.py', 'RapidHandRotation', 'reset_idx',
    {'torch': torch, 'quat_apply': quat_apply, 'quat_mul': quat_mul,
     'gymtorch': SimpleNamespace(unwrap_tensor=lambda t: t)})


class GraspResetTests(unittest.TestCase):
    def assertTensor(self, actual, expected, atol=1e-6):
        torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=actual.dtype), rtol=0, atol=atol)

    def test_subset_bank_geometry_and_state_reset(self):
        env = FakeEnv()
        before = copy.deepcopy(env)
        ids = torch.tensor([3, 1])
        env.reset_idx(ids, grasp_indices=torch.tensor([1, 0]))
        # Analytic Rz(90deg) results, deliberately using nonzero distinct BASE
        # translations. These fail if env origins are added or quats reversed.
        self.assertTensor(env.root_state_tensor[7, :3], [1.2, 2.5, 3.1])
        self.assertTensor(env.root_state_tensor[3, :3], [99.7, 200.2, 300.4], atol=3e-5)
        z = np.sqrt(.5)
        self.assertTensor(env.root_state_tensor[7, 3:7], [z, z, 0., 0.])
        self.assertTensor(env.root_state_tensor[3, 3:7], [0., 0., z, z])
        self.assertTensor(env.dof_pos[3], env.grasp_reset_bank['q'][1])
        self.assertTensor(env.dof_pos[1], env.grasp_reset_bank['q'][0])
        self.assertTensor(env.cur_targets[ids], env.grasp_reset_bank['targets'][[1, 0]])
        self.assertTensor(env.prev_targets[ids], env.cur_targets[ids])
        self.assertTensor(env.root_state_tensor[env.object_indices[ids], 7:13], torch.zeros(2, 6))
        for name in ('dof_vel', 'actions', 'tactile_forces', 'tactile_force_norm', 'tactile_contacts', 'obs_history',
                     'progress_buf', 'randomize_buf', 'reset_buf', 'timeout_buf'):
            value = getattr(env, name)
            self.assertTensor(value[ids], torch.zeros_like(value[ids]))
        self.assertTrue(env._history_needs_reset[ids].all())
        self.assertFalse(env.six_face_terminal[ids].any())
        self.assertFalse(env.six_face_task.covered[ids].any())
        self.assertTensor(env.six_face_task.cycles_completed[ids], [0, 0])
        self.assertTensor(env.grasp_reset_ids, [-1, 0, 1, 1])
        self.assertTensor(env.six_face_task.calls[0][0], ids)
        self.assertTensor(env.six_face_task.calls[0][1][ids], env.grasp_reset_bank['pose_hand'][[1, 0]], atol=3e-5)
        self.assertTensor(env.collector_resets[0], ids)
        for actual, expected in zip(env.gym.calls, [('root', [7, 3]), ('dof', [6, 2]), ('targets', [6, 2])]):
            self.assertEqual(actual[0], expected[0]); self.assertTensor(actual[2], expected[1]); self.assertEqual(actual[3], 2)
        # No operation may change an environment outside the requested subset.
        for name in ('dof_state', 'prev_targets', 'cur_targets', 'actions', 'tactile_forces',
                     'obs_history', 'progress_buf', 'grasp_reset_ids', 'six_face_terminal'):
            self.assertTensor(getattr(env, name)[[0, 2]], getattr(before, name)[[0, 2]])
        self.assertTensor(env.root_state_tensor[[0, 1, 2, 4, 5, 6]], before.root_state_tensor[[0, 1, 2, 4, 5, 6]])

    def test_zero_probability_preserves_original_reset_and_rng(self):
        original, bank = FakeEnv(bank=False), FakeEnv(bank=True, probability=0.)
        ids = torch.tensor([3, 1])
        torch.manual_seed(12345); original.reset_idx(ids); expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(12345); bank.reset_idx(ids); actual_rng = torch.get_rng_state()
        for name in ('dof_state', 'prev_targets', 'cur_targets', 'root_state_tensor', 'grasp_reset_ids', 'obs_history'):
            self.assertTensor(getattr(bank, name), getattr(original, name), atol=0)
        self.assertTrue(torch.equal(actual_rng, expected_rng), 'Probability zero must not consume extra bank RNG')

    def test_mixed_random_reset_preserves_joint_pose_pairing(self):
        env = FakeEnv(probability=.5)
        torch.manual_seed(123)
        ids = torch.tensor([3, 0, 2, 1])
        env.reset_idx(ids)
        selected = env.grasp_reset_ids >= 0
        self.assertTrue(selected.any() and (~selected).any(), 'Fixture must exercise both reset modes')
        local = env._object_states_in_hand_frame(env.root_state_tensor[env.object_indices])
        for i in range(4):
            bank_id = int(env.grasp_reset_ids[i])
            if bank_id >= 0:
                self.assertTensor(env.dof_pos[i], env.grasp_reset_bank['q'][bank_id])
                self.assertTensor(env.cur_targets[i], env.grasp_reset_bank['targets'][bank_id])
                self.assertTensor(local[i, :7], env.grasp_reset_bank['pose_hand'][bank_id], atol=3e-5)
            else:
                self.assertTrue((env.dof_pos[i]-env.default_dof_pos).abs().max() <= .030001)
                self.assertTensor(env.prev_targets[i], env.dof_pos[i])

    def test_explicit_bank_indices_fail_without_bank(self):
        with self.assertRaisesRegex(ValueError, 'loaded bank'):
            FakeEnv(bank=False).reset_idx(torch.tensor([1]), grasp_indices=torch.tensor([0]))


class CollectorProvenanceTests(unittest.TestCase):
    def test_optional_metadata_and_bank_source_mapping(self):
        def sha(path):
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        metadata_method = extracted_method(
            ROOT/'isaacgymenvs/utils/dataset_collector.py', 'SensorDatasetCollector', '_metadata',
            {'np': np, 'Path': Path, 'file_sha256': sha, '_plain_config': copy.deepcopy})
        with tempfile.TemporaryDirectory(prefix='grasp_collector_') as tmp:
            tmp = Path(tmp); hand = tmp/'hand.urdf'; hand.write_text('<robot/>')
            task = SimpleNamespace(hand_camera=SimpleNamespace(dataset_camera_metadata=lambda: {}),
                dof_names=['q'+str(i) for i in range(20)], tactile_link_names=['pad'], contact_threshold=.05,
                dt=.01667, control_freq_inv=6, num_envs=1, num_objects=1, cfg={'env': {'objectScale': 1.25}},
                used_training_objects=['block'], object_class_indices=torch.zeros(1, 1, dtype=torch.long),
                object_texture_metadata=None, hand_asset_root=tmp, hand_asset_file=hand.name)
            collector = SimpleNamespace(task=task, config={}, control_dt=.10002, capture_every=1,
                env_ids=(0,), six_faces=False, _origins={0: np.zeros(3)})
            baseline = metadata_method(collector)
            self.assertNotIn('grasp_reset', baseline)
            task.grasp_reset_metadata = None
            self.assertEqual(metadata_method(collector), baseline)
            bank = tmp/'bank.npz'
            np.savez(bank, source_sample_index=np.array([13, 89]), source_env_id=np.array([1, 2]),
                     source_episode_id=np.array([0, 3]), source_episode_step=np.array([20, 46]))
            task.grasp_reset_metadata = {'bank_path': str(bank), 'bank_sha256': sha(bank), 'count': 2,
                                         'source': {'dataset_root': 'saved-source'}}
            task.grasp_reset_probability = .3
            task.cfg['env']['graspReset'] = {'mode': 'bank', 'path': str(bank), 'probability': .3}
            result = metadata_method(collector)
            record = result.pop('grasp_reset')
            expected = copy.deepcopy(baseline); expected['resolved_task_config'] = copy.deepcopy(task.cfg)
            self.assertEqual(result, expected)
            self.assertEqual(record['bank_row_provenance']['source_sample_index'], [13, 89])
            self.assertEqual(record['row_field'], 'index/grasp_state_id')
            self.assertEqual(record['probability'], .3)
            self.assertNotIn('bank_row_provenance', task.grasp_reset_metadata)
            json.dumps(record, allow_nan=False)
            bank.write_bytes(bank.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError, 'changed after'):
                metadata_method(collector)



if __name__ == "__main__":
    unittest.main()
