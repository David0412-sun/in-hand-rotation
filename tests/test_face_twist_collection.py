"""Record controlled goal transitions on CPU and check the labels actually written to HDF5."""
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import isaacgym  # Gym must be imported before torch in the robosyn environment.
import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaacgymenvs.utils.dataset_collector import SensorDatasetCollector
from isaacgymenvs.utils import six_face_task


def record(directory, twist):
    # Supply stationary, identity sensor frames; keep the real reward, collector and writer.
    mode = 'face_twist' if twist else 'six_faces'
    config = dict(target_selection='random_unvisited', target_seed=7, repeat_cycles=True,
                  hold_seconds=0.2 if twist else 0., twist_offsets_deg=[-30, 30])
    goal = (six_face_task.FaceTwistTask if twist else six_face_task.SixFaceTask)(config, 1, 'cpu', 0.1)
    pose = torch.tensor([[0., 0., 0.5, 0., 0., 0., 1.]])
    camera = pose.clone(); camera[:, 2] = 0.
    goal.reset(torch.tensor([0]), pose, camera)
    t = SimpleNamespace(cfg={'env': {'rotationRewardMode': mode, 'handPosition': [0, 0, 0]}},
                        six_face_task=goal, six_face_config=config, six_face_camera_pose=camera,
                        dt=0.1, control_freq_inv=1, dataset_env_ids=[0], envs=[0], num_envs=1,
                        num_objects=1, object_class_indices=torch.tensor([[0]]),
                        used_training_objects=['set_obj6_block_corner'], object_texture_metadata={},
                        dof_names=['joint'], tactile_link_names=['pad'], contact_threshold=.1,
                        hand_asset_root=Path(__file__).parent, hand_asset_file=Path(__file__).name,
                        gym=SimpleNamespace(get_env_origin=lambda i: SimpleNamespace(x=0, y=0, z=0)),
                        hand_camera=SimpleNamespace(dataset_camera_metadata=lambda: {},
                            get_dataset_camera_poses=lambda i: camera.numpy().repeat(6, axis=0),
                            get_dataset_camera_views=lambda i: np.tile(np.eye(4), (6, 1, 1))),
                        num_tactile_sensors=1, object_indices=torch.tensor([[0]]),
                        tactile_body_indices=torch.tensor([[0]]), clip_obs=10., rotation_stall_enabled=False,
                        hand_base_position=camera[:, :3], hand_base_quat=camera[:, 3:],
                        hand_base_inverse_quat=camera[:, 3:], tactile_forces=torch.zeros(1, 1, 3),
                        root_state_tensor=torch.cat((pose, torch.zeros(1, 6)), dim=-1),
                        rigid_body_state_tensor=camera, obs_buf=goal.observation())
    for name in ('dof_pos', 'dof_vel', 'cur_targets', 'tactile_contacts', 'tactile_force_norm', 'actions'):
        setattr(t, name, torch.zeros(1, 1))
    for name in ('progress_buf', 'reset_buf', 'rew_buf', 'timeout_buf', 'six_face_terminal'):
        setattr(t, name, torch.zeros(1))
    frames = {0: dict(finger_rgb=np.zeros((5, 2, 2, 3), np.uint8), top_rgb=np.zeros((2, 2, 3), np.uint8))}
    steps = 3 if twist else 1
    collector = SensorDatasetCollector(t, dict(output_dir=directory, max_samples=steps))
    try:
        for step in range(steps):
            collector.before_step()
            if twist and step == 1:
                angle = -math.radians(float(goal.twist_state()['twist_offset_deg'][0]))
                pose[:, 5:] = torch.tensor([math.sin(angle / 2), math.cos(angle / 2)])
                t.root_state_tensor[:, :7] = pose
            zeros = torch.zeros(1, 3)
            t.six_face_result = goal.update(pose, zeros, zeros, camera, torch.zeros(1), torch.ones(1, dtype=torch.bool))
            t.rew_buf = t.six_face_result['reward']; t.progress_buf += 1
            t.obs_buf = goal.observation()
            collector.record(frames)
    finally:
        collector.close()
    return collector.writer.directory / 'shard_00000.h5'


class CollectionTest(unittest.TestCase):
    def test_goal_assignment_and_face_switch(self):
        with TemporaryDirectory() as directory, h5py.File(record(directory, True)) as h:
            twist = h['face_twist']
            np.testing.assert_equal(twist['phase_before'][:], [0, 1, 1])
            np.testing.assert_equal(twist['phase_evaluated'][:], [0, 1, 1])
            np.testing.assert_equal(twist['phase_after'][:], [1, 1, 0])
            offset = twist['offset_deg_after'][0]
            self.assertAlmostEqual(abs(offset), 30, places=4)
            np.testing.assert_equal(twist['direction_evaluated'][:], [0, np.sign(offset), np.sign(offset)])
            np.testing.assert_allclose(twist['error_deg_evaluated'][:], [0, 0, 0], atol=1e-3)
            np.testing.assert_allclose(twist['error_deg_before'][:], [0, offset, 0], atol=1e-3)
            np.testing.assert_allclose(twist['error_deg_after'][:], [offset, 0, 0], atol=1e-3)
            np.testing.assert_allclose(twist['target_angle_deg_after'][:2], twist['target_angle_deg_evaluated'][1:])
            self.assertEqual(twist['offset_deg_after'][-1], 0)
            face = h['six_face']
            np.testing.assert_equal(face['goal_face_before'][:], face['target_face_evaluated'][:])
            self.assertNotEqual(face['target_face_evaluated'][-1], face['goal_face_after'][-1])
            np.testing.assert_equal(face['goal_changed'][:], [0, 0, 1])

    def test_legacy_six_face_schema(self):
        with TemporaryDirectory() as directory, h5py.File(record(directory, False)) as h:
            self.assertNotIn('face_twist', h)
            self.assertEqual(h['six_face/goal_changed'][0], 1)
            self.assertNotEqual(h['six_face/target_face_evaluated'][0], h['six_face/goal_face_after'][0])


if __name__ == '__main__':
    unittest.main()
