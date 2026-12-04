#!/usr/bin/env python
"""CPU checks of actual environment/adapter methods, without loading Isaac Gym."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory

import h5py
import numpy as np

import torch
from omegaconf import OmegaConf

from _support import extract_class, load_file

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / 'isaacgymenvs/tasks/rapid_hand_rotation.py'
WRAPPER_FILE = ROOT / 'isaacgymenvs/utils/rlgames_utils.py'


GoalOrientationTask = load_file('goal_orientation_for_integration',
    ROOT / 'isaacgymenvs/utils/goal_orientation_task.py').GoalOrientationTask


RewardEnv = extract_class(ENV_FILE, 'RapidHandRotation', 'RewardEnv',
    ['_compute_goal_orientation_reward', 'set_training_epoch', 'get_env_state', 'set_env_state'],
    namespace={'torch': torch})


def make_reward_env():
    env = RewardEnv()
    count = 4
    env.cfg = {'env': {'dropHeightLocal': -.02, 'maxObjectDistance': .18,
        'fingerDistancePenaltyScale': 0., 'actionPenaltyScale': 0., 'velocityPenaltyScale': 0.}}
    env.device = env.rl_device = 'cpu'
    env.num_envs = count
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
    env.goal_orientation_task = GoalOrientationTask({
        'target_mode': 'fixed', 'target_quaternion_xyzw': [0., 0., 0., 1.],
        'hold_seconds': .1, 'target_timeout_seconds': .1,
    }, count, 'cpu', .1)
    env.goal_orientation_task.reset(torch.arange(count), env.object_state[:, :7])
    env.goal_orientation_position_distance = .01
    env.goal_orientation_terminal = torch.zeros(count, dtype=torch.bool)
    env.reset_buf = torch.zeros(count, dtype=torch.long)
    env.rew_buf = torch.zeros(count)
    env.progress_buf = torch.ones(count, dtype=torch.long)
    env.max_episode_length = 250
    env.obs_buf = torch.full((count, 259), -17.)
    env.states_buf = torch.full((count, 155), -19.)
    env.obs_slices = {'orientation_goal': slice(245, 259)}
    env.state_slices = {'orientation_goal': slice(141, 155)}
    env.extras = {'episode': {'stale': 1}}
    return env


class FakeBase:
    def step(self, actions):
        self.events.append('physics')
        return self._pack_observations(), self.rew_buf, self.reset_buf, self.extras


StepEnv = extract_class(ENV_FILE, 'RapidHandRotation', 'StepEnv', ['step'], FakeBase,
    namespace={'torch': torch})


def quat_mul(a, b):
    av, bv = a[..., :3], b[..., :3]
    return torch.cat((a[..., 3:] * bv + b[..., 3:] * av + torch.cross(av, bv, dim=-1),
                      a[..., 3:] * b[..., 3:] - (av * bv).sum(-1, keepdim=True)), -1)


def quat_apply(q, v):
    c = 2 * torch.cross(q[..., :3], v, dim=-1)
    return v + q[..., 3:] * c + torch.cross(q[..., :3], c, dim=-1)


ResetEnv = extract_class(ENV_FILE, 'RapidHandRotation', 'ResetEnv', ['reset_idx', '_reset_root_actor_ids'], namespace={
    'torch': torch, 'quat_mul': quat_mul, 'quat_apply': quat_apply,
    'gymtorch': SimpleNamespace(unwrap_tensor=lambda x: x)})


class GoalIntegrationTests(unittest.TestCase):
    def test_reward_updates_goal_observations_and_gates_terminal(self):
        env = make_reward_env()
        # Aligned/stable, rotated/time limit, dropped, nonfinite state.
        env.object_state[1, 3:7] = torch.tensor([0., 0., .70710678, .70710678])
        env.object_state[2, 2] = -.1
        env.object_state[3, 7] = float('nan')
        env._compute_goal_orientation_reward()
        self.assertEqual(env.reset_buf.tolist(), [1, 1, 1, 1])
        self.assertEqual(env.goal_orientation_terminal.tolist(), [True] * 4)
        self.assertEqual(env.goal_orientation_result['terminal_success'].tolist(), [True, False, False, False])
        self.assertTrue(torch.isfinite(env.rew_buf).all())
        self.assertEqual(env.rew_buf[3].item(), 0.)
        expected = env.goal_orientation_task.observation(env.object_state[:, :7], env.object_reference_local)
        torch.testing.assert_close(env.obs_buf[:, 245:], expected)
        torch.testing.assert_close(env.states_buf[:, 141:], expected)
        self.assertTrue((env.obs_buf[:, :245] == -17).all())
        self.assertTrue((env.states_buf[:, :141] == -19).all())
        self.assertNotIn('stale', env.extras['episode'])
        self.assertEqual(env.extras['episode']['goal_orientation/success_rate'].item(), .25)

    def test_invalid_zero_quaternion_terminates_without_success(self):
        env = make_reward_env()
        env.object_state[3, 3:7] = 0
        env._compute_goal_orientation_reward()
        self.assertTrue(env.goal_orientation_terminal[3].item())
        self.assertEqual(env.reset_buf[3].item(), 1)
        self.assertFalse(env.goal_orientation_result['terminal_success'][3].item())
        self.assertEqual(env.rew_buf[3].item(), 0.)
        self.assertTrue(torch.isfinite(env.obs_buf).all())

    def test_step_masks_terminals_captures_then_resets_without_losing_results(self):
        env = StepEnv()
        env.events = []
        env.device = env.rl_device = 'cpu'
        env.six_face_enabled = False
        env.goal_orientation_enabled = True
        env.goal_orientation_terminal = torch.tensor([True, False, False])
        env.timeout_buf = torch.tensor([True, True, False])
        env.reset_buf = torch.tensor([1, 1, 0])
        env.rew_buf = torch.tensor([10., -2., .5])
        env.obs_buf = torch.tensor([[10.], [20.], [30.]])
        env.extras = {'time_outs': env.timeout_buf}
        env.rotation_stall_enabled = False
        env.camera_config = {'display': False}
        env.force_render = False
        env._pack_observations = lambda: {'obs': env.obs_buf.clone()}
        def record(frames):
            env.events.append('capture')
            self.assertEqual(env.reset_buf.tolist(), [1, 1, 0])
            self.assertEqual(env.timeout_buf.tolist(), [False, True, False])
            self.assertEqual(frames, 'frames')
        env.dataset_collector = SimpleNamespace(before_step=lambda: env.events.append('before'),
            requested_env_ids=lambda: [0, 1], record=record)
        env.hand_camera = SimpleNamespace(capture=lambda **kwargs: 'frames')
        def reset(ids):
            env.events.append('reset')
            self.assertEqual(ids.tolist(), [0, 1])
            env.reset_buf[ids] = 0
            env.timeout_buf[ids] = False
            env.goal_orientation_terminal[ids] = False
            env.rew_buf[ids] = -999
            env.obs_buf[ids] = -1
        env.reset_idx = reset
        def recompute(**kwargs):
            env.events.append('observe')
            self.assertEqual(kwargs, dict(update_history=False, capture_contacts=False, refresh_state=False))
        env.compute_observations = recompute
        obs, rewards, dones, infos = env.step(torch.zeros(3, 20))
        self.assertEqual(env.events, ['before', 'physics', 'capture', 'reset', 'observe'])
        self.assertEqual(rewards.tolist(), [10., -2., .5])
        self.assertEqual(dones.tolist(), [1, 1, 0])
        self.assertEqual(infos['time_outs'].tolist(), [False, True, False])
        self.assertEqual(obs['obs'].flatten().tolist(), [-1., -1., 30.])

    def test_reset_updates_selected_goal_after_local_pose_transform(self):
        env = ResetEnv()
        count = 3
        env.device = 'cpu'
        env.num_actions, env.num_objects = 20, 1
        env.cfg = {'env': {'resetDofPositionNoise': 0., 'objectPositionNoise': 0.}}
        env.default_dof_pos = torch.zeros(20)
        env.dof_lower_limits, env.dof_upper_limits = -torch.ones(20), torch.ones(20)
        env.dof_pos, env.dof_vel = torch.ones(count, 20), torch.ones(count, 20)
        env.prev_targets, env.cur_targets, env.actions = [torch.ones(count, 20) for _ in range(3)]
        env.object_init_state = torch.zeros(count, 13)
        env.object_init_state[:, :3] = torch.tensor([5., 2., 3.])
        env.object_init_state[:, 6] = 1
        env.object_init_state[:, 7:] = 9
        env.hand_base_position = torch.tensor([5., 2., 3.]).expand(count, -1)
        env.hand_base_quat = torch.tensor([0., 0., 0., 1.]).expand(count, -1)
        env.object_indices, env.hand_indices = torch.tensor([1, 3, 5]), torch.tensor([0, 2, 4])
        env.root_state_tensor = torch.ones(6, 13)
        env.six_face_task = None
        env.goal_orientation_task = GoalOrientationTask({'target_seed': 18}, count, 'cpu', .1)
        env.goal_orientation_task.goal_age.fill_(9)
        env.goal_orientation_task.success.fill_(True)
        env.goal_orientation_terminal = torch.ones(count, dtype=torch.bool)
        def local(states):
            out = states.clone()
            out[:, :3] -= env.hand_base_position
            return out
        env._object_states_in_hand_frame = local
        env.rotation_stall_enabled = env.pose_rotation_reward = False
        env.dof_state_tensor = torch.zeros(count * 20, 2)
        env.gym = SimpleNamespace(set_actor_root_state_tensor_indexed=lambda *a: None,
            set_dof_state_tensor_indexed=lambda *a: None,
            set_dof_position_target_tensor_indexed=lambda *a: None)
        env.sim = object()
        env.tactile_forces = torch.ones(count, 15, 3)
        env.tactile_force_norm = torch.ones(count, 15)
        env.tactile_contacts = torch.ones(count, 15)
        env.obs_history = torch.ones(count, 4, 58)
        env._history_needs_reset = torch.zeros(count, dtype=torch.bool)
        for name in ('progress_buf', 'randomize_buf', 'reset_buf'):
            setattr(env, name, torch.full((count,), 5, dtype=torch.long))
        env.timeout_buf = torch.ones(count, dtype=torch.bool)
        env.dataset_collector = None
        before_root = env.root_state_tensor.clone()
        env.reset_idx(torch.tensor([2, 0]))
        self.assertEqual(env.goal_orientation_task.goal_age.tolist(), [0, 9, 0])
        self.assertEqual(env.goal_orientation_task.success.tolist(), [False, True, False])
        self.assertEqual(env.goal_orientation_terminal.tolist(), [False, True, False])
        torch.testing.assert_close(env.root_state_tensor[3], before_root[3])
        self.assertTrue((env.root_state_tensor[[1, 5], 7:] == 0).all())
        self.assertEqual(env._history_needs_reset.tolist(), [True, False, True])
        self.assertTrue((env.dof_pos[1] == 1).all())

    def test_wrapper_epoch_and_checkpoint_stage_before_initial_reset(self):
        Wrapper = extract_class(WRAPPER_FILE, 'RLGPUEnv', 'Wrapper',
            ['set_train_info', 'get_env_state', 'set_env_state'], namespace={'torch': torch})
        original, restored = make_reward_env(), make_reward_env()
        original.goal_orientation_task = GoalOrientationTask({}, 4, 'cpu', .1)
        restored.goal_orientation_task = GoalOrientationTask({}, 4, 'cpu', .1)
        original.set_training_epoch(3500)
        wrapper, resumed = Wrapper(), Wrapper()
        wrapper.env, resumed.env = original, restored
        state = wrapper.get_env_state()
        resumed.set_env_state(state)
        self.assertEqual(restored.goal_orientation_task.current_max_angle_deg, 180.)
        self.assertEqual(restored.goal_orientation_task.training_epoch, 3500)
        seen = []
        observer = SimpleNamespace(before_epoch=lambda epoch, frames: seen.append((epoch, frames)))
        resumed.set_train_info(1234, SimpleNamespace(epoch_num=3501, algo_observer=observer))
        self.assertEqual(restored.goal_orientation_task.training_epoch, 3501)
        self.assertEqual(seen, [(3501, 1234)])
        # Unrelated tasks/wrappers without curriculum remain valid.
        resumed.env = SimpleNamespace()
        self.assertIsNone(resumed.get_env_state())
        resumed.set_env_state(None)
        resumed.set_train_info(5, SimpleNamespace(epoch_num=2, algo_observer=SimpleNamespace()))

    def test_collector_writes_fixed_target_and_terminal_hold_before_reset(self):
        # Keep actual collector/writer code; supply only quaternion primitives
        # normally imported from Isaac Gym, so this remains a CPU-only check.
        writer = load_file('goal_hdf5_writer', ROOT / 'isaacgymenvs/utils/dataset_writer.py')
        path = ROOT / 'isaacgymenvs/utils/dataset_collector.py'
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom)
            and n.module and n.module.startswith('isaacgym'))]
        namespace = {'quat_apply': quat_apply, 'quat_mul': quat_mul,
            'quat_conjugate': lambda q: torch.cat((-q[..., :3], q[..., 3:]), -1),
            'HDF5DatasetWriter': writer.HDF5DatasetWriter}
        exec(compile(tree, str(path), 'exec'), namespace)
        Collector = namespace['SensorDatasetCollector']
        config = {'target_mode': 'fixed', 'target_quaternion_xyzw': [0., 0., 0., 1.],
                  'hold_seconds': .2, 'target_timeout_seconds': 1.}
        goal = GoalOrientationTask(config, 1, 'cpu', .1)
        pose = torch.tensor([[0., 0., .5, 0., 0., 0., 1.]])
        camera = pose.clone()
        camera[:, :3] = 0
        goal.reset(torch.tensor([0]), pose)
        task = SimpleNamespace(cfg={'env': {'rotationRewardMode': 'goal_orientation', 'handPosition': [0, 0, 0]}},
            goal_orientation_task=goal, goal_orientation_config=config, object_reference_local=pose[:, :3],
            dt=.1, control_freq_inv=1, dataset_env_ids=[0], envs=[0], num_envs=1, num_objects=1,
            object_class_indices=torch.tensor([[0]]), used_training_objects=['set_obj6_block_corner'],
            object_texture_metadata={}, dof_names=['q'], tactile_link_names=['pad'], contact_threshold=.1,
            hand_asset_root=Path(__file__).parent, hand_asset_file=Path(__file__).name,
            gym=SimpleNamespace(get_env_origin=lambda i: SimpleNamespace(x=0., y=0., z=0.)),
            hand_camera=SimpleNamespace(dataset_camera_metadata=lambda: {},
                get_dataset_camera_poses=lambda i: camera.numpy().repeat(6, axis=0),
                get_dataset_camera_views=lambda i: np.tile(np.eye(4), (6, 1, 1))),
            num_tactile_sensors=1, object_indices=torch.tensor([[0]]), tactile_body_indices=torch.tensor([[0]]),
            clip_obs=10., rotation_stall_enabled=False, hand_base_position=camera[:, :3],
            hand_base_quat=camera[:, 3:], hand_base_inverse_quat=camera[:, 3:],
            tactile_forces=torch.zeros(1, 1, 3), root_state_tensor=torch.cat((pose, torch.zeros(1, 6)), -1),
            rigid_body_state_tensor=camera, obs_buf=goal.observation(pose, pose[:, :3]))
        for name in ('dof_pos', 'dof_vel', 'cur_targets', 'tactile_contacts', 'tactile_force_norm', 'actions'):
            setattr(task, name, torch.zeros(1, 1))
        for name in ('progress_buf', 'reset_buf', 'rew_buf', 'timeout_buf', 'goal_orientation_terminal'):
            setattr(task, name, torch.zeros(1))
        frames = {0: {'finger_rgb': np.zeros((5, 2, 2, 3), np.uint8), 'top_rgb': np.zeros((2, 2, 3), np.uint8)}}
        with TemporaryDirectory() as directory:
            collector = Collector(task, {'output_dir': directory, 'max_samples': 2})
            try:
                for _ in range(2):
                    collector.before_step()
                    zeros = torch.zeros(1, 3)
                    result = goal.update(pose, zeros, zeros, torch.zeros(1), torch.ones(1, dtype=torch.bool))
                    task.goal_orientation_result = result
                    task.goal_orientation_terminal = result['terminal_success']
                    task.reset_buf = result['terminal_success'].long()
                    task.rew_buf = result['reward']
                    task.progress_buf += 1
                    task.obs_buf = goal.observation(pose, pose[:, :3])
                    collector.record(frames)
                goal.reset(torch.tensor([0]), pose)
                goal.target_quaternion[:, :] = torch.tensor([1., 0., 0., 0.])
            finally:
                collector.close()
            self.assertIn('goal_orientation', collector.metadata)
            with h5py.File(collector.writer.directory / 'shard_00000.h5') as data:
                labels = data['goal_orientation']
                np.testing.assert_equal(labels['hold_steps_before'][:], [0, 1])
                np.testing.assert_equal(labels['hold_steps_after'][:], [1, 2])
                np.testing.assert_equal(labels['success_before'][:], [0, 0])
                np.testing.assert_equal(labels['success_after'][:], [0, 1])
                np.testing.assert_equal(labels['terminal_success'][:], [0, 1])
                np.testing.assert_equal(data['transition/done'][:], [0, 1])
                np.testing.assert_equal(data['transition/timeout'][:], [0, 0])
                np.testing.assert_allclose(labels['target_quaternion_xyzw_before'][:], [[0, 0, 0, 1]] * 2)
                np.testing.assert_allclose(labels['target_quaternion_xyzw_after'][:], [[0, 0, 0, 1]] * 2)
                np.testing.assert_allclose(data['transition/teacher_observation_before'][:, 11], [0., .5])

    def test_output_routing_separates_new_and_existing_tasks(self):
        module = load_file('object_tasks_for_goal_integration', ROOT / 'isaacgymenvs/utils/object_tasks.py')
        paths = []
        for mode in ['six_faces', 'face_twist', 'goal_orientation']:
            cfg = OmegaConf.create({'task': {'env': {'objSet': 'C', 'objectName': 'set_obj6_block_corner',
                'axis': 'z', 'rotationRewardMode': mode}}, 'train': {'params': {'config': {'train_dir': 'runs/isolated'}}}})
            paths.append(module.configure_output_directory(cfg))
            self.assertEqual(cfg.train.params.config.name, 'set_obj6_block_corner_' + mode)
        self.assertEqual(len(set(paths)), 3)
        self.assertTrue(paths[-1].endswith('set_obj6_block_corner/goal-orientation'))

    def test_earth_accepts_orientation_only(self):
        module = load_file('object_tasks_for_earth_integration', ROOT / 'isaacgymenvs/utils/object_tasks.py')
        cfg = OmegaConf.create({'task': {'env': {'objSet': 'earth', 'objectName': 'earth_75mm',
            'axis': 'z', 'rotationRewardMode': 'goal_orientation'}},
            'train': {'params': {'config': {'train_dir': 'runs/isolated'}}}})
        self.assertEqual(module.select_objects('custom'), ['box_50x50x50', 'sphere_75mm'])
        self.assertTrue(module.configure_output_directory(cfg).endswith('earth_75mm/goal-orientation'))
        for mode in ('six_faces', 'face_twist'):
            cfg.task.env.rotationRewardMode = mode
            with self.assertRaisesRegex(ValueError, 'set_obj6_block_corner'):
                module.configure_output_directory(cfg)


if __name__ == '__main__':
    unittest.main()
