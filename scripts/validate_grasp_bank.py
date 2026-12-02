#!/usr/bin/env python
"""Validate candidate hand/object pairs under frozen joint targets, then re-test zero-velocity resets."""
import argparse
import json
import sys
from pathlib import Path
import isaacgym  # Must precede torch.
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import isaacgymenvs
from isaacgymenvs.tasks.rapid_hand_rotation import RapidHandRotation
from isaacgymenvs.utils.grasp_state_bank import load_grasp_bank, write_validated_grasp_bank


def angle(a, b):
    a = a / torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    b = b / torch.linalg.vector_norm(b, dim=-1, keepdim=True)
    return torch.rad2deg(2 * torch.acos((a * b).sum(-1).abs().clamp(0, 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num-envs', type=int, default=64)
    parser.add_argument('--hold-steps', type=int, default=30)
    parser.add_argument('--retest-steps', type=int, default=30)
    parser.add_argument('--max-center-mm', type=float, default=20.)
    parser.add_argument('--max-drift-mm', type=float, default=5.)
    parser.add_argument('--max-angle-deg', type=float, default=10.)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if min(args.num_envs, args.hold_steps, args.retest_steps) < 1:
        parser.error('Environment count and step counts must be positive')
    if not all(np.isfinite(v) and v > 0 for v in (args.max_center_mm, args.max_drift_mm, args.max_angle_deg)):
        parser.error('Validation thresholds must be finite and positive')
    if Path(args.output).exists():
        parser.error('Output exists; choose a new file to preserve the previous bank')
    bank, meta = load_grasp_bank(args.candidates, require_validated=False)
    root = Path(__file__).resolve().parents[1]
    count = len(bank['q']); nenv = min(count, args.num_envs)
    with initialize_config_dir(config_dir=str(root/'isaacgymenvs/cfg'), version_base='1.1'):
        cfg = compose(config_name='config', overrides=[
            'task=RapidHandRotation', '+object=block_corner_75mm_six_faces_random_reward',
            'test=True', 'headless=True', 'force_render=False', 'task.camera.enabled=False',
            'task.dataset.enabled=False', 'task.env.graspReset.mode=original',
            'task.env.numEnvs='+str(nenv), 'sim_device='+args.device, 'rl_device='+args.device])
    env = RapidHandRotation(OmegaConf.to_container(cfg.task, resolve=True), args.device,
                            args.device, -1, True, force_render=False)
    accepted = []; saved = {k: [] for k in ('q', 'targets', 'pose_hand')}; reports = []
    try:
        # Verify source compatibility before using any candidate in this simulator.
        import hashlib
        import xml.etree.ElementTree as ET
        object_urdf = env.object_asset_root / ('urdf/objects/'+env.used_training_objects[0]+'.urdf')
        mesh_name = ET.parse(str(object_urdf)).find('.//visual/geometry/mesh').get('filename')
        if not np.allclose(meta['reference_center_hand'], env.cfg['env']['objectPositionLocal'], atol=1e-6, rtol=0):
            raise ValueError('Candidate bank centre {} differs from task {}'.format(meta['reference_center_hand'], env.object_reference_local[0].cpu().tolist()))
        load_grasp_bank(args.candidates, require_validated=False,
            expected_joint_names=env.dof_names, expected_object_name=env.used_training_objects[0],
            expected_object_scale=float(env.cfg['env']['objectScale']),
            expected_mesh_sha256=hashlib.sha256((object_urdf.parent/mesh_name).read_bytes()).hexdigest(),
            expected_physics={key: env.cfg['env'][key] for key in
                ('objectMass', 'friction', 'stiffness', 'damping', 'objectAngularDamping')},
            expected_hand_urdf_sha256=hashlib.sha256((env.hand_asset_root/env.hand_asset_file).read_bytes()).hexdigest())
        tensors = {k: torch.as_tensor(bank[k], dtype=torch.float32, device=env.device)
                   for k in ('q', 'targets', 'pose_hand')}
        for key in ('q', 'targets'):
            if ((tensors[key] < env.dof_lower_limits - .001) | (tensors[key] > env.dof_upper_limits + .001)).any():
                raise ValueError('Candidate joint values exceed limits by more than 0.001 rad')
            # PhysX soft joint limits permit tiny recorded overshoot. Validate
            # the legal clamped configuration itself, never certify the overshoot.
            tensors[key] = torch.maximum(torch.minimum(tensors[key], env.dof_upper_limits), env.dof_lower_limits)
        ids = torch.arange(nenv, device=env.device)
        def snapshot():
            env._refresh_state()
            state = env._object_states_in_hand_frame(env.root_state_tensor[env.object_indices])
            return {'q': env.dof_pos.clone(), 'targets': env.cur_targets.clone(),
                    'pose_hand': state[:, :7].clone()}, state
        def hold(steps, baseline, drift_m, angle_deg):
            good = torch.ones(nenv, dtype=torch.bool, device=env.device)
            max_drift = torch.zeros(nenv, device=env.device)
            max_angle = torch.zeros(nenv, device=env.device)
            for _ in range(steps):
                for _ in range(env.control_freq_inv):
                    env.gym.simulate(env.sim)
                env.gym.fetch_results(env.sim, True)
                current, state = snapshot()
                drift = torch.linalg.vector_norm(state[:, :3]-baseline[:, :3], dim=-1)
                rotation = angle(state[:, 3:7], baseline[:, 3:7])
                centre = torch.linalg.vector_norm(state[:, :3]-env.object_reference_local, dim=-1)
                height = (state[:, :3]*env.palm_normal_local).sum(-1)
                good &= (torch.isfinite(state).all(-1) & torch.isfinite(env.dof_state).all(-1).all(-1)
                         & (centre <= args.max_center_mm/1000)
                         & (height >= env.cfg['env']['dropHeightLocal'])
                         & (drift <= drift_m) & (rotation <= angle_deg))
                max_drift = torch.maximum(max_drift, drift)
                max_angle = torch.maximum(max_angle, rotation)
            good &= (torch.linalg.vector_norm(state[:, 7:10], dim=-1) <= .02)
            good &= (torch.linalg.vector_norm(state[:, 10:13], dim=-1) <= .3)
            return good, current, max_drift, max_angle
        for start in range(0, count, nenv):
            actual = min(nenv, count-start)
            pick = torch.arange(start, start+nenv, device=env.device).clamp_max(count-1)
            env.grasp_reset_bank = tensors
            env.reset_idx(ids, grasp_indices=pick)
            first = tensors['pose_hand'][pick].clone()
            ok1, settled, _, _ = hold(args.hold_steps, first, .015, 30.)
            for key in ('q', 'targets'):
                ok1 &= ((settled[key] >= env.dof_lower_limits - .001) &
                        (settled[key] <= env.dof_upper_limits + .001)).all(-1)
                settled[key] = torch.maximum(torch.minimum(settled[key], env.dof_upper_limits), env.dof_lower_limits)
            # Save this exact legal state only if resetting it at rest also holds.
            env.grasp_reset_bank = settled
            env.reset_idx(ids, grasp_indices=ids)
            ok2, _, drift, rotation = hold(args.retest_steps, settled['pose_hand'],
                                          args.max_drift_mm/1000, args.max_angle_deg)
            good = (ok1 & ok2)[:actual].cpu().numpy()
            selected = np.flatnonzero(good)
            accepted.extend((selected+start).tolist())
            for key in saved:
                saved[key].append(settled[key][:actual].cpu().numpy()[good])
            reports.append({'start': start, 'tested': actual, 'accepted': int(good.sum()),
                'accepted_max_translation_drift_m': float(drift[:actual].cpu().numpy()[good].max()) if good.any() else None,
                'accepted_max_rotation_drift_deg': float(rotation[:actual].cpu().numpy()[good].max()) if good.any() else None})
            print('Validated {}/{} candidates; accepted {}'.format(start+actual, count, len(accepted)), flush=True)
        if not accepted:
            raise RuntimeError('No candidate passed static validation; no training bank written')
        arrays = {k: np.concatenate(v, axis=0) for k,v in saved.items()}
        report = dict(method='static_hold_zero_velocity_retest', hold_steps=args.hold_steps,
            retest_steps=args.retest_steps, control_dt=env.rotation_control_dt,
            candidate_count=count, accepted_count=len(accepted), joint_limit_roundoff_tolerance_rad=.001,
            clamp_joint_positions_before_both_hold_tests=True, max_center_distance_m=args.max_center_mm/1000,
            zero_velocities_before_retest=True,
            max_translation_drift_m=args.max_drift_mm/1000, max_rotation_drift_deg=args.max_angle_deg,
            initial_settle_max_drift_m=.015, initial_settle_max_rotation_deg=30.,
            final_max_linear_speed_m_s=.02, final_max_angular_speed_rad_s=.3, batches=reports,
            nominal_center_base=env.object_reference_local[0].cpu().tolist(),
            task_config=OmegaConf.to_container(cfg.task, resolve=True))
        write_validated_grasp_bank(args.output, args.candidates, arrays, np.asarray(accepted), report)
        print('Verified training bank: '+str(Path(args.output).resolve()), flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
