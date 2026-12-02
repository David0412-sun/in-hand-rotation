#!/usr/bin/env python3
"""Static Isaac Gym preview, independent of teacher tasks and sensor links."""

import argparse
import math
from pathlib import Path
import time

from isaacgym import gymapi
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/rapidhand"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-file", default="urdf/vision_hand_merged_collision.urdf",
                        help="URDF relative to assets/rapidhand, or an absolute path")
    parser.add_argument("--device", type=int, default=0, help="Graphics device index")
    parser.add_argument("--frames", type=int, default=0, help="Close after N frames; 0 keeps the window open")
    parser.add_argument("--screenshot", type=Path, help="Save the final frame as PNG when --frames is set")
    args = parser.parse_args()
    if args.frames < 0 or args.device < 0:
        parser.error("--frames and --device must be nonnegative")
    if args.screenshot and not args.frames:
        parser.error("--screenshot requires --frames")
    path = Path(args.asset_file).expanduser()
    if not path.is_absolute():
        path = ASSETS / path
    path = path.resolve()
    if not path.is_file():
        parser.error("URDF not found: " + str(path))

    gym = gymapi.acquire_gym()
    sim, viewer = None, None
    try:
        params = gymapi.SimParams()
        params.up_axis = gymapi.UP_AXIS_Z
        params.gravity = gymapi.Vec3(0, 0, 0)
        params.dt = 1 / 60
        params.use_gpu_pipeline = False
        params.physx.use_gpu = False
        sim = gym.create_sim(0, args.device, gymapi.SIM_PHYSX, params)
        if sim is None:
            raise RuntimeError("Cannot create Isaac Gym graphics context; run from a graphical desktop")
        options = gymapi.AssetOptions()
        options.fix_base_link = True
        options.disable_gravity = True
        options.collapse_fixed_joints = False
        options.default_dof_drive_mode = gymapi.DOF_MODE_NONE
        asset = gym.load_asset(sim, str(path.parent), path.name, options)
        if asset is None:
            raise RuntimeError("Could not load URDF: " + str(path))
        env = gym.create_env(sim, gymapi.Vec3(-.5, -.5, 0), gymapi.Vec3(.5, .5, 1), 1)
        pose = gymapi.Transform()
        pose.p.z = .30
        pose.r = gymapi.Quat.from_euler_zyx(-math.pi / 2, 0, 0)
        # Preview geometry in a fixed zero pose, without self-contact impulses.
        hand = gym.create_actor(env, asset, pose, "hand_preview", 0, 1)
        num_dofs = gym.get_asset_dof_count(asset)
        properties = gym.get_asset_dof_properties(asset)
        states = np.zeros(num_dofs, dtype=gymapi.DofState.dtype)
        states["pos"] = np.clip(np.zeros(num_dofs), properties["lower"], properties["upper"])
        if not gym.prepare_sim(sim):
            raise RuntimeError("Cannot prepare the preview scene")
        gym.set_actor_dof_states(env, hand, states, gymapi.STATE_ALL)
        # The CPU state API updates FK immediately; no dynamics are stepped.

        camera = gymapi.CameraProperties()
        camera.width, camera.height = 1280, 800
        camera.near_plane, camera.far_plane = .001, 10
        viewer = gym.create_viewer(sim, camera)
        if viewer is None:
            raise RuntimeError("Cannot create Viewer; check DISPLAY and desktop access")
        gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_R, "reset_camera")
        gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_ESCAPE, "quit")
        # Isaac Gym requires unique action names, including key aliases.
        gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_Q, "quit_q")

        def reset_camera():
            gym.viewer_camera_look_at(viewer, env, gymapi.Vec3(.31, -.25, .57), gymapi.Vec3(0, .09, .26))

        reset_camera()
        print("Asset: {}".format(path), flush=True)
        print("{} bodies | {} collision shapes | {} DOFs".format(
            gym.get_asset_rigid_body_count(asset), gym.get_asset_rigid_shape_count(asset), num_dofs), flush=True)
        print("Static preview | R: reset camera | Q/Esc: quit", flush=True)
        frames, running = 0, True
        while running and not gym.query_viewer_has_closed(viewer):
            for event in gym.query_viewer_action_events(viewer):
                if event.value <= 0:
                    continue
                if event.action in ("quit", "quit_q"):
                    running = False
                elif event.action == "reset_camera":
                    reset_camera()
            if not running:
                break
            gym.step_graphics(sim)
            gym.draw_viewer(viewer, sim, False)
            frames += 1
            if args.frames and frames >= args.frames:
                if args.screenshot:
                    args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                    gym.write_viewer_image_to_file(viewer, str(args.screenshot.resolve()))
                break
            time.sleep(1 / 60)
    finally:
        if viewer is not None:
            gym.destroy_viewer(viewer)
        if sim is not None:
            gym.destroy_sim(sim)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
