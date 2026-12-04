"""GPU teacher environment for the fixed-base RapidHand Vision hand.

The actor observes four frames of [normalised q, normalised position targets,
binary pad contacts, local spin axis], followed by each current 13-D object
state in the hand base frame.  The central critic observes current
[q, qdot, targets, actions, object state, local axis, peak pad force vectors].
objSet selects one cross/C/custom/earth object or two Baoding balls.
"""

import json
import hashlib
import math
import warnings
from pathlib import Path
import xml.etree.ElementTree as ET

from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_apply, quat_conjugate, quat_mul
import numpy as np
import torch

from isaacgymenvs.tasks.base.vec_task import VecTask
from isaacgymenvs.utils.object_tasks import OBJECT_SETS, select_objects, validate_goal_objects


class RapidHandRotation(VecTask):
    """Independent hand task; it does not inherit Allegro-specific control."""

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless,
                 virtual_screen_capture=False, force_render=False):
        self.cfg = cfg
        self.hand_camera = None
        self.object_texture = None
        self.object_texture_metadata = None
        self.dataset_collector = None
        self.six_face_task = None
        self.six_face_result = None
        self.goal_orientation_task = None
        self.goal_orientation_result = None
        self.goal_pose_panel = None
        self._goal_pose_previous = None
        self._goal_pose_roots_pending_reset = False
        self._goal_pose_commands = []
        self._goal_interactive_generation = {}
        self._goal_target_indices = {}
        self._goal_previous_targets = {}
        self._goal_success_records = {}
        self.dataset_config = cfg.get("dataset", {})
        self.dataset_env_ids = ()
        if self.dataset_config.get("enabled", False):
            from isaacgymenvs.utils.dataset_collector import resolve_dataset_env_ids
            self.dataset_env_ids = resolve_dataset_env_ids(self.dataset_config, int(cfg["env"]["numEnvs"]))
        self.viewer_axes_config = cfg.get("viewer_axes", {})
        self.viewer_axes_enabled = bool(self.viewer_axes_config.get("enabled", False)) and not headless
        if self.viewer_axes_enabled:
            axis_length = float(self.viewer_axes_config.get("axis_length", 0.1))
            axes_env_id = int(self.viewer_axes_config.get("env_id", -1))
            world_mode = self.viewer_axes_config.get("world_origin_mode", "env")
            world_position = self.viewer_axes_config.get("world_position", [0.16, 0.0, 0.30])
            if (not math.isfinite(axis_length) or axis_length <= 0
                    or not -1 <= axes_env_id < int(cfg["env"]["numEnvs"])
                    or world_mode not in ("env", "global")
                    or len(world_position) != 3
                    or not all(math.isfinite(float(value)) for value in world_position)):
                raise ValueError("Invalid Viewer coordinate-axis configuration")
            print("Viewer axes: red=X, green=Y, blue=Z; solid=object, dashed=world. "
                  + ("World directions are translated beside the selected hand."
                     if world_mode == "env" else "World axes start at simulation global (0,0,0)."))
        self.camera_config = cfg.get("camera", {})
        self.camera_env_ids = ()
        if self.dataset_env_ids:
            # Allocate sensors only for the requested dataset/preview environments.
            from isaacgymenvs.utils.hand_camera import resolve_env_ids
            preview_ids = (resolve_env_ids(self.camera_config, int(cfg["env"]["numEnvs"]))
                           if self.camera_config.get("enabled", False) else ())
            self.camera_env_ids = tuple(dict.fromkeys(preview_ids + self.dataset_env_ids))
            self.camera_config["enabled"] = True
            cfg["camera"] = self.camera_config
        if self.camera_config.get("enabled", False):
            from isaacgymenvs.utils.hand_camera import resolve_env_ids
            if self.camera_config.get("display", False) and headless:
                raise ValueError("camera.display=True requires headless=False for selecting a hand in the Viewer")
            if graphics_device_id < 0:
                raise ValueError("Finger cameras require graphics_device_id >= 0, including headless recording")
            if not self.camera_env_ids:
                self.camera_env_ids = resolve_env_ids(self.camera_config, int(cfg["env"]["numEnvs"]))
            # Env reads this top-level flag before creating the graphics context.
            cfg["enableCameraSensors"] = True
        env = cfg["env"]
        if env.get("handName", "vision_hand") != "vision_hand":
            raise ValueError("RapidHandRotation currently supports vision_hand only")
        if not env.get("legacy_obs", True) or env.get("is_distillation", False):
            raise ValueError("RapidHandRotation currently requires legacy_obs=True and teacher mode")
        if env.get("ablation_mode", "no-pc") != "no-pc":
            raise ValueError("RapidHandRotation currently supports ablation_mode=no-pc only")
        if not env.get("asymmetric_observations", True):
            raise ValueError("RapidHandRotation requires asymmetric_observations=True")
        if cfg["sim"]["up_axis"] != "z":
            raise ValueError("RapidHandRotation requires a z-up simulation")

        self.project_root = Path(__file__).resolve().parents[2]
        self.hand_asset_root = self._asset_path(env.get("handAssetRoot", "assets/rapidhand"))
        self.object_asset_root = self._asset_path(env.get("assetRoot", "assets"))
        with (self.hand_asset_root / "manifest.json").open() as manifest_file:
            manifest = json.load(manifest_file)["hands"]["vision_hand"]
        self.hand_asset_file = env.get("handAssetFile", manifest["asset_file"])
        hand_xml = ET.parse(str(self.hand_asset_root / self.hand_asset_file)).getroot()
        self.expected_dof_names = list(manifest["joint_names"])
        self.num_hand_dofs = int(manifest["num_dofs"])
        self.tactile_link_names = [link.get("name") for link in hand_xml.findall("link")
                                   if "tactile" in link.get("name", "").lower()]
        hand_color = self.dataset_config.get("hand_color", "original") if self.dataset_env_ids else "original"
        if hand_color not in ("original", "gray"):
            raise ValueError("dataset.hand_color must be original or gray")
        self.dataset_static_tactile_colors = bool(
            self.dataset_env_ids and (hand_color == "gray" or self.dataset_config.get("static_tactile_colors", True)))
        self.hand_link_colors = self._link_visual_colors(hand_xml)
        if hand_color == "gray":
            self.hand_link_colors = dict.fromkeys(self.hand_link_colors, (0.35, 0.35, 0.35))
        elif self.dataset_static_tactile_colors:
            for name in self.tactile_link_names:
                self.hand_link_colors[name] = (0.35, 0.35, 0.35)
        self.self_collision = bool(env.get("selfCollision", True))
        self.hand_collision_filters = self._self_collision_filters(
            hand_xml, env.get("selfCollisionIgnorePairs", []))
        self.num_tactile_sensors = len(self.tactile_link_names)
        self.fingertip_link_names = list(manifest["fingertip_links"])
        if self.num_hand_dofs != 20 or self.num_tactile_sensors != 15:
            raise ValueError("Vision hand must contain 20 DOFs and 15 tactile links")
        for link in hand_xml.findall("link"):
            if link.get("name") in self.tactile_link_names and link.find("collision") is None:
                raise ValueError("Tactile link has no collision geometry: " + link.get("name"))

        self._configure_objects(env)
        self.rotation_reward_mode = str(env.get("rotationRewardMode", "angular_velocity"))
        self.six_face_enabled = self.rotation_reward_mode in ("six_faces", "face_twist")
        self.goal_orientation_enabled = self.rotation_reward_mode == "goal_orientation"
        self.goal_pose_config = cfg.get("viewer_goal_pose", {})
        self.goal_pose_enabled = (self.goal_orientation_enabled and not headless
                                  and bool(self.goal_pose_config.get("enabled", False)))
        self.goal_interactive_enabled = bool(self.goal_pose_config.get("interactive", False))
        if self.goal_interactive_enabled and (not self.goal_pose_enabled
                                              or not self.goal_pose_config.get("replay_mode", False)):
            raise ValueError("Interactive goals require test=True and a visible goal-orientation replay")
        if self.goal_pose_enabled:
            goal_env = int(self.goal_pose_config.get("env_id", -1))
            length = float(self.goal_pose_config.get("axis_length", .10))
            refresh_hz = float(self.goal_pose_config.get("refresh_hz", 10.))
            if (not -1 <= goal_env < int(env["numEnvs"]) or not math.isfinite(length) or length <= 0
                    or not math.isfinite(refresh_hz) or refresh_hz <= 0):
                raise ValueError("Invalid goal pose Viewer configuration")
            print("Goal pose display: cyan dashed=target, amber solid=actual truth; "
                  "RGB arrows=X/Y/Z. Numerical poses use hand BASE and XYZW quaternions.")
        validate_goal_objects(self.rotation_reward_mode, self.used_training_objects)
        texture_config = cfg.get("object_texture", {})
        if texture_config.get("require_binding", False):
            if (not texture_config.get("enabled") or
                    self.used_training_objects != [texture_config.get("object_name")]):
                raise ValueError("Required object texture must be enabled and match the single selected object")
            if graphics_device_id < 0 or (headless and not cfg.get("enableCameraSensors", False)):
                raise ValueError("Required object texture needs a graphics device in headless training")
        self.axis = str(env.get("axis", "z"))
        if self.axis not in ("x", "y", "z"):
            raise ValueError("axis must be x, y or z")
        self.frame_stack = int(env.get("frameStack", 4))
        self.max_episode_length = int(env.get("episodeLength", 500))
        if self.frame_stack < 1 or self.max_episode_length < 2:
            raise ValueError("frameStack must be positive and episodeLength at least two")
        self.frame_obs_dim = 2 * self.num_hand_dofs + self.num_tactile_sensors + 3
        self.frame_obs_slices = self._slices(("q", self.num_hand_dofs),
                                           ("targets", self.num_hand_dofs),
                                           ("touch", self.num_tactile_sensors), ("axis", 3))
        self.obs_slices = dict(self.frame_obs_slices)
        history_dim = self.frame_stack * self.frame_obs_dim
        self.obs_slices.update(history=slice(0, history_dim),
                               object=slice(history_dim, history_dim + self.object_state_dim))
        self.state_slices = self._slices(("q", self.num_hand_dofs), ("velocity", self.num_hand_dofs),
                                       ("targets", self.num_hand_dofs), ("actions", self.num_hand_dofs),
                                       ("object", self.object_state_dim), ("axis", 3),
                                       ("tactile_forces", 3 * self.num_tactile_sensors))
        env["numActions"] = self.num_hand_dofs
        env["numObservations"] = history_dim + self.object_state_dim
        env["numStates"] = 4 * self.num_hand_dofs + self.object_state_dim + 3 + 3 * self.num_tactile_sensors
        if self.six_face_enabled:
            from isaacgymenvs.utils.six_face_task import SixFaceTask, FaceTwistTask
            self.face_task_type = FaceTwistTask if self.rotation_reward_mode == "face_twist" else SixFaceTask
            goal_dim = self.face_task_type.OBSERVATION_DIM
            self.obs_slices["six_face_goal"] = slice(env["numObservations"], env["numObservations"] + goal_dim)
            self.state_slices["six_face_goal"] = slice(env["numStates"], env["numStates"] + goal_dim)
            env["numObservations"] += goal_dim
            env["numStates"] += goal_dim
        if self.goal_orientation_enabled:
            from isaacgymenvs.utils.goal_orientation_task import GoalOrientationTask
            goal_dim = GoalOrientationTask.OBSERVATION_DIM
            self.obs_slices["orientation_goal"] = slice(env["numObservations"], env["numObservations"] + goal_dim)
            self.state_slices["orientation_goal"] = slice(env["numStates"], env["numStates"] + goal_dim)
            env["numObservations"] += goal_dim
            env["numStates"] += goal_dim
        self.is_distillation = False
        self.ablation_mode = "no-pc"
        self.debug_viz = bool(env.get("enableDebugVis", False))
        self.contact_threshold = float(env.get("contactThreshold", 0.05))
        self.action_scale = float(env.get("actionScale", 0.1))
        self.target_smoothing = float(env.get("targetSmoothing", 0.8))
        if self.contact_threshold <= 0 or self.action_scale <= 0 or not 0 < self.target_smoothing <= 1:
            raise ValueError("Invalid contact threshold, action scale or target smoothing")
        if not (self.six_face_enabled or self.goal_orientation_enabled) and self.rotation_reward_mode not in ("angular_velocity", "pose_delta"):
            raise ValueError("Unknown rotationRewardMode: {}".format(self.rotation_reward_mode))
        self.pose_rotation_reward = self.rotation_reward_mode == "pose_delta"
        if self.pose_rotation_reward and self.num_objects != 1:
            raise ValueError("pose_delta reward is only supported for single objects")
        self.centered_rotation_reward = bool(env.get("centeredRotationReward", False))
        if self.centered_rotation_reward:
            if not self.pose_rotation_reward:
                raise ValueError("centeredRotationReward requires rotationRewardMode=pose_delta")
            self.positive_spin_reward_limit = float(env.get("positiveSpinRewardLimit", 0.6))
            self.position_tolerance = float(env.get("positionTolerance", 0.005))
            self.position_penalty_distance = float(env.get("positionPenaltyDistance", 0.01))
            self.position_reward_falloff = float(env.get("positionRewardFalloff", 0.015))
            positive_scales = (self.positive_spin_reward_limit, self.position_penalty_distance,
                               self.position_reward_falloff)
            if (not all(math.isfinite(value) and value > 0 for value in positive_scales)
                    or not math.isfinite(self.position_tolerance) or self.position_tolerance < 0):
                raise ValueError("Invalid centered rotation reward limits or distances")
        self.rotation_control_dt = float(cfg["sim"]["dt"]) * int(env.get("controlFrequencyInv", 1))
        if not math.isfinite(self.rotation_control_dt) or self.rotation_control_dt <= 0:
            raise ValueError("Rotation control interval must be positive and finite")
        self.rotation_stall_forward_only = bool(env.get("rotationStallForwardOnly", False))
        stall_timeout = float(env.get("rotationStallTimeout", 0.0))
        stall_grace = float(env.get("rotationStallGracePeriod", 2.0))
        stall_angle = float(env.get("rotationStallMinAngleDeg", 5.0))
        if (not all(math.isfinite(v) for v in (stall_timeout, stall_grace, stall_angle))
                or stall_timeout < 0 or stall_grace < 0 or stall_angle <= 0):
            raise ValueError("Invalid rotation stall timeout, grace period or angle")
        self.rotation_stall_enabled = stall_timeout > 0
        if self.rotation_stall_enabled:
            if self.num_objects != 1:
                raise ValueError("Rotation stall detection currently supports single objects only")
            self.rotation_stall_steps = max(1, math.ceil(stall_timeout / self.rotation_control_dt))
            self.rotation_stall_grace_steps = math.ceil(stall_grace / self.rotation_control_dt)
            self.rotation_stall_min_angle = math.radians(stall_angle)

        try:
            super().__init__(cfg, rl_device, sim_device, graphics_device_id, headless,
                             virtual_screen_capture, force_render)
            self._acquire_tensors()
            if self.six_face_enabled:
                self._init_six_face_task()
            if self.goal_orientation_enabled:
                self._init_goal_orientation_task()
            self._init_grasp_resets()
            self.reset()
            if self.dataset_env_ids:
                from isaacgymenvs.utils.dataset_collector import SensorDatasetCollector
                self.dataset_collector = SensorDatasetCollector(self, self.dataset_config)
        except BaseException:
            try:
                self.close()
            except Exception as error:
                warnings.warn("Cleanup after initialization failure: {}".format(error))
            raise
        print("{}: {} DOFs, {} pads, actor {}, critic {}, objects {}".format(
            type(self).__name__, self.num_actions, self.num_tactile_sensors, self.num_obs, self.num_states,
            ", ".join(self.used_training_objects)))

    def _configure_objects(self, env):
        self.object_set_id = str(env.get("objSet", "cross"))
        if self.object_set_id not in ("cross", "C", "ball", "custom", "earth"):
            raise ValueError("RapidHandRotation supports objSet=cross, C, ball, custom or earth")
        if self.object_set_id == "ball" and str(env.get("axis", "z")) != "z":
            raise ValueError("The two-ball task currently supports axis=z only")
        self.used_training_objects = select_objects(self.object_set_id, env.get("objectName", ""))
        self.num_training_objects = len(self.used_training_objects)
        self.object_sets = OBJECT_SETS
        self.num_objects = 2 if self.object_set_id == "ball" else 1
        self.object_state_dim = 13 * self.num_objects

    def _init_six_face_task(self):
        from isaacgymenvs.utils.hand_camera import top_camera_mount, _pose_array
        env = self.cfg["env"]
        mount, camera = top_camera_mount(self.dataset_config.get("top_camera", {}), env)
        if camera["base_link"] != "BASE":
            raise ValueError("six_faces requires the top camera to be fixed to BASE")
        # Same mount and optical convention as collected camera poses, without
        # creating thousands of rendering sensors during training.
        mount.r = mount.r * gymapi.Quat(-0.5, 0.5, -0.5, 0.5)
        self.six_face_camera_pose = torch.tensor(_pose_array(mount), device=self.device).expand(self.num_envs, -1)
        config = dict(env.get("sixFace", {}))
        config.update(object_half_extent=0.03 * float(env.get("objectScale", 1.0)),
            position_tolerance=float(env.get("positionTolerance", 0.015)),
            camera_width=camera["width"], camera_height=camera["height"],
            camera_horizontal_fov=camera["horizontal_fov"], camera_near=camera["near_plane"],
            camera_far=camera["far_plane"])
        self.six_face_config = config
        self.six_face_task = self.face_task_type(config, self.num_envs, self.device, self.rotation_control_dt)
        self.six_face_terminal = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.six_face_position_distance = float(env.get("positionPenaltyDistance", 0.01))
        if not math.isfinite(self.six_face_position_distance) or self.six_face_position_distance <= 0:
            raise ValueError("positionPenaltyDistance must be positive for six_faces")

    def _asset_path(self, value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.project_root / path

    def _init_goal_orientation_task(self):
        from isaacgymenvs.utils.goal_orientation_task import GoalOrientationTask
        self.goal_orientation_config = dict(self.cfg["env"].get("goalOrientation", {}))
        self.goal_orientation_task = GoalOrientationTask(
            self.goal_orientation_config, self.num_envs, self.device, self.rotation_control_dt)
        self.goal_orientation_terminal = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.goal_orientation_position_distance = float(self.cfg["env"].get("positionPenaltyDistance", 0.01))
        if not math.isfinite(self.goal_orientation_position_distance) or self.goal_orientation_position_distance <= 0:
            raise ValueError("positionPenaltyDistance must be positive for goal_orientation")

    def set_training_epoch(self, epoch):
        """PPO calls this before each rollout, including after checkpoint resume."""
        if self.goal_orientation_task is not None:
            self.goal_orientation_task.set_training_epoch(epoch)

    def get_env_state(self):
        # Physical simulation state was never checkpointed by this environment.
        # Persist curriculum so the first reset after resume uses the right range.
        if self.goal_orientation_task is None:
            return None
        return {"goal_orientation": {"training_epoch": self.goal_orientation_task.training_epoch}}

    def set_env_state(self, state):
        if self.goal_orientation_task is not None and state is not None:
            self.goal_orientation_task.set_training_epoch(state["goal_orientation"]["training_epoch"])

    @staticmethod
    def _slices(*fields):
        result, start = {}, 0
        for name, width in fields:
            result[name] = slice(start, start + width)
            start += width
        return result

    @staticmethod
    def _quat_from_euler(euler):
        roll, pitch, yaw = (float(value) for value in euler)
        # Isaac Gym's binding takes (roll, pitch, yaw), despite the method name.
        return gymapi.Quat.from_euler_zyx(roll, pitch, yaw)

    @staticmethod
    def _link_visual_colors(hand_xml):
        # Alternate along the URDF tree, including fixed links. Red and green
        # are reserved for tactile state so ordinary links cannot mimic a pad.
        palette = ((0.15, 0.40, 0.95), (1.0, 0.65, 0.12),
                   (0.65, 0.25, 0.90), (0.15, 0.80, 0.90))
        children = {link.get("name"): [] for link in hand_xml.findall("link")}
        child_links = set()
        for joint in hand_xml.findall("joint"):
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            children[parent].append(child)
            child_links.add(child)
        pending = [(name, 0) for name in children if name not in child_links]
        colors = {}
        while pending:
            name, depth = pending.pop()
            colors[name] = (1.0, 0.0, 0.0) if "tactile" in name.lower() else palette[depth % len(palette)]
            pending.extend((child, depth + 1) for child in children[name])
        return colors

    @staticmethod
    def _self_collision_filters(hand_xml, ignored_pairs):
        # Keep tactile bodies separate for sensing, but filter contacts within
        # each fixed assembly and across each directly connected joint. One
        # unique bit per moving joint excludes exactly those assembly pairs.
        joints = hand_xml.findall("joint")
        fixed_parent = {joint.find("child").get("link"): joint.find("parent").get("link")
                        for joint in joints if joint.get("type") == "fixed"}

        def assembly(name):
            while name in fixed_parent:
                name = fixed_parent[name]
            return name

        link_assembly = {link.get("name"): assembly(link.get("name"))
                         for link in hand_xml.findall("link")}
        masks = {name: 0 for name in link_assembly.values()}
        edges = [(assembly(joint.find("parent").get("link")),
                  assembly(joint.find("child").get("link")))
                 for joint in joints if joint.get("type") != "fixed"]
        # The two-axis finger mounts also overlap the palm across their small
        # intermediate link. Explicit assembly pairs handle these exceptions.
        for first, second in ignored_pairs:
            if first not in link_assembly or second not in link_assembly:
                raise ValueError("Unknown self-collision exclusion: " + str((first, second)))
            edges.append((assembly(first), assembly(second)))
        if len(edges) > 31:
            raise ValueError("Hand self-collision filtering exceeds the available mask bits")
        for bit, (parent, child) in enumerate(edges):
            masks[parent] |= 1 << bit
            masks[child] |= 1 << bit
        if any(mask == 0 for mask in masks.values()):
            raise ValueError("Hand contains an isolated assembly without a collision filter")
        return {name: masks[group] for name, group in link_assembly.items()}

    def allocate_buffers(self):
        # VecTask's default allocator contains Allegro observation assumptions.
        shape = self.num_envs
        self.obs_buf = torch.zeros((shape, self.num_obs), device=self.device)
        self.states_buf = torch.zeros((shape, self.num_states), device=self.device)
        self.rew_buf = torch.zeros(shape, device=self.device)
        self.reset_buf = torch.ones(shape, device=self.device, dtype=torch.long)
        self.timeout_buf = torch.zeros(shape, device=self.device, dtype=torch.long)
        self.progress_buf = torch.zeros(shape, device=self.device, dtype=torch.long)
        self.randomize_buf = torch.zeros(shape, device=self.device, dtype=torch.long)
        self.actions = torch.zeros((shape, self.num_actions), device=self.device)
        self.prev_targets = torch.zeros_like(self.actions)
        self.cur_targets = torch.zeros_like(self.actions)
        self.obs_history = torch.zeros((shape, self.frame_stack, self.frame_obs_dim), device=self.device)
        self._history_needs_reset = torch.ones(shape, device=self.device, dtype=torch.bool)
        self.tactile_forces = torch.zeros((shape, self.num_tactile_sensors, 3), device=self.device)
        self.tactile_force_norm = torch.zeros((shape, self.num_tactile_sensors), device=self.device)
        self.tactile_contacts = torch.zeros_like(self.tactile_force_norm)
        self.spin_axis = torch.zeros((shape, 3), device=self.device)
        self.spin_axis[:, ("x", "y", "z").index(self.axis)] = 1.0
        if self.num_objects == 2:
            self.previous_ball_vector = torch.zeros((shape, 3), device=self.device)
            self.orbit_angle_accumulator = torch.zeros(shape, device=self.device)
        if self.rotation_stall_enabled or self.pose_rotation_reward:
            self.previous_object_quat = torch.zeros((shape, 4), device=self.device)
        if self.pose_rotation_reward:
            self.rotation_episode_sums = {
                key: torch.zeros(shape, device=self.device)
                for key in ("angle", "sampled_spin", "spin_reward", "reward", "reverse_steps")
            }
        if self.rotation_stall_enabled:
            self.rotation_step_angles = torch.zeros((self.rotation_stall_steps, shape), device=self.device)
            self.rotation_window_index = 0
            self.rotation_stalled = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.extras = {}
        self._physics_substep = 0

    def create_sim(self):
        self.dt = self.sim_params.dt
        self.up_axis_idx = 2
        self.sim = super().create_sim(self.device_id, self.graphics_device_id,
                                      self.physics_engine, self.sim_params)
        ground = gymapi.PlaneParams()
        ground.normal = gymapi.Vec3(0, 0, 1)
        self.gym.add_ground(self.sim, ground)
        self._create_envs()
        if self.camera_config.get("enabled", False):
            from isaacgymenvs.utils.hand_camera import HandCameraMonitor
            self.hand_camera = HandCameraMonitor(self, self.camera_config)
        return self.sim

    def _create_black_ground(self, env, env_id):
        # Cameras render their own environment. The viewer needs only the env-0
        # cover, which spans the grid; also cover each environment with cameras.
        # No physics shapes or DOFs are added, and no-render training skips this.
        if (not self.cfg.get("blackGround", True) or self.graphics_device_id < 0
                or (env_id != 0 and env_id not in self.camera_env_ids)):
            return
        if not hasattr(self, "_black_ground_asset"):
            options = gymapi.AssetOptions()
            options.fix_base_link = True
            options.disable_gravity = True
            self._black_ground_asset = self.gym.load_asset(
                self.sim, str(self.project_root / "assets/rapidhand"),
                "urdf/black_ground.urdf", options)
            if (self._black_ground_asset is None
                    or self.gym.get_asset_rigid_shape_count(self._black_ground_asset) != 0):
                raise RuntimeError("Black ground must be visual-only, with no collision shapes")
        pose = gymapi.Transform()
        pose.p.z = 0.001  # Avoid depth fighting with the unchanged z=0 plane.
        self.gym.create_actor(env, self._black_ground_asset, pose, "black_ground", env_id, 0)

    def _create_envs(self):
        env_cfg = self.cfg["env"]
        options = gymapi.AssetOptions()
        options.fix_base_link = True
        options.disable_gravity = True
        options.collapse_fixed_joints = False
        options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        options.armature = 0.001
        options.thickness = 0.001
        options.angular_damping = 0.01
        hand_asset = self.gym.load_asset(self.sim, str(self.hand_asset_root), self.hand_asset_file, options)
        if hand_asset is None:
            raise RuntimeError("Failed to load Vision hand")
        if self.self_collision:
            shape_props = self.gym.get_asset_rigid_shape_properties(hand_asset)
            shape_ranges = self.gym.get_asset_rigid_body_shape_indices(hand_asset)
            for name, shape_range in zip(self.gym.get_asset_rigid_body_names(hand_asset), shape_ranges):
                for shape_index in range(shape_range.start, shape_range.start + shape_range.count):
                    shape_props[shape_index].filter = self.hand_collision_filters[name]
            self.gym.set_asset_rigid_shape_properties(hand_asset, shape_props)
        self.dof_names = list(self.gym.get_asset_dof_names(hand_asset))
        if len(self.dof_names) != self.num_actions or set(self.dof_names) != set(self.expected_dof_names):
            raise RuntimeError("Imported DOFs differ from the Vision manifest: " + str(self.dof_names))
        self.dof_name_to_index = {name: index for index, name in enumerate(self.dof_names)}
        props = self.gym.get_asset_dof_properties(hand_asset)
        if not np.all(np.isfinite(props["lower"])) or not np.all(props["lower"] < props["upper"]):
            raise ValueError("Vision hand has invalid DOF limits")
        props["driveMode"].fill(gymapi.DOF_MODE_POS)
        props["stiffness"].fill(float(env_cfg.get("stiffness", 3.0)))
        props["damping"].fill(float(env_cfg.get("damping", 0.5)))
        props["friction"].fill(0.01)
        # Keep the URDF's 1 Nm effort limits; do not apply Allegro's 20 Nm controller.
        if not np.all(np.isfinite(props["effort"])) or not np.all(props["effort"] > 0):
            raise ValueError("Vision hand requires positive URDF effort limits")
        default_q = np.clip(np.zeros(self.num_actions, dtype=np.float32), props["lower"], props["upper"])
        for name, value in env_cfg.get("defaultJointPositions", {}).items():
            if name not in self.dof_name_to_index:
                raise ValueError("Unknown initial joint name: " + name)
            index = self.dof_name_to_index[name]
            default_q[index] = np.clip(float(value), props["lower"][index], props["upper"][index])
        self.dof_lower_limits = torch.tensor(props["lower"].copy(), device=self.device)
        self.dof_upper_limits = torch.tensor(props["upper"].copy(), device=self.device)
        self.default_dof_pos = torch.tensor(default_q, device=self.device)
        self.num_hand_bodies = self.gym.get_asset_rigid_body_count(hand_asset)

        object_options = gymapi.AssetOptions()
        object_options.disable_gravity = False
        object_options.fix_base_link = False
        object_options.collapse_fixed_joints = True
        object_options.angular_damping = float(env_cfg.get("objectAngularDamping", 0.01))
        self.object_asset_dict = {}
        for name in self.used_training_objects:
            filename = "urdf/objects/" + name + ".urdf"
            asset = self.gym.load_asset(self.sim, str(self.object_asset_root), filename, object_options)
            if asset is None or self.gym.get_asset_dof_count(asset) != 0:
                raise RuntimeError("Object must be a successfully imported rigid asset: " + name)
            self.object_asset_dict[name] = asset

        texture_config = self.cfg.get("object_texture", {})
        textured_actors = 0
        if (texture_config.get("enabled", False)
                and texture_config.get("object_name", "set_obj6_block_corner") in self.used_training_objects
                and self.graphics_device_id >= 0):
            from isaacgymenvs.utils.object_texture import FixedObjectTexture
            self.object_texture = FixedObjectTexture(
                self.gym, self.sim, self.object_asset_root, texture_config)
            self.object_texture_metadata = self.object_texture.metadata

        aggregate_mode = int(env_cfg.get("aggregateMode", 1))
        hand_shapes = self.gym.get_asset_rigid_shape_count(hand_asset)
        aggregate_sizes = {
            name: (self.num_hand_bodies + self.num_objects * self.gym.get_asset_rigid_body_count(asset),
                   hand_shapes + self.num_objects * self.gym.get_asset_rigid_shape_count(asset))
            for name, asset in self.object_asset_dict.items()
        }

        hand_positions, hand_quaternions = [], []
        spacing = float(env_cfg.get("envSpacing", 0.4))
        lower, upper = gymapi.Vec3(-spacing, -spacing, 0), gymapi.Vec3(spacing, spacing, spacing)
        columns = max(1, int(math.sqrt(self.num_envs)))
        self.envs, self.hands, self.objects = [], [], []
        hand_indices, object_indices, class_indices = [], [], []
        tactile_indices, fingertip_indices, initial_object_states = [], [], []
        self.tactile_body_handles = []
        self._visual_env_ids = tuple(range(self.num_envs)) if not self.headless else self.camera_env_ids
        self._tactile_visual_state = (np.zeros((len(self._visual_env_ids), self.num_tactile_sensors), dtype=bool)
                                      if self._visual_env_ids and not self.dataset_static_tactile_colors else None)
        friction = float(env_cfg.get("friction", 1.0))
        mass = float(env_cfg.get("objectMass", 0.05))
        scale = float(env_cfg.get("objectScale", 1.0))
        if mass <= 0 or scale <= 0:
            raise ValueError("objectMass and objectScale must be positive")
        for index in range(self.num_envs):
            hand_pose = self._hand_start_pose(index)
            hand_positions.append([hand_pose.p.x, hand_pose.p.y, hand_pose.p.z])
            hand_quaternions.append([hand_pose.r.x, hand_pose.r.y, hand_pose.r.z, hand_pose.r.w])
            object_poses = self._object_start_poses(hand_pose)
            if len(object_poses) != self.num_objects:
                raise ValueError("Object pose count does not match the task")
            class_index = index % self.num_training_objects
            name = self.used_training_objects[class_index]
            env = self.gym.create_env(self.sim, lower, upper, columns)
            if aggregate_mode >= 1:
                # Group the hand and all manipulated objects, as in Allegro.
                # True keeps intra-aggregate collisions; shape filters still apply.
                bodies, shapes = aggregate_sizes[name]
                if not self.gym.begin_aggregate(env, bodies, shapes, True):
                    raise RuntimeError("Failed to begin aggregate for environment {}".format(index))
            # -1 preserves our per-shape assembly filters; 1 disables all self
            # collisions for reproducing older runs. Object filter 0 contacts both.
            hand_filter = -1 if self.self_collision else 1
            hand = self.gym.create_actor(env, hand_asset, hand_pose, "hand", index, hand_filter)
            self.gym.set_actor_dof_properties(env, hand, props)
            if not self.headless or index in self.camera_env_ids:
                for link_name, color in self.hand_link_colors.items():
                    body = self.gym.find_actor_rigid_body_handle(env, hand, link_name)
                    self.gym.set_rigid_body_color(env, hand, body, gymapi.MESH_VISUAL_AND_COLLISION,
                                                  gymapi.Vec3(*color))
            env_objects, env_object_indices, env_initial_states = [], [], []
            for slot, object_pose in enumerate(object_poses):
                actor_name = "object" if self.num_objects == 1 else "object_{}".format(slot)
                obj = self.gym.create_actor(env, self.object_asset_dict[name], object_pose, actor_name, index, 0)
                self.gym.set_actor_scale(env, obj, scale)
                if self.object_texture is not None and self.object_texture.apply(env, obj, name):
                    textured_actors += 1
                if self.num_objects > 1 and (not self.headless or index in self.camera_env_ids):
                    color = (0.95, 0.95, 0.95) if slot == 0 else (1.0, 0.72, 0.10)
                    for body in range(self.gym.get_actor_rigid_body_count(env, obj)):
                        self.gym.set_rigid_body_color(env, obj, body, gymapi.MESH_VISUAL_AND_COLLISION,
                                                      gymapi.Vec3(*color))
                body_props = self.gym.get_actor_rigid_body_properties(env, obj)
                total_mass = sum(body.mass for body in body_props)
                if total_mass <= 0:
                    raise ValueError("Imported object has nonpositive mass: " + name)
                for body in body_props:
                    body.mass *= mass / total_mass
                self.gym.set_actor_rigid_body_properties(env, obj, body_props, True)
                env_objects.append(obj)
                env_object_indices.append(self.gym.get_actor_index(env, obj, gymapi.DOMAIN_SIM))
                env_initial_states.append([object_pose.p.x, object_pose.p.y, object_pose.p.z,
                                           object_pose.r.x, object_pose.r.y, object_pose.r.z, object_pose.r.w,
                                           0, 0, 0, 0, 0, 0])
            for actor in [hand] + env_objects:
                shape_props = self.gym.get_actor_rigid_shape_properties(env, actor)
                for shape_prop in shape_props:
                    shape_prop.friction = friction
                self.gym.set_actor_rigid_shape_properties(env, actor, shape_props)
            if aggregate_mode >= 1:
                if not self.gym.end_aggregate(env):
                    raise RuntimeError("Failed to end aggregate for environment {}".format(index))
            hand_indices.append(self.gym.get_actor_index(env, hand, gymapi.DOMAIN_SIM))
            object_indices.append(env_object_indices[0] if self.num_objects == 1 else env_object_indices)
            class_indices.append([class_index])
            tactile_handles = [self.gym.find_actor_rigid_body_handle(env, hand, name)
                               for name in self.tactile_link_names]
            tip_handles = [self.gym.find_actor_rigid_body_handle(env, hand, name)
                           for name in self.fingertip_link_names]
            if min(tactile_handles + tip_handles) < 0:
                raise RuntimeError("Imported Vision hand is missing a tactile or fingertip body")
            tactile_indices.append([self.gym.get_actor_rigid_body_index(env, hand, handle, gymapi.DOMAIN_SIM)
                                    for handle in tactile_handles])
            fingertip_indices.append([self.gym.get_actor_rigid_body_index(env, hand, handle, gymapi.DOMAIN_SIM)
                                      for handle in tip_handles])
            self.tactile_body_handles.append(tactile_handles)
            initial_object_states.append(env_initial_states[0] if self.num_objects == 1 else env_initial_states)
            self.envs.append(env)
            self.hands.append(hand)
            self.objects.append(env_objects[0] if self.num_objects == 1 else env_objects)
            # Append outside the aggregate, keeping the hand first in its env:
            # existing tactile/camera handles must retain their original offsets.
            self._create_black_ground(env, index)
        if texture_config.get("require_binding", False):
            expected = self.num_envs * self.num_objects
            if self.object_texture is None or textured_actors != expected:
                raise RuntimeError("Required object texture bound to {}/{} actors".format(textured_actors, expected))
            print("Fixed object texture: {} sha256={} bound={}/{} graphics_device={}".format(
                texture_config["object_name"], self.object_texture_metadata["texture_sha256"],
                textured_actors, expected, self.graphics_device_id), flush=True)
        self.hand_indices = torch.tensor(hand_indices, device=self.device, dtype=torch.long)
        self.object_indices = torch.tensor(object_indices, device=self.device, dtype=torch.long)
        self.object_class_indices = torch.tensor(class_indices, device=self.device, dtype=torch.long)
        self.tactile_body_indices = torch.tensor(tactile_indices, device=self.device, dtype=torch.long)
        self.fingertip_body_indices = torch.tensor(fingertip_indices, device=self.device, dtype=torch.long)
        self.object_init_state = torch.tensor(initial_object_states, device=self.device)
        self.hand_base_position = torch.tensor(hand_positions, device=self.device)
        self.hand_base_quat = torch.tensor(hand_quaternions, device=self.device)
        self.hand_base_inverse_quat = quat_conjugate(self.hand_base_quat)
        normal = torch.tensor(env_cfg.get("palmNormalLocal", [0, -1, 0]), device=self.device, dtype=torch.float)
        if torch.linalg.vector_norm(normal).item() <= 0:
            raise ValueError("palmNormalLocal cannot be zero")
        self.palm_normal_local = normal / torch.linalg.vector_norm(normal)
        self.axis_local = quat_apply(self.hand_base_inverse_quat, self.spin_axis)

    def _hand_start_pose(self, env_id):
        """Fixed BASE pose; specialized tasks may assign different poses per env."""
        env = self.cfg["env"]
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*env.get("handPosition", [0, 0, 0.30]))
        pose.r = self._quat_from_euler(env.get("handRotationEuler", [-math.pi / 2, 0, 0]))
        return pose

    def _object_start_poses(self, hand_pose):
        env = self.cfg["env"]
        if self.num_objects == 2:
            positions = env.get("ballPositionsLocal", [[-0.020, -0.055, 0.11], [0.030, -0.055, 0.11]])
            if len(positions) != 2 or any(len(position) != 3 for position in positions):
                raise ValueError("ballPositionsLocal must contain exactly two xyz centres")
            if not all(math.isfinite(float(value)) for position in positions for value in position):
                raise ValueError("ballPositionsLocal must contain finite coordinates")
            radius = float(env.get("ballRadius", 0.022)) * float(env.get("objectScale", 1.0))
            separation = math.sqrt(sum((float(positions[1][i]) - float(positions[0][i])) ** 2 for i in range(3)))
            if radius <= 0 or separation < 2 * radius:
                raise ValueError("Initial balls must have a positive radius and non-overlapping centres")
        else:
            positions = [env.get("objectPositionLocal", [0.005, -0.055, 0.11])]
        poses = []
        for position in positions:
            pose = gymapi.Transform()
            pose.p = hand_pose.p + hand_pose.r.rotate(gymapi.Vec3(*(float(value) for value in position)))
            pose.r = self._quat_from_euler(env.get("objectRotationEuler", [0, 0, 0]))
            poses.append(pose)
        return poses

    def _object_states_in_hand_frame(self, states):
        # Handle one object [N,13] and several objects [N,K,13] without changing
        # the single-object observation layout or ordering.
        flat = states.reshape(-1, 13)
        inverse = self.hand_base_inverse_quat[:, None, :].expand(-1, self.num_objects, -1).reshape(-1, 4)
        base = self.hand_base_position[:, None, :].expand(-1, self.num_objects, -1).reshape(-1, 3)
        local = torch.cat((quat_apply(inverse, flat[:, :3] - base),
                           quat_mul(inverse, flat[:, 3:7]),
                           quat_apply(inverse, flat[:, 7:10]),
                           quat_apply(inverse, flat[:, 10:13])), dim=-1)
        return local.reshape(states.shape)

    def set_viewer(self):
        super().set_viewer()
        if self.viewer is not None:
            env = self.cfg["env"]
            self.gym.viewer_camera_look_at(
                self.viewer, self.envs[0],
                gymapi.Vec3(*env.get("viewerPosition", [0.45, -0.45, 0.65])),
                gymapi.Vec3(*env.get("viewerTarget", [0.0, 0.08, 0.34])))
        if self.hand_camera is not None:
            self.hand_camera.bind_viewer(self.viewer)
        if self.viewer is not None and getattr(self, "goal_interactive_enabled", False):
            self.gym.subscribe_viewer_keyboard_event(self.viewer, gymapi.KEY_N, "goal_random")

    def on_viewer_event(self, event):
        if (getattr(self, "goal_interactive_enabled", False)
                and event.action == "goal_random" and event.value > 0):
            self._queue_goal_pose_command(dict(kind="random", env_id=self._goal_pose_env_id()))
        if self.hand_camera is not None:
            self.hand_camera.handle_event(event)

    def before_viewer_draw(self):
        self.clear_viewer_overlays()
        if self.hand_camera is not None:
            self.hand_camera.poll()
            self.hand_camera.draw_selection()
        if getattr(self, "goal_pose_enabled", False):
            self._draw_goal_pose()
        else:
            self._draw_coordinate_axes()

    def _goal_pose_env_id(self):
        env_id = int(self.goal_pose_config.get("env_id", -1))
        if env_id == -1:
            return self.hand_camera.selected_id if self.hand_camera is not None else 0
        return env_id

    def _goal_pose_snapshot(self, refresh=True):
        from isaacgymenvs.utils.goal_pose_viewer import pose_snapshot
        if self.goal_orientation_task is None or not hasattr(self, "root_state_tensor"):
            return None
        # A GPU reset setter has not reached the simulation until simulate().
        # Refreshing before that point overwrites the newly reset root cache.
        if refresh and not self._goal_pose_roots_pending_reset:
            self.gym.refresh_actor_root_state_tensor(self.sim)
        env_id = self._goal_pose_env_id()
        task = self.goal_orientation_task
        actual = self.root_state_tensor[self.object_indices[env_id]].reshape(-1, 13)[0].detach().cpu().numpy()
        hand = torch.cat((self.hand_base_position[env_id], self.hand_base_quat[env_id])).detach().cpu().numpy()
        state = dict(env_id=env_id, half_extent=.03 * float(self.cfg["env"].get("objectScale", 1.)),
                     rotation_tolerance_deg=math.degrees(task.rotation_tolerance),
                     position_tolerance_mm=task.position_tolerance * 1000.,
                     max_linear_speed=task.max_linear_speed, max_angular_speed=task.max_angular_speed,
                     hold_seconds=float(task.hold_steps[env_id]) * self.rotation_control_dt,
                     hold_required_seconds=task.hold_required * self.rotation_control_dt,
                     age_seconds=float(task.goal_age[env_id]) * self.rotation_control_dt,
                     success=bool(task.success[env_id]), timed_out=bool(task.timed_out[env_id]))
        snapshot = pose_snapshot(actual, hand, self.object_reference_local[env_id].detach().cpu().numpy(),
                                 task.target_quaternion[env_id].detach().cpu().numpy(),
                                 self.cfg["env"].get("handPosition", [0., 0., .30]), state)
        if self._goal_pose_previous is not None and self._goal_pose_previous[0] == env_id:
            snapshot["previous_episode"] = dict(self._goal_pose_previous[1])
        if getattr(self, "goal_interactive_enabled", False):
            snapshot.update(interactive=True, target_index=self._goal_target_indices.get(env_id, 1),
                            physical_generation=self._goal_interactive_generation.get(env_id, 0))
            if env_id in self._goal_previous_targets:
                snapshot["previous_goal"] = dict(self._goal_previous_targets[env_id])
        return snapshot

    def _draw_goal_pose(self):
        if self.viewer is None:
            return
        from isaacgymenvs.utils.goal_pose_viewer import scene_lines
        snapshot = self._goal_pose_snapshot()
        if snapshot is None:
            return
        vertices, colors = scene_lines(snapshot, float(self.goal_pose_config.get("axis_length", .10)))
        if len(vertices):
            self.gym.add_lines(self.viewer, self.envs[snapshot["env_id"]], len(vertices), vertices, colors)
        if self.goal_pose_config.get("panel", True):
            if self.goal_pose_panel is None:
                from isaacgymenvs.utils.goal_pose_panel import GoalPosePanel
                self.goal_pose_panel = GoalPosePanel(float(self.goal_pose_config.get("refresh_hz", 10.)),
                    on_command=self._queue_goal_pose_command if self.goal_interactive_enabled else None)
            self.goal_pose_panel.update(snapshot)

    def _queue_goal_pose_command(self, command):
        """GUI callbacks only enqueue. A target never changes inside a physics substep."""
        if not getattr(self, "goal_interactive_enabled", False):
            raise ValueError("Interactive goal editing is disabled")
        from isaacgymenvs.utils.goal_pose_viewer import command_target_quaternion
        env_id = command.get("env_id", self._goal_pose_env_id())
        if isinstance(env_id, bool) or not isinstance(env_id, (int, np.integer)) or not 0 <= env_id < self.num_envs:
            raise ValueError("Invalid goal environment")
        command_target_quaternion(command, [0., 0., 0., 1.])
        if len(self._goal_pose_commands) >= 64:
            raise ValueError("Goal commands pending; wait for the next control step")
        generation = command.get("physical_generation", self._goal_interactive_generation.get(int(env_id), 0))
        if isinstance(generation, bool) or not isinstance(generation, (int, np.integer)) or generation < 0:
            raise ValueError("Invalid goal interaction generation")
        clean = dict(kind=command["kind"], env_id=int(env_id), _generation=int(generation))
        for key in ("axis", "angles_deg"):
            if key in command:
                clean[key] = [float(value) for value in command[key]]
        if "angle_deg" in command:
            clean["angle_deg"] = float(command["angle_deg"])
        self._goal_pose_commands.append(clean)

    def _apply_goal_pose_commands(self):
        """Commit queued goals after completed physics and any safety reset."""
        if not getattr(self, "goal_interactive_enabled", False) or not self._goal_pose_commands:
            return False
        from isaacgymenvs.utils.goal_pose_viewer import command_target_quaternion
        commands, self._goal_pose_commands = self._goal_pose_commands, []
        task, changed = self.goal_orientation_task, False
        local = self._object_states_in_hand_frame(self.root_state_tensor[self.object_indices])
        for command in commands:
            env_id = command["env_id"]
            if command["_generation"] != self._goal_interactive_generation.get(env_id, 0):
                print("Goal edit discarded: environment {} was physically reset.".format(env_id))
                continue
            current = task.target_quaternion[env_id].detach().cpu().numpy()
            target = command_target_quaternion(command, current)
            # Save the last goal independently of the next goal's live state.
            if bool(task.success[env_id]) and env_id in self._goal_success_records:
                previous = dict(self._goal_success_records[env_id], status="SUCCESS")
            else:
                from isaacgymenvs.utils.goal_orientation_task import quaternion_distance
                error = quaternion_distance(task.target_quaternion[env_id:env_id + 1], local[env_id:env_id + 1, 3:7])
                previous = dict(status="SUCCESS" if bool(task.success[env_id]) else
                                ("TIMEOUT" if bool(task.timed_out[env_id]) else "CHANGED"),
                                rotation_error_deg=float(torch.rad2deg(error)[0]),
                                position_error_mm=float(torch.linalg.vector_norm(
                                    local[env_id, :3] - self.object_reference_local[env_id])) * 1000.,
                                age_seconds=float(task.goal_age[env_id]) * self.rotation_control_dt)
            values = None if target is None else torch.as_tensor(target, dtype=local.dtype, device=self.device)[None]
            task.retarget([env_id], local[:, :7], values)
            self._goal_previous_targets[env_id] = previous
            self._goal_success_records.pop(env_id, None)
            self._goal_target_indices[env_id] = self._goal_target_indices.get(env_id, 1) + 1
            changed = True
            print("Goal {} / env {}: {} applied; physical state preserved; previous {}.".format(
                self._goal_target_indices[env_id], env_id, command["kind"], previous["status"]))
        if changed:
            goal = task.observation(local[:, :7], self.object_reference_local)
            self.obs_buf[:, self.obs_slices["orientation_goal"]] = goal
            self.states_buf[:, self.state_slices["orientation_goal"]] = goal
        return changed

    def _record_goal_pose_terminal(self):
        env_id = self._goal_pose_env_id()
        if bool(self.reset_buf[env_id]):
            snapshot = self._goal_pose_snapshot(refresh=False)
            if snapshot is not None:
                status = "SUCCESS" if snapshot["success"] else ("TIMEOUT" if snapshot["timed_out"] else "ENDED")
                if getattr(self, "goal_interactive_enabled", False):
                    status = "PHYSICAL RESET"
                self._goal_pose_previous = (env_id, dict(status=status,
                    rotation_error_deg=snapshot["rotation_error_deg"] if snapshot["valid"] else float("nan"),
                    position_error_mm=snapshot["position_error_mm"] if snapshot["valid"] else float("nan"),
                    age_seconds=snapshot["age_seconds"]))
                if getattr(self, "goal_interactive_enabled", False):
                    self._goal_previous_targets[env_id] = dict(self._goal_pose_previous[1])

    def clear_viewer_overlays(self):
        """Own the single Viewer line buffer shared by selection and axes."""
        if self.viewer is not None:
            self.gym.clear_lines(self.viewer)
        if self.hand_camera is not None:
            self.hand_camera._lines_drawn = False

    @staticmethod
    def _coordinate_axis_lines(position, quaternion, length, dashed=False):
        """Arrow vertices in the supplied frame, with RGB denoting +X/+Y/+Z."""
        position = np.asarray(position, dtype=np.float32)
        quaternion = np.asarray(quaternion, dtype=np.float32)
        quaternion = quaternion / np.linalg.norm(quaternion)
        xyz, w = quaternion[:3], quaternion[3]
        cross = np.asarray([[0., -xyz[2], xyz[1]], [xyz[2], 0., -xyz[0]],
                            [-xyz[1], xyz[0], 0.]], dtype=np.float32)
        rotation = np.eye(3, dtype=np.float32) + 2 * (w * cross + cross @ cross)
        vertices, colors = [], []
        for axis in range(3):
            direction = rotation[:, axis] * length
            side = rotation[:, (axis + 1) % 3] * length * 0.08
            tip = position + direction
            shafts = [(start, start + 0.16) for start in (0., 0.24, 0.48, 0.72)] if dashed else [(0., 1.)]
            segments = [(position + start * direction, position + end * direction) for start, end in shafts]
            segments.extend(((tip, tip - 0.18 * direction + side),
                             (tip, tip - 0.18 * direction - side)))
            vertices.extend(segments)
            colors.extend([np.eye(3, dtype=np.float32)[axis]] * len(segments))
        return np.asarray(vertices, dtype=np.float32), np.asarray(colors, dtype=np.float32)

    def _draw_coordinate_axes(self):
        if not self.viewer_axes_enabled or self.viewer is None or not hasattr(self, "root_state_tensor"):
            return
        config = self.viewer_axes_config
        env_id = int(config.get("env_id", -1))
        if env_id == -1:
            env_id = self.hand_camera.selected_id if self.hand_camera is not None else 0
        env = self.envs[env_id]
        length = float(config.get("axis_length", 0.1))
        if config.get("object", True):
            # Rendering can run between physics substeps, before observations
            # refresh the tensors. Fetch the current completed root poses here.
            self.gym.refresh_actor_root_state_tensor(self.sim)
            states = self.root_state_tensor[self.object_indices[env_id]].reshape(-1, 13).detach().cpu().numpy()
            # Root tensors may include the environment's grid offset. The fixed
            # hand anchor converts their positions to add_lines' env-local frame.
            root_to_env = (self.hand_base_position[env_id].detach().cpu().numpy()
                           - np.asarray(self.cfg["env"].get("handPosition", [0, 0, 0.30])))
            for state in states:
                vertices, colors = self._coordinate_axis_lines(state[:3] - root_to_env, state[3:7], length)
                self.gym.add_lines(self.viewer, env, len(vertices), vertices, colors)
        if config.get("world", True):
            if config.get("world_origin_mode", "env") == "global":
                origin = self.gym.get_env_origin(env)
                position = [-origin.x, -origin.y, -origin.z]
            else:
                position = config.get("world_position", [0.16, 0.0, 0.30])
            vertices, colors = self._coordinate_axis_lines(position, [0, 0, 0, 1], length, dashed=True)
            self.gym.add_lines(self.viewer, env, len(vertices), vertices, colors)

    def _acquire_tensors(self):
        self.root_state_tensor = gymtorch.wrap_tensor(self.gym.acquire_actor_root_state_tensor(self.sim))
        self.dof_state_tensor = gymtorch.wrap_tensor(self.gym.acquire_dof_state_tensor(self.sim))
        self.rigid_body_state_tensor = gymtorch.wrap_tensor(self.gym.acquire_rigid_body_state_tensor(self.sim))
        self.net_contact_force_tensor = gymtorch.wrap_tensor(self.gym.acquire_net_contact_force_tensor(self.sim))
        if self.dof_state_tensor.shape[0] != self.num_envs * self.num_actions:
            raise RuntimeError("Expected only Vision hand DOFs in every environment")
        self.dof_state = self.dof_state_tensor.view(self.num_envs, self.num_actions, 2)
        self.dof_pos, self.dof_vel = self.dof_state[..., 0], self.dof_state[..., 1]
        self._refresh_state()
        # Capture the simulator's coordinates rather than assuming whether the
        # tensor API includes each environment's grid origin.
        self.object_init_state = self.root_state_tensor[self.object_indices].clone()
        hand_roots = self.root_state_tensor[self.hand_indices]
        self.hand_base_position = hand_roots[:, :3].clone()
        self.hand_base_quat = hand_roots[:, 3:7].clone()
        self.hand_base_inverse_quat = quat_conjugate(self.hand_base_quat)
        self.object_reference_local = self._object_states_in_hand_frame(self.object_init_state)[..., :3].clone()
        self.axis_local = quat_apply(self.hand_base_inverse_quat, self.spin_axis)

    def _refresh_state(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

    def _collect_tactile(self):
        self.gym.refresh_net_contact_force_tensor(self.sim)
        forces = self.net_contact_force_tensor[self.tactile_body_indices]
        norms = torch.linalg.vector_norm(forces, dim=-1)
        stronger = norms > self.tactile_force_norm
        self.tactile_forces.copy_(torch.where(stronger.unsqueeze(-1), forces, self.tactile_forces))
        self.tactile_force_norm.copy_(torch.maximum(self.tactile_force_norm, norms))
        self.tactile_contacts.copy_((self.tactile_force_norm >= self.contact_threshold).float())

    def _update_tactile_colors(self):
        if self._tactile_visual_state is None:
            return
        contacts = self.tactile_contacts[list(self._visual_env_ids)].to(device="cpu", dtype=torch.bool).numpy()
        for row_id, pad_id in np.argwhere(contacts != self._tactile_visual_state):
            env_id = self._visual_env_ids[row_id]
            color = gymapi.Vec3(0, 1, 0) if contacts[row_id, pad_id] else gymapi.Vec3(1, 0, 0)
            self.gym.set_rigid_body_color(
                self.envs[env_id], self.hands[env_id], self.tactile_body_handles[env_id][pad_id],
                gymapi.MESH_VISUAL_AND_COLLISION, color)
        self._tactile_visual_state[:] = contacts

    def pre_physics_step(self, actions):
        reset_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if reset_ids.numel() > 0:
            self.reset_idx(reset_ids)
        self.actions.copy_(torch.clamp(actions.to(self.device), -1, 1))
        desired = self.prev_targets + self.action_scale * self.actions
        desired = torch.maximum(torch.minimum(desired, self.dof_upper_limits), self.dof_lower_limits)
        self.cur_targets.copy_(self.target_smoothing * desired + (1 - self.target_smoothing) * self.prev_targets)
        self.prev_targets.copy_(self.cur_targets)
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.cur_targets))
        self.tactile_forces.zero_()
        self.tactile_force_norm.zero_()
        self.tactile_contacts.zero_()
        self._physics_substep = 0

    def update_controller(self):
        # Called before each simulate().  The first sample belongs to the previous
        # control step (or episode), so collect only after a new physics step.
        if self._physics_substep > 0:
            self._collect_tactile()
        self._physics_substep += 1
        if getattr(self, "goal_pose_enabled", False):
            # update_controller is immediately followed by simulate(), before
            # another render can read the root buffer.
            self._goal_pose_roots_pending_reset = False

    def post_physics_step(self):
        self.progress_buf += 1
        self.randomize_buf += 1
        self.compute_observations()
        self.compute_reward()

    def step(self, actions):
        if self.dataset_collector is not None:
            self.dataset_collector.before_step()
        observations, rewards, dones, infos = super().step(actions)
        if self.six_face_enabled:
            # Task success/failure is terminal, including on the episode limit.
            self.timeout_buf.logical_and_(~self.six_face_terminal)
            infos["time_outs"] = self.timeout_buf.to(self.rl_device)
        if self.goal_orientation_enabled:
            self.timeout_buf.logical_and_(~self.goal_orientation_terminal)
            infos["time_outs"] = self.timeout_buf.to(self.rl_device)
        if self.hand_camera is not None:
            # Capture completed physics, including terminal frames, before reset.
            if self.camera_config.get("display", False) and not self.force_render:
                self.render()
            dataset_ids = (self.dataset_collector.requested_env_ids()
                           if self.dataset_collector is not None else ())
            frames = self.hand_camera.capture(dataset_env_ids=dataset_ids)
            if self.dataset_collector is not None:
                self.dataset_collector.record(frames)
        if getattr(self, "goal_pose_enabled", False):
            # Preserve the terminal result separately; the live panel must show
            # the new target and pose immediately after the automatic reset.
            self._record_goal_pose_terminal()
        if self.rotation_stall_enabled:
            # A stalled episode is a task termination, even near the time limit.
            infos["time_outs"] = infos["time_outs"] & ~self.rotation_stalled.to(self.rl_device)
        # PPO samples its next action directly from the returned observation;
        # it does not call reset_done() between steps. Return a fresh initial
        # observation for done environments while preserving terminal results.
        done_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if done_ids.numel() > 0:
            rewards, dones = rewards.clone(), dones.clone()
            infos = dict(infos)
            infos["time_outs"] = infos["time_outs"].clone()
            self.reset_idx(done_ids)
            self.compute_observations(update_history=False, capture_contacts=False, refresh_state=False)
            observations = self._pack_observations()
        if getattr(self, "goal_interactive_enabled", False):
            # Keep Tk responsive even when Viewer synchronization is toggled off.
            if self.goal_pose_panel is not None:
                self.goal_pose_panel.update(self._goal_pose_snapshot(refresh=False))
            if self._apply_goal_pose_commands():
                observations = self._pack_observations()
        return observations, rewards, dones, infos

    def _normalise_q(self, q):
        return 2 * (q - self.dof_lower_limits) / (self.dof_upper_limits - self.dof_lower_limits) - 1

    def compute_observations(self, update_history=True, capture_contacts=True, refresh_state=True):
        if refresh_state:
            self._refresh_state()
        if capture_contacts:
            # Include the last physics step as well as the intermediate steps.
            self._collect_tactile()
        self.object_state = self.root_state_tensor[self.object_indices]
        self.object_pos = self.object_state[..., :3]
        self.object_rot = self.object_state[..., 3:7]
        self.object_linvel = self.object_state[..., 7:10]
        self.object_angvel = self.object_state[..., 10:13]
        local_states = self._object_states_in_hand_frame(self.object_state)
        self.object_pos_local = local_states[..., :3]
        local_object = local_states.reshape(self.num_envs, self.object_state_dim)
        q, targets = self._normalise_q(self.dof_pos), self._normalise_q(self.cur_targets)
        frame = torch.cat((q, targets, self.tactile_contacts, self.axis_local), dim=-1)
        if update_history:
            self.obs_history[:, 1:] = self.obs_history[:, :-1].clone()
            self.obs_history[:, 0] = frame
        new_ids = self._history_needs_reset.nonzero(as_tuple=False).flatten()
        if new_ids.numel() > 0:
            self.obs_history[new_ids] = frame[new_ids].unsqueeze(1).expand(-1, self.frame_stack, -1)
            self._history_needs_reset[new_ids] = False
        observation = torch.cat((self.obs_history.flatten(1), local_object), dim=-1)
        if self.six_face_enabled:
            observation = torch.cat((observation, self.six_face_task.observation()), dim=-1)
        if self.goal_orientation_enabled:
            goal = self.goal_orientation_task.observation(local_states[:, :7], self.object_reference_local)
            observation = torch.cat((observation, goal), dim=-1)
        self.obs_buf.copy_(torch.nan_to_num(observation))
        # Forces are peak-per-pad vectors in the hand frame, with pad order fixed
        # by tactile_link_names.  The actor uses binary contact only.
        raw_tactile_local = quat_apply(
            self.hand_base_inverse_quat[:, None, :].expand(-1, self.num_tactile_sensors, -1).reshape(-1, 4),
            self.tactile_forces.reshape(-1, 3)).reshape(self.num_envs, -1)
        state = torch.cat((q, self.dof_vel, targets, self.actions, local_object,
                           self.axis_local, raw_tactile_local), dim=-1)
        if self.six_face_enabled:
            state = torch.cat((state, self.six_face_task.observation()), dim=-1)
        if self.goal_orientation_enabled:
            state = torch.cat((state, goal), dim=-1)
        self.states_buf.copy_(torch.nan_to_num(state))
        # Display the same completed control-step contact flags as the actor.
        # Do not update on pre_physics_step's temporary accumulator clear.
        self._update_tactile_colors()
        return self.obs_buf

    def compute_reward(self):
        if self.goal_orientation_enabled:
            return self._compute_goal_orientation_reward()
        if self.six_face_enabled:
            return self._compute_six_face_reward()
        if self.num_objects == 2:
            return self._compute_baoding_reward()
        # Episode dictionaries must describe only newly finished episodes.
        self.extras.pop("episode", None)
        env = self.cfg["env"]
        sampled_spin = torch.sum(self.object_angvel * self.spin_axis, dim=-1)
        pose_angle = None
        spin = sampled_spin
        if self.pose_rotation_reward:
            pose_angle = self.projected_rotation_delta(
                self.previous_object_quat, self.object_rot, self.spin_axis)
            # Update once, sharing this exact increment with reward and stall checks.
            self.previous_object_quat.copy_(self.object_rot)
            spin = pose_angle / self.rotation_control_dt
        spin_clipped = torch.clamp(spin, -float(env.get("maxSpinReward", 10)), float(env.get("maxSpinReward", 10)))
        position_error = torch.linalg.vector_norm(self.object_pos_local - self.object_reference_local, dim=-1)
        fingertip_positions = self.rigid_body_state_tensor[self.fingertip_body_indices, :3]
        fingertip_distance = torch.linalg.vector_norm(fingertip_positions - self.object_pos[:, None, :], dim=-1).mean(-1)
        contact_fraction = self.tactile_contacts.mean(-1)
        spin_reward = float(env.get("spinRewardScale", 1)) * spin_clipped
        position_penalty = float(env.get("positionPenaltyScale", 2)) * position_error
        if self.centered_rotation_reward:
            excess_distance = (position_error - self.position_tolerance).clamp_min(0)
            position_gate = torch.exp(-0.5 * (excess_distance / self.position_reward_falloff).square())
            # Only forward progress saturates and fades away from the palm target.
            # Reverse progress stays linear, so large backtracking cannot be hidden
            # by the positive speed limit or reduced by moving away from the palm.
            spin_reward = float(env.get("spinRewardScale", 1)) * (
                position_gate * spin.clamp(min=0, max=self.positive_spin_reward_limit)
                + spin.clamp(max=0))
            position_penalty = float(env.get("positionPenaltyScale", 2)) * (
                excess_distance / self.position_penalty_distance).square()
        reward = (spin_reward
                  + float(env.get("contactRewardScale", 0.2)) * contact_fraction
                  - position_penalty
                  - float(env.get("fingerDistancePenaltyScale", 0.1)) * fingertip_distance
                  - float(env.get("actionPenaltyScale", 0.002)) * self.actions.square().mean(-1)
                  - float(env.get("velocityPenaltyScale", 0.0001)) * self.dof_vel.square().mean(-1))
        local_height = (self.object_pos_local * self.palm_normal_local).sum(-1)
        finite = (torch.isfinite(self.object_state).all(-1) & torch.isfinite(self.dof_state).all(-1).all(-1)
                  & torch.isfinite(self.tactile_forces).all(-1).all(-1)
                  & torch.isfinite(self.tactile_force_norm).all(-1)
                  & torch.isfinite(fingertip_positions).all(-1).all(-1))
        dropped = ((local_height < float(env.get("dropHeightLocal", -0.02)))
                   | (position_error > float(env.get("maxObjectDistance", 0.18))))
        if self.pose_rotation_reward:
            # A terminal fall must not earn a positive rotation impulse.
            held_spin_reward = torch.where(finite & ~dropped, spin_reward, torch.zeros_like(spin_reward))
            reward = reward - spin_reward + held_spin_reward
            spin_reward = held_spin_reward
        reward = reward + float(env.get("fallPenalty", -15.0)) * dropped.float()
        self.rew_buf.copy_(torch.where(finite, torch.nan_to_num(reward), torch.zeros_like(reward)))
        self.reset_buf.copy_((dropped | ~finite | (self.progress_buf >= self.max_episode_length)).long())
        if self.rotation_stall_enabled:
            self._update_rotation_stall(pose_angle)
            self.rotation_stalled.logical_and_(finite & ~dropped)
            self.reset_buf.logical_or_(self.rotation_stalled)
            self.extras["rotation/stall_rate"] = self.rotation_stalled.float().mean()
        self.extras["tactile/contact_fraction"] = contact_fraction.mean()
        self.extras["tactile/contact_env_rate"] = (self.tactile_contacts.sum(-1) > 0).float().mean()
        self.extras["tactile/peak_force"] = torch.nan_to_num(self.tactile_force_norm).mean()
        self.extras["rotation/spin"] = torch.nan_to_num(spin).mean()
        self.extras["rotation/position_error"] = torch.nan_to_num(position_error).mean()
        self.extras["rotation/drop_rate"] = dropped.float().mean()
        self.extras["rotation/nonfinite_rate"] = (~finite).float().mean()
        if self.centered_rotation_reward:
            self.extras["rotation/position_reward_gate"] = torch.nan_to_num(position_gate).mean()
            self.extras["rotation/position_penalty"] = torch.nan_to_num(position_penalty).mean()
        if self.pose_rotation_reward:
            self.extras["rotation/sampled_spin"] = torch.nan_to_num(sampled_spin).mean()
            self._log_rotation_episodes(pose_angle, sampled_spin, spin_reward, finite, dropped)

    def _compute_six_face_reward(self):
        """Goal-conditioned face changes; old spin rewards are not added."""
        self.extras.pop("episode", None)
        env = self.cfg["env"]
        local = self._object_states_in_hand_frame(self.object_state)
        position_error = torch.linalg.vector_norm(local[:, :3] - self.object_reference_local, dim=-1)
        tips = self.rigid_body_state_tensor[self.fingertip_body_indices, :3]
        finite = (torch.isfinite(self.object_state).all(-1) & torch.isfinite(self.dof_state).all(-1).all(-1)
                  & torch.isfinite(self.tactile_forces).all(-1).all(-1)
                  & torch.isfinite(self.tactile_force_norm).all(-1) & torch.isfinite(tips).all(-1).all(-1))
        local_height = (local[:, :3] * self.palm_normal_local).sum(-1)
        dropped = ((local_height < float(env.get("dropHeightLocal", -0.02)))
                   | (position_error > float(env.get("maxObjectDistance", 0.18))))
        result = self.six_face_task.update(local[:, :7], local[:, 7:10], local[:, 10:13],
            self.six_face_camera_pose, position_error, finite & ~dropped)
        self.six_face_result = result
        excess = (position_error - self.six_face_config["position_tolerance"]).clamp_min(0)
        position_penalty = float(env.get("positionPenaltyScale", 0.2)) * (
            excess / self.six_face_position_distance).square()
        tip_distance = torch.linalg.vector_norm(tips - self.object_pos[:, None, :], dim=-1).mean(-1)
        reward = (result["reward"] - position_penalty
                  - float(env.get("fingerDistancePenaltyScale", 0.1)) * tip_distance
                  - float(env.get("actionPenaltyScale", 0.002)) * self.actions.square().mean(-1)
                  - float(env.get("velocityPenaltyScale", 0.0001)) * self.dof_vel.square().mean(-1)
                  + float(env.get("fallPenalty", -15.0)) * dropped.float())
        self.rew_buf.copy_(torch.where(finite, torch.nan_to_num(reward), torch.zeros_like(reward)))
        self.six_face_terminal.copy_(dropped | ~finite | result["stalled"] |
                                     result["goal_timeout"] | result["terminal_success"])
        self.reset_buf.copy_((self.six_face_terminal | (self.progress_buf >= self.max_episode_length)).long())
        # compute_observations ran before reward; publish any newly selected goal
        # now, without shifting the physical observation history a second time.
        goal = self.six_face_task.observation()
        self.obs_buf[:, self.obs_slices["six_face_goal"]] = goal
        self.states_buf[:, self.state_slices["six_face_goal"]] = goal
        self.extras.update(result["metrics"])
        for name in ("progress_reward", "hold_reward", "face_bonus", "completion_bonus", "timeout_penalty"):
            self.extras["six_face/" + name] = result[name].mean()
        self.extras["six_face/position_error_m"] = torch.nan_to_num(position_error).mean()
        self.extras["six_face/position_penalty"] = torch.nan_to_num(position_penalty).mean()
        self.extras["six_face/drop_rate"] = dropped.float().mean()
        self.extras["six_face/nonfinite_rate"] = (~finite).float().mean()
        self.extras["tactile/contact_fraction"] = self.tactile_contacts.mean()
        done = self.reset_buf.bool()
        if done.any():
            cycles = self.six_face_task.cycles_completed[done].float()
            faces = self.six_face_task.covered[done].float().sum(-1)
            if self.six_face_task.repeat_cycles:
                faces = faces + 6 * cycles
            self.extras["episode"] = {
                "six_face/completed_faces": faces.mean(),
                "six_face/completed_cycles": cycles.mean(),
                "six_face/success_rate": (cycles > 0).float().mean(),
                "six_face/drop_rate": dropped[done].float().mean(),
            }

    def _compute_goal_orientation_reward(self):
        """Fixed quaternion target with position/speed-gated continuous hold."""
        self.extras.pop("episode", None)
        env = self.cfg["env"]
        task = self.goal_orientation_task
        local = self._object_states_in_hand_frame(self.object_state)
        position_error = torch.linalg.vector_norm(local[:, :3] - self.object_reference_local, dim=-1)
        tips = self.rigid_body_state_tensor[self.fingertip_body_indices, :3]
        finite = (torch.isfinite(self.object_state).all(-1) & torch.isfinite(self.dof_state).all(-1).all(-1)
                  & (local[:, 3:7].abs().amax(-1) > 1e-8)
                  & torch.isfinite(self.tactile_forces).all(-1).all(-1)
                  & torch.isfinite(self.tactile_force_norm).all(-1) & torch.isfinite(tips).all(-1).all(-1))
        local_height = (local[:, :3] * self.palm_normal_local).sum(-1)
        dropped = ((local_height < float(env.get("dropHeightLocal", -0.02)))
                   | (position_error > float(env.get("maxObjectDistance", 0.18))))
        result = task.update(local[:, :7], local[:, 7:10], local[:, 10:13], position_error, finite & ~dropped)
        self.goal_orientation_result = result
        excess = (position_error - task.position_tolerance).clamp_min(0)
        position_penalty = float(env.get("positionPenaltyScale", 0.2)) * (
            excess / self.goal_orientation_position_distance).square()
        tip_distance = torch.linalg.vector_norm(tips - self.object_pos[:, None, :], dim=-1).mean(-1)
        reward = (result["reward"] - position_penalty
                  - float(env.get("fingerDistancePenaltyScale", 0.1)) * tip_distance
                  - float(env.get("actionPenaltyScale", 0.002)) * self.actions.square().mean(-1)
                  - float(env.get("velocityPenaltyScale", 0.0001)) * self.dof_vel.square().mean(-1)
                  + float(env.get("fallPenalty", -15.0)) * dropped.float())
        self.rew_buf.copy_(torch.where(finite, torch.nan_to_num(reward), torch.zeros_like(reward)))
        if getattr(self, "goal_interactive_enabled", False):
            # Target completion/timeout is a goal outcome, not a physical reset.
            # Replay can hold or switch goals indefinitely; unsafe states still reset.
            self.goal_orientation_terminal.copy_(dropped | ~finite)
            self.reset_buf.copy_(self.goal_orientation_terminal.long())
            for env_id in result["achieved"].nonzero(as_tuple=False).flatten().tolist():
                self._goal_success_records[env_id] = dict(
                    rotation_error_deg=float(torch.rad2deg(result["target_error"][env_id])),
                    position_error_mm=float(position_error[env_id]) * 1000.,
                    age_seconds=float(task.goal_age[env_id]) * self.rotation_control_dt)
        else:
            self.goal_orientation_terminal.copy_(dropped | ~finite | result["goal_timeout"] | result["terminal_success"])
            self.reset_buf.copy_((self.goal_orientation_terminal | (self.progress_buf >= self.max_episode_length)).long())
        # Physical observations already describe this step. Refresh only the
        # task state changed by reward accounting, without shifting history.
        goal = task.observation(local[:, :7], self.object_reference_local)
        self.obs_buf[:, self.obs_slices["orientation_goal"]] = goal
        self.states_buf[:, self.state_slices["orientation_goal"]] = goal
        self.extras.update(result["metrics"])
        for name in ("progress_reward", "hold_reward", "success_bonus", "timeout_penalty"):
            self.extras["goal_orientation/" + name] = result[name].mean()
        self.extras["goal_orientation/position_error_m"] = torch.nan_to_num(position_error).mean()
        self.extras["goal_orientation/position_penalty"] = torch.nan_to_num(position_penalty).mean()
        self.extras["goal_orientation/drop_rate"] = dropped.float().mean()
        self.extras["goal_orientation/nonfinite_rate"] = (~finite).float().mean()
        self.extras["tactile/contact_fraction"] = self.tactile_contacts.mean()
        done = self.reset_buf.bool()
        if done.any():
            self.extras["episode"] = {
                "goal_orientation/success_rate": task.success[done].float().mean(),
                "goal_orientation/final_error_deg": torch.rad2deg(result["target_error"][done]).mean(),
                "goal_orientation/initial_error_deg": torch.rad2deg(task.initial_error[done]).mean(),
                "goal_orientation/position_error_m": torch.nan_to_num(position_error[done]).mean(),
                "goal_orientation/duration_seconds": (task.goal_age[done].float() * self.rotation_control_dt).mean(),
                "goal_orientation/drop_rate": dropped[done].float().mean(),
                "goal_orientation/timeout_rate": result["goal_timeout"][done].float().mean(),
            }

    @staticmethod
    def projected_rotation_delta(previous, current, axis):
        """Shortest signed quaternion increment projected onto a fixed world axis."""
        delta = quat_mul(current, quat_conjugate(previous))
        delta = delta / torch.clamp(torch.linalg.vector_norm(delta, dim=-1, keepdim=True), min=1e-8)
        # q and -q describe the same pose; use the shortest incremental turn.
        delta = torch.where(delta[:, 3:4] < 0, -delta, delta)
        vector_norm = torch.linalg.vector_norm(delta[:, :3], dim=-1)
        angle = 2 * torch.atan2(vector_norm, delta[:, 3])
        projected = angle * (delta[:, :3] * axis).sum(-1) / vector_norm.clamp_min(1e-8)
        return torch.nan_to_num(projected, nan=0.0, posinf=0.0, neginf=0.0)

    def _update_rotation_stall(self, projected_angle=None):
        """Detect negligible net rotation over a full window, after reset grace.

        Use actual orientation increments rather than sampled angular velocity.
        Signed increments cancel back-and-forth jitter. Legacy presets accept
        either direction; forward-only presets require positive net progress.
        """
        if projected_angle is None:
            projected_angle = self.projected_rotation_delta(
                self.previous_object_quat, self.object_rot, self.spin_axis)
            self.previous_object_quat.copy_(self.object_rot)
        self.rotation_step_angles[self.rotation_window_index].copy_(projected_angle)
        self.rotation_window_index = (self.rotation_window_index + 1) % self.rotation_stall_steps
        net_angle = self.rotation_step_angles.sum(0)
        ready = self.progress_buf >= self.rotation_stall_grace_steps + self.rotation_stall_steps
        progress = net_angle if self.rotation_stall_forward_only else net_angle.abs()
        self.rotation_stalled.copy_(ready & (progress < self.rotation_stall_min_angle))
        self.extras["rotation/window_angle_deg"] = net_angle.abs().mean() * (180.0 / math.pi)
        if self.rotation_stall_forward_only:
            self.extras["rotation/window_signed_angle_deg"] = net_angle.mean() * (180.0 / math.pi)

    def _log_rotation_episodes(self, angle, sampled_spin, spin_reward, finite, dropped):
        """Log whole completed episodes, independently of last-step direct metrics.

        Angles are unclipped projected pose increments, not certified full
        fixed-axis revolutions. Invalid/fallen terminal motion is excluded.
        """
        valid = finite & ~dropped
        sums = self.rotation_episode_sums
        sums["angle"].add_(torch.where(valid, angle, torch.zeros_like(angle)))
        sums["sampled_spin"].add_(torch.where(valid, sampled_spin, torch.zeros_like(sampled_spin)))
        sums["spin_reward"].add_(spin_reward)
        sums["reward"].add_(self.rew_buf)
        sums["reverse_steps"].add_((valid & (angle < -1e-6)).float())
        done_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if done_ids.numel() == 0:
            return
        steps = self.progress_buf[done_ids].clamp_min(1).float()
        duration = steps * self.rotation_control_dt
        stalled = (self.rotation_stalled[done_ids] if self.rotation_stall_enabled
                   else torch.zeros_like(done_ids, dtype=torch.bool))
        fell = finite[done_ids] & dropped[done_ids]
        invalid = ~finite[done_ids]
        timed_out = ~invalid & ~fell & ~stalled
        # Advanced indexing creates snapshots that survive reset_idx in step().
        self.extras["episode"] = {
            "rotation/net_angle_deg": sums["angle"][done_ids] * (180.0 / math.pi),
            "rotation/mean_actual_spin": sums["angle"][done_ids] / duration,
            "rotation/mean_sampled_spin": sums["sampled_spin"][done_ids] / steps,
            "rotation/reverse_step_fraction": sums["reverse_steps"][done_ids] / steps,
            "rotation/spin_return": sums["spin_reward"][done_ids],
            "rotation/return": sums["reward"][done_ids],
            "rotation/duration_seconds": duration,
            "rotation/stall_termination_rate": stalled.float(),
            "rotation/drop_termination_rate": fell.float(),
            "rotation/nonfinite_termination_rate": invalid.float(),
            "rotation/timeout_termination_rate": timed_out.float(),
        }

    @staticmethod
    def orbit_delta(previous, current, axis):
        """Signed angle between projected centre-to-centre vectors, in radians.

        A positive increment follows the right-hand rule about ``axis``.  Using
        centre differences removes common translation; sphere orientations and
        individual angular velocities do not enter this calculation.  A
        degenerate projection or a nonfinite input produces a zero increment.
        """
        epsilon = 1e-8
        axis_norm = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
        unit_axis = axis / torch.clamp(axis_norm, min=epsilon)
        old = previous - (previous * unit_axis).sum(-1, keepdim=True) * unit_axis
        new = current - (current * unit_axis).sum(-1, keepdim=True) * unit_axis
        sine = (torch.cross(old, new, dim=-1) * unit_axis).sum(-1)
        cosine = (old * new).sum(-1)
        angle = torch.atan2(sine, cosine)
        valid = ((axis_norm.squeeze(-1) > epsilon)
                 & (torch.linalg.vector_norm(old, dim=-1) > epsilon)
                 & (torch.linalg.vector_norm(new, dim=-1) > epsilon)
                 & torch.isfinite(previous).all(-1) & torch.isfinite(current).all(-1)
                 & torch.isfinite(axis).all(-1))
        return torch.where(valid, angle, torch.zeros_like(angle))

    def _compute_baoding_reward(self):
        env = self.cfg["env"]
        ball_vector = self.object_pos[:, 1] - self.object_pos[:, 0]
        angle = self.orbit_delta(self.previous_ball_vector, ball_vector, self.spin_axis)
        # Use the actual decision interval, rather than the old task's fixed
        # theta*20 multiplier.  Preserve the sign so backtracking is penalised.
        control_dt = max(float(self.dt) * self.control_freq_inv, 1e-8)
        orbital_speed = angle / control_dt
        self.previous_ball_vector.copy_(ball_vector)

        centroid_local = self.object_pos_local.mean(1)
        initial_centroid = self.object_reference_local.mean(1)
        centroid_error = torch.linalg.vector_norm(centroid_local - initial_centroid, dim=-1)
        centroid_velocity = self.object_linvel.mean(1)
        centroid_speed = torch.linalg.vector_norm(centroid_velocity, dim=-1)
        separation = torch.linalg.vector_norm(ball_vector, dim=-1)
        projected_vector = ball_vector - (ball_vector * self.spin_axis).sum(-1, keepdim=True) * self.spin_axis
        projected_separation = torch.linalg.vector_norm(projected_vector, dim=-1)
        local_height = (self.object_pos_local * self.palm_normal_local).sum(-1)
        # Distance to the fixed initial pair centre permits the balls to exchange
        # places; comparing each ball to its own start position would oppose it.
        ball_distance = torch.linalg.vector_norm(self.object_pos_local - initial_centroid[:, None, :], dim=-1)
        radius = float(env.get("ballRadius", 0.022)) * float(env.get("objectScale", 1.0))
        minimum_separation = float(env.get("minBallSeparation", 1.8 * radius))
        maximum_separation = float(env.get("maxBallSeparation", 0.10))
        maximum_distance = float(env.get("maxObjectDistance", 0.18))
        finite = (torch.isfinite(self.object_state).all(-1).all(-1)
                  & torch.isfinite(self.dof_state).all(-1).all(-1)
                  & torch.isfinite(self.tactile_forces).all(-1).all(-1)
                  & torch.isfinite(self.tactile_force_norm).all(-1))
        fingertip_positions = self.rigid_body_state_tensor[self.fingertip_body_indices, :3]
        finite = finite & torch.isfinite(fingertip_positions).all(-1).all(-1)
        dropped = ((local_height < float(env.get("dropHeightLocal", -0.02))).any(-1)
                   | (ball_distance > maximum_distance).any(-1)
                   | (separation < minimum_separation) | (separation > maximum_separation))
        held = (finite & ~dropped
                & (local_height >= float(env.get("minBallHeightLocal", 0.0))).all(-1)
                & (projected_separation >= 0.5 * minimum_separation))
        # Both signed directions remain in the reward.  No abs(), positive-only
        # clipping, ball quaternion or individual angular-speed reward is used.
        rewarded_speed = torch.where(held, orbital_speed, torch.zeros_like(orbital_speed))
        self.orbit_angle_accumulator.add_(torch.where(held, angle, torch.zeros_like(angle)))
        contact_fraction = self.tactile_contacts.mean(-1)
        tip_to_ball = torch.linalg.vector_norm(
            fingertip_positions[:, :, None, :] - self.object_pos[:, None, :, :], dim=-1)
        fingertip_distance = tip_to_ball.min(-1).values.mean(-1)
        tilt = (ball_vector * self.spin_axis).sum(-1).abs() / torch.clamp(separation, min=1e-8)
        reward = (float(env.get("spinRewardScale", 1.0)) * rewarded_speed
                  + float(env.get("contactRewardScale", 0.2)) * contact_fraction
                  - float(env.get("positionPenaltyScale", 2.0)) * centroid_error
                  - float(env.get("centroidVelocityPenaltyScale", 0.1)) * centroid_speed
                  - float(env.get("orbitTiltPenaltyScale", 0.1)) * tilt
                  - float(env.get("fingerDistancePenaltyScale", 0.1)) * fingertip_distance
                  - float(env.get("actionPenaltyScale", 0.002)) * self.actions.square().mean(-1)
                  - float(env.get("velocityPenaltyScale", 0.0001)) * self.dof_vel.square().mean(-1)
                  + float(env.get("fallPenalty", -15.0)) * dropped.float())
        self.rew_buf.copy_(torch.where(finite, torch.nan_to_num(reward), torch.zeros_like(reward)))
        self.reset_buf.copy_((dropped | ~finite | (self.progress_buf >= self.max_episode_length)).long())
        self.extras["tactile/contact_fraction"] = contact_fraction.mean()
        self.extras["tactile/contact_env_rate"] = (self.tactile_contacts.sum(-1) > 0).float().mean()
        self.extras["tactile/peak_force"] = torch.nan_to_num(self.tactile_force_norm).mean()
        self.extras["rotation/spin"] = torch.nan_to_num(rewarded_speed).mean()
        self.extras["rotation/position_error"] = torch.nan_to_num(centroid_error).mean()
        self.extras["rotation/drop_rate"] = dropped.float().mean()
        self.extras["rotation/nonfinite_rate"] = (~finite).float().mean()
        self.extras["baoding/orbit_delta"] = torch.nan_to_num(angle).mean()
        self.extras["baoding/orbit_turns"] = torch.nan_to_num(self.orbit_angle_accumulator).mean() / (2 * math.pi)
        self.extras["baoding/separation"] = torch.nan_to_num(separation).mean()
        self.extras["baoding/centroid_speed"] = torch.nan_to_num(centroid_speed).mean()
        self.extras["baoding/held_rate"] = held.float().mean()

    def _init_grasp_resets(self):
        """Load verified static hand/object pairs; retain the nominal hold centre."""
        self.grasp_reset_bank = None
        self.grasp_reset_metadata = None
        self.grasp_reset_ids = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        options = self.cfg["env"].get("graspReset", {})
        mode = options.get("mode", "original")
        if mode not in ("original", "bank"):
            raise ValueError("graspReset.mode must be original or bank")
        self.grasp_reset_probability = float(options.get("probability", 0.3))
        if not math.isfinite(self.grasp_reset_probability) or not 0 <= self.grasp_reset_probability <= 1:
            raise ValueError("graspReset.probability must be in [0,1]")
        if mode == "original":
            return
        if self.num_objects != 1 or not (self.six_face_enabled or self.goal_orientation_enabled):
            raise ValueError("Grasp bank resets require a single-object face or orientation goal task")
        from isaacgymenvs.utils.grasp_state_bank import load_grasp_bank
        path = self._asset_path(options.get("path", ""))
        object_urdf = self.object_asset_root / ("urdf/objects/" + self.used_training_objects[0] + ".urdf")
        mesh_name = ET.parse(str(object_urdf)).find(".//visual/geometry/mesh").get("filename")
        arrays, metadata = load_grasp_bank(
            path, expected_joint_names=self.dof_names,
            expected_object_name=self.used_training_objects[0],
            expected_mesh_sha256=hashlib.sha256((object_urdf.parent / mesh_name).read_bytes()).hexdigest(),
            expected_physics={key: self.cfg["env"][key] for key in
                ("objectMass", "friction", "stiffness", "damping", "objectAngularDamping")},
            expected_object_scale=float(self.cfg["env"].get("objectScale", 1.0)),
            expected_hand_urdf_sha256=hashlib.sha256(
                (self.hand_asset_root / self.hand_asset_file).read_bytes()).hexdigest())
        self.grasp_reset_bank = {key: torch.as_tensor(arrays[key], device=self.device,
                                 dtype=torch.float32) for key in ("q", "targets", "pose_hand")}
        bank = self.grasp_reset_bank
        for key in ("q", "targets"):
            if ((bank[key] < self.dof_lower_limits - 1e-5) |
                    (bank[key] > self.dof_upper_limits + 1e-5)).any():
                raise ValueError("Grasp bank {} exceeds joint limits".format(key))
        centre = self.object_reference_local[0]
        if not np.allclose(metadata["reference_center_hand"], self.cfg["env"]["objectPositionLocal"], atol=1e-6, rtol=0):
            raise ValueError("Grasp bank nominal centre differs from this task")
        radius = float(metadata["validation"]["max_center_distance_m"])
        if (torch.linalg.vector_norm(bank["pose_hand"][:, :3] - centre, dim=-1) > radius + 1e-5).any():
            raise ValueError("Grasp bank does not match this task's nominal object centre")
        self.grasp_reset_metadata = dict(metadata, bank_path=str(path),
            bank_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print("Grasp resets: {} verified states, probability {:.2f}".format(len(arrays["q"]),
                                                                         self.grasp_reset_probability))

    def _reset_root_actor_ids(self, env_ids):
        """Actors whose root states are reset together in one GPU setter."""
        return self.object_indices[env_ids].to(dtype=torch.int32).flatten()

    def reset_idx(self, env_ids, grasp_indices=None):
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        cfg = self.cfg["env"]
        count = env_ids.numel()
        noise = float(cfg.get("resetDofPositionNoise", 0.03))
        q = self.default_dof_pos + noise * (2 * torch.rand((count, self.num_actions), device=self.device) - 1)
        q = torch.maximum(torch.minimum(q, self.dof_upper_limits), self.dof_lower_limits)
        self.dof_pos[env_ids] = q
        self.dof_vel[env_ids] = 0
        self.prev_targets[env_ids] = q
        self.cur_targets[env_ids] = q
        self.actions[env_ids] = 0
        object_states = self.object_init_state[env_ids].clone()
        # Every episode starts at rest, regardless of the imported GPU snapshot.
        object_states[..., 7:13] = 0
        position_noise = float(cfg.get("objectPositionNoise", 0.002))
        offset_local = position_noise * (2 * torch.rand((count, 3), device=self.device) - 1)
        offset_world = quat_apply(self.hand_base_quat[env_ids], offset_local)
        if self.num_objects > 1:
            # A shared translation preserves the separation between the balls.
            offset_world = offset_world[:, None, :]
        object_states[..., :3] += offset_world
        # During construction VecTask may reset before bank buffers exist.
        bank = getattr(self, "grasp_reset_bank", None)
        if hasattr(self, "grasp_reset_ids"):
            self.grasp_reset_ids[env_ids] = -1
        if grasp_indices is not None and bank is None:
            raise ValueError("Explicit grasp indices require a loaded bank")
        if bank is not None and (grasp_indices is not None or self.grasp_reset_probability > 0):
            if grasp_indices is None:
                selected = torch.rand(count, device=self.device) < self.grasp_reset_probability
                indices = torch.randint(len(bank["q"]), (count,), device=self.device)
            else:
                indices = torch.as_tensor(grasp_indices, dtype=torch.long, device=self.device)
                if indices.shape != env_ids.shape or (indices < 0).any() or (indices >= len(bank["q"])).any():
                    raise ValueError("Invalid explicit grasp indices")
                selected = torch.ones(count, dtype=torch.bool, device=self.device)
            chosen_envs, chosen = env_ids[selected], indices[selected]
            pose = bank["pose_hand"][chosen]
            self.dof_pos[chosen_envs] = bank["q"][chosen]
            self.prev_targets[chosen_envs] = bank["targets"][chosen]
            self.cur_targets[chosen_envs] = bank["targets"][chosen]
            object_states[selected, :3] = (self.hand_base_position[chosen_envs] +
                quat_apply(self.hand_base_quat[chosen_envs], pose[:, :3]))
            object_states[selected, 3:7] = quat_mul(self.hand_base_quat[chosen_envs], pose[:, 3:7])
            self.grasp_reset_ids[chosen_envs] = chosen
        self.root_state_tensor[self.object_indices[env_ids]] = object_states
        if getattr(self, "goal_pose_enabled", False):
            self._goal_pose_roots_pending_reset = True
        if self.six_face_task is not None:
            local = self._object_states_in_hand_frame(self.root_state_tensor[self.object_indices])
            self.six_face_task.reset(env_ids, local[:, :7], self.six_face_camera_pose)
            self.six_face_terminal[env_ids] = False
        if getattr(self, "goal_orientation_task", None) is not None:
            local = self._object_states_in_hand_frame(self.root_state_tensor[self.object_indices])
            self.goal_orientation_task.reset(env_ids, local[:, :7])
            self.goal_orientation_terminal[env_ids] = False
        if self.num_objects == 2:
            self.previous_ball_vector[env_ids] = object_states[:, 1, :3] - object_states[:, 0, :3]
            self.orbit_angle_accumulator[env_ids] = 0
        if self.rotation_stall_enabled or self.pose_rotation_reward:
            self.previous_object_quat[env_ids] = object_states[:, 3:7]
        if self.pose_rotation_reward:
            for total in self.rotation_episode_sums.values():
                total[env_ids] = 0
        if self.rotation_stall_enabled:
            self.rotation_step_angles[:, env_ids] = 0
            self.rotation_stalled[env_ids] = False
        root_ids = self._reset_root_actor_ids(env_ids)
        hand_ids = self.hand_indices[env_ids].to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.root_state_tensor),
                                                    gymtorch.unwrap_tensor(root_ids), root_ids.numel())
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_state_tensor),
                                             gymtorch.unwrap_tensor(hand_ids), hand_ids.numel())
        self.gym.set_dof_position_target_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.cur_targets),
                                                       gymtorch.unwrap_tensor(hand_ids), hand_ids.numel())
        self.tactile_forces[env_ids] = 0
        self.tactile_force_norm[env_ids] = 0
        self.tactile_contacts[env_ids] = 0
        self.obs_history[env_ids] = 0
        self._history_needs_reset[env_ids] = True
        self.progress_buf[env_ids] = 0
        self.randomize_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self.timeout_buf[env_ids] = 0
        if getattr(self, "goal_interactive_enabled", False):
            for env_id in env_ids.tolist():
                self._goal_interactive_generation[env_id] = self._goal_interactive_generation.get(env_id, 0) + 1
                self._goal_target_indices[env_id] = self._goal_target_indices.get(env_id, 0) + 1
                self._goal_success_records.pop(env_id, None)
        if self.dataset_collector is not None:
            self.dataset_collector.on_reset(env_ids)

    def _pack_observations(self):
        self.obs_dict["obs"] = torch.clamp(self.obs_buf, -self.clip_obs, self.clip_obs).to(self.rl_device)
        self.obs_dict["states"] = self.get_state()
        return self.obs_dict

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        # GPU setters do not make a refresh valid until a simulation step.  Use
        # the root/DOF cache just written by reset_idx, without advancing others.
        self.compute_observations(update_history=False, capture_contacts=False, refresh_state=False)
        return self._pack_observations()

    def reset_done(self):
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if env_ids.numel() > 0:
            self.reset_idx(env_ids)
            self.compute_observations(update_history=False, capture_contacts=False, refresh_state=False)
        return self._pack_observations(), env_ids

    def get_number_of_agents(self):
        return 1

    def get_internal_info(self, key):
        if key == "obj":
            return self.object_class_indices
        if key == "tactile":
            return self.tactile_forces
        raise KeyError(key)

    def get_internal_state(self):
        # Match the original teacher's object-orientation inspection interface.
        return self.object_rot.clone()

    def get_object_visual_state(self, env_id):
        """Describe a textured object's current pose without changing the policy.

        The fixed face/UV definition is in object_texture_metadata. Pose labels
        use metres and xyzw quaternions; objectScale scales the manifest's mesh.
        Call before auto-reset when associating a terminal camera frame.
        """
        if self.object_texture_metadata is None or self.num_objects != 1:
            return None
        env_id = int(env_id)
        if not 0 <= env_id < self.num_envs:
            raise ValueError("env_id must refer to an existing environment")
        name = self.used_training_objects[int(self.object_class_indices[env_id, 0].item())]
        if name != self.object_texture_metadata["object_name"]:
            return None
        state = self.root_state_tensor[self.object_indices[env_id]]
        inverse = self.hand_base_inverse_quat[env_id:env_id + 1]
        local_position = quat_apply(
            inverse, (state[:3] - self.hand_base_position[env_id]).unsqueeze(0))[0]
        local_rotation = quat_mul(inverse, state[3:7].unsqueeze(0))[0]
        origin = self.gym.get_env_origin(self.envs[env_id])
        return dict(
            object_name=name,
            object_scale=float(self.cfg["env"].get("objectScale", 1.0)),
            texture_id=self.object_texture_metadata["texture_id"],
            pose_sim=state[:7].detach().cpu().tolist(),
            pose_hand=torch.cat((local_position, local_rotation)).detach().cpu().tolist(),
            hand_pose_sim=torch.cat((self.hand_base_position[env_id],
                                     self.hand_base_quat[env_id])).detach().cpu().tolist(),
            env_origin_world=[float(origin.x), float(origin.y), float(origin.z)],
            pose_layout="position_xyz_m,quaternion_xyzw",
            pose_sim_frame="Isaac Gym actor root-state tensor coordinates",
            pose_hand_frame="hand base")

    def close(self):
        monitor = getattr(self, "hand_camera", None)
        try:
            try:
                collector = getattr(self, "dataset_collector", None)
                if collector is not None:
                    collector.close()
            finally:
                try:
                    panel = getattr(self, "goal_pose_panel", None)
                    if panel is not None:
                        panel.close()
                finally:
                    if monitor is not None:
                        monitor.close()
        finally:
            self.hand_camera = None
            try:
                if getattr(self, "viewer", None) is not None:
                    self.gym.destroy_viewer(self.viewer)
                    self.viewer = None
            finally:
                try:
                    if getattr(self, "sim", None) is not None:
                        self.gym.destroy_sim(self.sim)
                        self.sim = None
                        self.object_texture = None
                finally:
                    if getattr(self, "virtual_display", None) is not None:
                        self.virtual_display.stop()
                        self.virtual_display = None
