"""Fixed-goal SO(3) reorientation rewards, independent of Isaac Gym.

All poses, velocities and target quaternions are expressed in hand BASE.
Quaternions use xyzw and rotate object coordinates into BASE coordinates.
Targets stay fixed until reset or an explicit replay retarget. Camera
images are neither required nor read by this privileged-state teacher task.
"""

import math
from numbers import Integral

import torch


def quaternion_multiply(a, b):
    """Hamilton product of xyzw quaternions, applying b before a."""
    av, bv = a[..., :3], b[..., :3]
    return torch.cat((a[..., 3:] * bv + b[..., 3:] * av + torch.cross(av, bv, dim=-1),
                      a[..., 3:] * b[..., 3:] - (av * bv).sum(dim=-1, keepdim=True)), dim=-1)


def normalized_quaternion(value):
    """Return finite unit quaternions; invalid/zero inputs become identity.

    Callers still reject invalid state for rewards.  Scaling first avoids
    overflow when finite but unusually large quaternions are encountered.
    """
    clean = torch.where(torch.isfinite(value), value, torch.zeros_like(value))
    scale = clean.abs().amax(dim=-1, keepdim=True)
    scaled = clean / scale.clamp_min(1e-12)
    normalized = scaled / torch.linalg.vector_norm(scaled, dim=-1, keepdim=True).clamp_min(1e-12)
    identity = torch.zeros_like(value)
    identity[..., 3] = 1
    return torch.where(scale > 1e-8, normalized, identity)


def canonical_quaternion(value):
    """Choose a sign consistently, including exact half turns with w == 0."""
    value = normalized_quaternion(value)
    largest = value.gather(-1, value.abs().argmax(dim=-1, keepdim=True))
    flip = (value[..., 3:] < 0) | ((value[..., 3:] == 0) & (largest < 0))
    return torch.where(flip, -value, value)


def relative_quaternion(target, current):
    """BASE-frame correction, such that correction * current == target."""
    current = normalized_quaternion(current)
    inverse = torch.cat((-current[..., :3], current[..., 3:]), dim=-1)
    return canonical_quaternion(quaternion_multiply(normalized_quaternion(target), inverse))


def quaternion_distance(target, current):
    """SO(3) geodesic angle in radians, stable at identity and half turns."""
    relative = relative_quaternion(target, current)
    return 2 * torch.atan2(torch.linalg.vector_norm(relative[..., :3], dim=-1),
                           relative[..., 3].abs())


class GoalOrientationTask:
    """Reach a fixed orientation, then hold it while centred and nearly still.

    Random goals use Haar measure on SO(3), conditioned on an angular shell
    around the episode's initial orientation.  The shell grows with PPO epoch
    when curriculum is enabled.  A private RNG leaves the global training RNG
    unchanged.  Reproducibility assumes the same reset order and environment
    count, not an identical schedule across different parallelism settings.

    observation() appends 14 values: target quaternion (4), BASE-frame relative
    quaternion (4), reference-minus-current position (3), continuous hold ratio
    (1), target age ratio (1), and the success latch (1).
    """

    OBSERVATION_DIM = 14
    observation_size = OBSERVATION_DIM

    def __init__(self, config, num_envs, device, dt):
        if isinstance(num_envs, bool) or not isinstance(num_envs, Integral) or num_envs <= 0:
            raise ValueError("GoalOrientationTask requires a positive integer num_envs")
        if not math.isfinite(float(dt)) or dt <= 0:
            raise ValueError("GoalOrientationTask requires finite positive dt")
        self.num_envs, self.device, self.dt = int(num_envs), torch.device(device), float(dt)

        def number(name, default, minimum=0.0, strict=False):
            value = float(config.get(name, default))
            if not math.isfinite(value) or value < minimum or (strict and value == minimum):
                raise ValueError("goalOrientation.{} is outside its finite allowed range".format(name))
            return value

        self.target_mode = config.get("target_mode", "random")
        if self.target_mode not in ("random", "fixed"):
            raise ValueError("goalOrientation.target_mode must be random or fixed")
        self.min_angle_deg = number("min_angle_deg", 15.0)
        self.max_angle_deg = number("max_angle_deg", 180.0, strict=True)
        if self.min_angle_deg > self.max_angle_deg or self.max_angle_deg > 180:
            raise ValueError("Goal angle bounds must satisfy 0 <= min <= max <= 180 degrees")
        tolerance = number("rotation_tolerance_deg", 10.0, strict=True)
        if tolerance >= 180:
            raise ValueError("Rotation tolerance must be less than 180 degrees")
        self.rotation_tolerance = math.radians(tolerance)
        self.position_tolerance = number("position_tolerance", 0.015, strict=True)
        self.max_linear_speed = number("max_linear_speed", 0.03, strict=True)
        self.max_angular_speed = number("max_angular_speed", 0.4, strict=True)
        self.hold_required = max(1, math.ceil(number("hold_seconds", 0.5) / self.dt))
        self.timeout_steps = max(1, math.ceil(number("target_timeout_seconds", 20.0, strict=True) / self.dt))
        if self.hold_required > self.timeout_steps:
            raise ValueError("Goal hold duration exceeds the target timeout")
        self.terminal_on_success = bool(config.get("terminal_on_success", True))
        self.progress_scale = number("progress_scale", 4.0)
        self.hold_scale = number("hold_reward", 0.05)
        self.success_scale = number("success_bonus", 10.0)
        self.step_penalty = number("step_penalty", 0.01)
        self.timeout_scale = float(config.get("timeout_penalty", -2.0))
        if not math.isfinite(self.timeout_scale) or self.timeout_scale > 0:
            raise ValueError("goalOrientation.timeout_penalty must be finite and nonpositive")

        self.curriculum_enabled = bool(config.get("curriculum_enabled", True))
        epochs = list(config.get("curriculum_epochs", [1, 1001, 2001, 3001]))
        angles = list(config.get("curriculum_max_angles_deg", [30.0, 60.0, 120.0, 180.0]))
        if (not epochs or len(epochs) != len(angles)
                or any(isinstance(e, bool) or not isinstance(e, Integral) or e < 1 for e in epochs)
                or epochs[0] != 1 or any(a >= b for a, b in zip(epochs, epochs[1:]))):
            raise ValueError("Curriculum epochs must start at 1 and increase, one for each angle")
        if any(not math.isfinite(float(a)) or not 0 < float(a) <= 180 for a in angles):
            raise ValueError("Curriculum angles must be finite and in (0,180]")
        self.curriculum_epochs = tuple(int(e) for e in epochs)
        self.curriculum_max_angles_deg = tuple(min(float(a), self.max_angle_deg) for a in angles)
        if (any(a > b for a, b in zip(self.curriculum_max_angles_deg, self.curriculum_max_angles_deg[1:]))
                or (self.curriculum_enabled and self.min_angle_deg > self.curriculum_max_angles_deg[0])):
            raise ValueError("Curriculum angle bounds must increase and include min_angle_deg")
        self.training_epoch = 1
        self.current_max_angle_deg = self.max_angle_deg
        self.set_training_epoch(1)

        seed = config.get("target_seed")
        if seed is None:
            seed = torch.initial_seed()
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed <= 2**64 - 1:
            raise ValueError("goalOrientation.target_seed must be an integer in [0,2**64-1] or None")
        self.target_seed = int(seed)
        self._target_generator = torch.Generator(device=self.device)
        self._target_generator.manual_seed(self.target_seed)
        fixed = torch.as_tensor(config.get("target_quaternion_xyzw", [0., 0., 0., 1.]),
                                dtype=torch.float32, device=self.device)
        if fixed.shape != (4,) or not torch.isfinite(fixed).all() or fixed.abs().max() <= 1e-8:
            raise ValueError("target_quaternion_xyzw must contain four finite, nonzero xyzw values")
        self.fixed_target_quaternion = canonical_quaternion(fixed)

        self.target_quaternion = torch.zeros((self.num_envs, 4), device=self.device)
        self.target_quaternion[:, 3] = 1
        self.success = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.hold_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.max_paid_hold_steps = torch.zeros_like(self.hold_steps)
        self.goal_age = torch.zeros_like(self.hold_steps)
        self.initial_error = torch.zeros(self.num_envs, device=self.device)
        self.previous_error = torch.zeros_like(self.initial_error)
        self.best_error = torch.zeros_like(self.initial_error)
        self.sampled_max_angle_deg = torch.full_like(self.initial_error, self.current_max_angle_deg)
        self.timed_out = torch.zeros_like(self.success)

    def set_training_epoch(self, epoch):
        """Update sampling difficulty for future resets, never active targets."""
        if isinstance(epoch, bool) or not isinstance(epoch, Integral) or epoch < 0:
            raise ValueError("Training epoch must be a nonnegative integer")
        self.training_epoch = int(epoch)
        self.current_max_angle_deg = self.max_angle_deg
        if self.curriculum_enabled:
            self.current_max_angle_deg = self.curriculum_max_angles_deg[0]
            for start, angle in zip(self.curriculum_epochs, self.curriculum_max_angles_deg):
                if epoch >= start:
                    self.current_max_angle_deg = angle

    def _sample_delta(self, count):
        axis = torch.randn((count, 3), device=self.device, generator=self._target_generator)
        norm = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
        fallback = torch.zeros_like(axis)
        fallback[:, 0] = 1
        axis = torch.where(norm > 1e-8, axis / norm.clamp_min(1e-8), fallback)
        low_angle, high_angle = math.radians(self.min_angle_deg), math.radians(self.current_max_angle_deg)
        low_cdf, high_cdf = low_angle - math.sin(low_angle), high_angle - math.sin(high_angle)
        quantile = torch.rand(count, device=self.device, generator=self._target_generator)
        target_cdf = low_cdf + (high_cdf - low_cdf) * quantile
        lower = torch.full_like(quantile, low_angle)
        upper = torch.full_like(quantile, high_angle)
        # The Haar angle density is proportional to 1-cos(theta).  Uniform
        # angle sampling would oversample small rotations, including at 180.
        for _ in range(25):
            middle = (lower + upper) * 0.5
            below = middle - middle.sin() < target_cdf
            lower = torch.where(below, middle, lower)
            upper = torch.where(below, upper, middle)
        half_angle = (lower + upper) * 0.25
        return torch.cat((axis * half_angle.sin()[:, None], half_angle.cos()[:, None]), dim=-1)

    def reset(self, env_ids, object_pose):
        """Apply the configured initial-goal distribution after a physical reset."""
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.ndim != 1:
            raise ValueError("Invalid goal reset environment IDs")
        target = (self.fixed_target_quaternion.expand(ids.numel(), -1)
                  if self.target_mode == "fixed" else None)
        self.retarget(ids, object_pose, target)

    def retarget(self, env_ids, object_pose, target_quaternions=None):
        """Start a goal from the current pose, without changing physical state.

        None explicitly samples random goals even when reset target_mode=fixed.
        Explicit orientations are object-to-BASE XYZW, one per selected env.
        All inputs are validated before counters or targets are modified.
        """
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if env_ids.ndim != 1 or (env_ids < 0).any() or (env_ids >= self.num_envs).any():
            raise ValueError("Invalid goal reset environment IDs")
        if object_pose.shape != (self.num_envs, 7):
            raise ValueError("object_pose must contain all environments with shape [N,7]")
        selected = object_pose[env_ids]
        if not torch.isfinite(selected).all() or (selected[:, 3:7].abs().amax(dim=-1) <= 1e-8).any():
            raise ValueError("Cannot retarget from an invalid object pose")
        if target_quaternions is not None:
            target = torch.as_tensor(target_quaternions, dtype=self.target_quaternion.dtype, device=self.device)
            if (target.shape != (env_ids.numel(), 4) or not torch.isfinite(target).all()
                    or (target.abs().amax(dim=-1) <= 1e-8).any()):
                raise ValueError("Targets must be finite, nonzero XYZW quaternions [selected envs,4]")
            target = canonical_quaternion(target)
        else:
            target = canonical_quaternion(quaternion_multiply(
                self._sample_delta(env_ids.numel()), normalized_quaternion(selected[:, 3:7])))
        if env_ids.numel() == 0:
            return
        initial = quaternion_distance(target, selected[:, 3:7])
        self.target_quaternion[env_ids] = target
        self.initial_error[env_ids] = initial
        self.previous_error[env_ids] = initial
        self.best_error[env_ids] = initial
        self.sampled_max_angle_deg[env_ids] = self.current_max_angle_deg
        for buffer in (self.hold_steps, self.max_paid_hold_steps, self.goal_age):
            buffer[env_ids] = 0
        self.success[env_ids] = False
        self.timed_out[env_ids] = False

    def observation(self, object_pose, reference_position):
        if object_pose.shape != (self.num_envs, 7) or reference_position.shape != (self.num_envs, 3):
            raise ValueError("Goal observations require poses [N,7] and reference positions [N,3]")
        delta = reference_position - object_pose[:, :3]
        delta = torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta))
        result = torch.cat((self.target_quaternion,
                            relative_quaternion(self.target_quaternion, object_pose[:, 3:7]),
                            delta,
                            (self.hold_steps.float() / self.hold_required)[:, None],
                            (self.goal_age.float() / self.timeout_steps).clamp_max(1)[:, None],
                            self.success.float()[:, None]), dim=-1)
        return result

    def update(self, object_pose, linear_velocity, angular_velocity, position_error, valid):
        """Advance exactly once per control step and evaluate the fixed goal.

        Positive hold rewards and the success bonus are paid at most once per
        episode.  After success, goal_timeout stays false and the goal remains
        available for continued holding when terminal_on_success is disabled.
        """
        if (object_pose.shape != (self.num_envs, 7)
                or linear_velocity.shape != (self.num_envs, 3)
                or angular_velocity.shape != (self.num_envs, 3)
                or position_error.shape != (self.num_envs,) or valid.shape != (self.num_envs,)):
            raise ValueError("Invalid batch shape for goal orientation update")
        finite = (torch.isfinite(object_pose).all(dim=-1)
                  & (object_pose[:, 3:7].abs().amax(dim=-1) > 1e-8)
                  & torch.isfinite(linear_velocity).all(dim=-1)
                  & torch.isfinite(angular_velocity).all(dim=-1)
                  & torch.isfinite(position_error) & (position_error >= 0))
        eligible = valid.bool() & finite & ~self.timed_out
        error = quaternion_distance(self.target_quaternion, object_pose[:, 3:7])
        error = torch.where(finite, error, torch.zeros_like(error))
        stable = (eligible & (error < self.rotation_tolerance)
                  & (position_error < self.position_tolerance)
                  & (torch.linalg.vector_norm(linear_velocity, dim=-1) <= self.max_linear_speed)
                  & (torch.linalg.vector_norm(angular_velocity, dim=-1) <= self.max_angular_speed))
        unpaid = eligible & ~self.success
        # Keep corrective shaping after success in nonterminal replay mode.
        # Moving away costs as much as returning earns; the bonus stays one-off.
        progress_reward = torch.where(eligible, self.progress_scale * (self.previous_error - error), 0.)
        self.previous_error.copy_(torch.where(eligible, error, self.previous_error))
        self.best_error.copy_(torch.where(eligible, torch.minimum(self.best_error, error), self.best_error))
        self.goal_age.add_(eligible.long())
        self.hold_steps.copy_(torch.where(stable, self.hold_steps + 1, 0).clamp_max(self.hold_required))
        newly_paid = (self.hold_steps - self.max_paid_hold_steps).clamp_min(0)
        hold_reward = self.hold_scale * newly_paid.float() * unpaid.float()
        self.max_paid_hold_steps.copy_(torch.maximum(self.max_paid_hold_steps, self.hold_steps))
        achieved = unpaid & stable & (self.hold_steps >= self.hold_required)
        self.success.logical_or_(achieved)
        goal_timeout = eligible & ~self.success & (self.goal_age >= self.timeout_steps)
        self.timed_out.logical_or_(goal_timeout)
        success_bonus = self.success_scale * achieved.float()
        timeout_penalty = self.timeout_scale * goal_timeout.float()
        time_cost = self.step_penalty * unpaid.float()
        reward = progress_reward + hold_reward + success_bonus + timeout_penalty - time_cost
        metrics = {
            "goal_orientation/rotation_error_deg": torch.rad2deg(error).mean(),
            "goal_orientation/stable_fraction": stable.float().mean(),
            "goal_orientation/achieved_fraction": achieved.float().mean(),
            "goal_orientation/hold_fraction": (self.hold_steps.float() / self.hold_required).mean(),
            "goal_orientation/success_latched_fraction": self.success.float().mean(),
            "goal_orientation/goal_timeout_fraction": goal_timeout.float().mean(),
            "goal_orientation/curriculum_max_angle_deg": error.new_tensor(self.current_max_angle_deg),
            "goal_orientation/initial_error_deg": torch.rad2deg(self.initial_error).mean(),
        }
        return {
            "reward": reward, "progress_reward": progress_reward,
            "hold_reward": hold_reward, "success_bonus": success_bonus,
            "timeout_penalty": timeout_penalty, "step_penalty": time_cost,
            "target_error": error, "target_quaternion": self.target_quaternion.clone(),
            "stable": stable, "achieved": achieved,
            "terminal_success": achieved & self.terminal_on_success,
            "goal_timeout": goal_timeout, "valid": eligible, "metrics": metrics,
        }
