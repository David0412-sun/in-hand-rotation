"""Read-only pose geometry for the goal-orientation replay overlays.

Simulator root poses use XYZW quaternions. Numerical readouts use hand BASE;
scene lines use the environment-local coordinates expected by Isaac Gym.
No physics actors, policy observations or task state are changed here.
"""
import math
import numpy as np


def _quaternion(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("Expected a finite, nonzero XYZW quaternion")
    return q / np.linalg.norm(q)


def quaternion_matrix(q):
    q = _quaternion(q)
    x, y, z, w = q
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + 2. * (w * cross + cross @ cross)


def quaternion_product(a, b):
    a, b = _quaternion(a), _quaternion(b)
    return _quaternion(np.r_[a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]),
                             a[3] * b[3] - np.dot(a[:3], b[:3])])


def pose_snapshot(actual_root, hand_root, reference_position, target_quaternion,
                  env_hand_position, state):
    """Copy one environment's current state, without advancing task counters."""
    actual = np.asarray(actual_root, dtype=np.float64).copy()
    hand = np.asarray(hand_root, dtype=np.float64).copy()
    reference = np.asarray(reference_position, dtype=np.float64).copy()
    target = np.asarray(target_quaternion, dtype=np.float64).copy()
    anchor = np.asarray(env_hand_position, dtype=np.float64).copy()
    if (actual.shape != (13,) or hand.shape != (7,) or reference.shape != (3,)
            or target.shape != (4,) or anchor.shape != (3,)):
        raise ValueError("Invalid pose snapshot shapes")
    valid = (bool(state.get("valid", True)) and all(np.isfinite(a).all()
             for a in (actual, hand, reference, target, anchor))
             and all(np.linalg.norm(q) > 1e-12 for q in (actual[3:7], hand[3:7], target)))
    if not valid:
        actual = np.zeros(13); actual[6] = 1.
        hand = np.array([0., 0., 0., 0., 0., 0., 1.])
        reference, anchor = np.zeros(3), np.zeros(3)
        target = np.array([0., 0., 0., 1.])
    hand_q, actual_q, target_q = _quaternion(hand[3:7]), _quaternion(actual[3:7]), _quaternion(target)
    inverse = hand_q * np.array([-1., -1., -1., 1.])
    hand_r = quaternion_matrix(hand_q)
    local_q = quaternion_product(inverse, actual_q)
    # Equivalent quaternion signs have identical rotation and a stable readout.
    local_q *= -1. if local_q[3] < 0 else 1.
    target_q *= -1. if target_q[3] < 0 else 1.
    local_p = hand_r.T @ (actual[:3] - hand[:3])
    angle = math.degrees(2. * math.acos(float(np.clip(abs(np.dot(local_q, target_q)), 0., 1.))))
    distance = float(np.linalg.norm(local_p - reference) * 1000.)
    linear, angular = float(np.linalg.norm(actual[7:10])), float(np.linalg.norm(actual[10:13]))
    out = dict(state)
    out.update(actual_position=local_p, target_position=reference,
               actual_quaternion=local_q, target_quaternion=target_q,
               actual_rotation=quaternion_matrix(local_q), target_rotation=quaternion_matrix(target_q),
               actual_position_env=actual[:3] - (hand[:3] - anchor),
               target_position_env=anchor + hand_r @ reference,
               actual_quaternion_env=actual_q, target_quaternion_env=quaternion_product(hand_q, target_q),
               rotation_error_deg=angle, position_error_mm=distance,
               linear_speed=linear, angular_speed=angular, valid=valid)
    out['stable'] = bool(valid and angle < state['rotation_tolerance_deg']
                         and distance < state['position_tolerance_mm']
                         and linear <= state['max_linear_speed']
                         and angular <= state['max_angular_speed']
                         and not state.get('timed_out', False))
    return out


def scene_lines(snapshot, axis_length=0.10):
    """Actual: amber solid box; target: cyan dashed box. XYZ axes are RGB."""
    if not snapshot['valid']:
        return np.empty((0, 2, 3), np.float32), np.empty((0, 3), np.float32)
    if not math.isfinite(axis_length) or axis_length <= 0:
        raise ValueError("axis_length must be positive and finite")
    half = float(snapshot['half_extent'])
    vertices, colors = [], []

    def segment(a, b, color, dashed):
        spans = [(i / 6., (i + .6) / 6.) for i in range(6)] if dashed else [(0., 1.)]
        for start, end in spans:
            vertices.append((a + (b - a) * start, a + (b - a) * end))
            colors.append(color)

    corners = np.array([[x, y, z] for x in (-half, half)
                        for y in (-half, half) for z in (-half, half)])
    for name, color, dashed in [('target', (0., .9, 1.), True), ('actual', (1., .7, .1), False)]:
        p = snapshot[name + '_position_env']
        r = quaternion_matrix(snapshot[name + '_quaternion_env'])
        world = corners @ r.T + p
        for i in range(8):
            for bit in (1, 2, 4):
                j = i ^ bit
                if j > i:
                    segment(world[i], world[j], color, dashed)
        for axis in range(3):
            color_axis = np.eye(3)[axis]
            tip = p + r[:, axis] * axis_length
            segment(p, tip, color_axis, dashed)
            side = r[:, (axis + 1) % 3] * axis_length * .07
            for sign in (-1., 1.):
                segment(tip, tip - r[:, axis] * axis_length * .18 + sign * side, color_axis, False)
    return np.asarray(vertices, np.float32), np.asarray(colors, np.float32)


def command_target_quaternion(command, current_target):
    """Validate an editor command and return its absolute BASE target, or None."""
    kind = command.get("kind")
    if kind == "random":
        return None
    if kind == "rotate":
        axis = np.asarray(command.get("axis"), dtype=np.float64)
        angle = float(command.get("angle_deg", float("nan")))
        if axis.shape != (3,) or not np.isfinite(axis).all() or not math.isfinite(angle):
            raise ValueError("Rotation requires a finite axis and angle in degrees")
        norm = np.linalg.norm(axis)
        if not math.isfinite(norm) or norm < 1e-12:
            raise ValueError("Rotation axis must be nonzero")
        half = math.radians(math.remainder(angle, 360.)) * .5
        delta = np.r_[axis / norm * math.sin(half), math.cos(half)]
        return quaternion_product(delta, current_target)
    if kind == "euler":
        angles = np.asarray(command.get("angles_deg"), dtype=np.float64)
        if angles.shape != (3,) or not np.isfinite(angles).all():
            raise ValueError("Euler XYZ requires three finite angles in degrees")
        q = np.array([0., 0., 0., 1.])
        for axis, angle in zip(np.eye(3), angles):
            half = math.radians(math.remainder(float(angle), 360.)) * .5
            q = quaternion_product(np.r_[axis * math.sin(half), math.cos(half)], q)
        return q
    raise ValueError("Unknown goal command: {}".format(kind))
