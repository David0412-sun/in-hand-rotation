"""Optional simulator ground-truth pose panel; no training or GUI dependencies at import."""
import time
import warnings
from itertools import product

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_BG = '#101722'
_CARD = '#192331'
_TEXT = '#edf3fa'
_MUTED = '#91a4b9'
_CYAN = '#47d7e9'
_AMBER = '#ffbe69'
_GREEN = '#73dda8'
_RED = '#ff7e8c'
_VIEW = np.array([[0.70710678, -0.70710678, 0.0],
                  [0.40824829, 0.40824829, -0.81649658]])
_FONT_CACHE = {}


def _finite_number(value, label):
    """Parse user input without allowing NaN or infinity into a command."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{label} must be a finite number.') from None
    if not np.isfinite(result):
        raise ValueError(f'{label} must be a finite number.')
    return result


def _drag_rotation(dx, dy, roll=False):
    """Return a BASE axis and angle for a displacement in panel pixels."""
    dx = _finite_number(dx, 'Horizontal drag')
    dy = _finite_number(dy, 'Vertical drag')
    if roll:
        axis = np.cross(_VIEW[0], _VIEW[1])
        angle = 0.4 * dx
    else:
        axis = dy * _VIEW[0] - dx * _VIEW[1]
        angle = 0.4 * np.hypot(dx, dy)
    norm = np.linalg.norm(axis)
    if norm <= 1e-12 or abs(angle) <= 1e-12:
        return None
    return axis / norm, angle


def _rotate_preview(snapshot, axis, angle_deg):
    """Copy just the target pose for a local preview; never mutate a snapshot."""
    axis = np.asarray(axis, dtype=float)
    radians = np.deg2rad(angle_deg)
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    rotation = np.eye(3) + np.sin(radians) * skew + (1. - np.cos(radians)) * (skew @ skew)
    result = dict(snapshot)
    result['target_rotation'] = rotation @ np.asarray(snapshot['target_rotation'])
    # BASE rotations left-multiply the target quaternion (xyzw).
    v = axis * np.sin(radians / 2.)
    w = np.cos(radians / 2.)
    old = np.asarray(snapshot['target_quaternion'])
    result['target_quaternion'] = np.r_[w * old[:3] + old[3] * v + np.cross(v, old[:3]),
                                        w * old[3] - np.dot(v, old[:3])]
    result['_target_preview'] = True
    return result


def _font(size, bold=False):
    key = (size, bold)
    if key not in _FONT_CACHE:
        name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
        try:
            _FONT_CACHE[key] = ImageFont.truetype(name, size)
        except OSError:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


def _text(draw, xy, text, size=14, color=_TEXT, bold=False):
    draw.text(xy, str(text), font=_font(size, bold), fill=color)


def _number(value, decimals=2):
    value = float(value)
    return f'{value:.{decimals}f}' if np.isfinite(value) else '--'


def _vector(value, factor=1.0, decimals=2):
    return '  '.join(_number(v * factor, decimals) for v in np.asarray(value))


def _scene_scale(snapshot, half):
    scale = 61.0 / half
    origin = np.asarray(snapshot['target_position'], dtype=float)
    if not snapshot.get('valid', True) or not np.isfinite(origin).all():
        return scale
    local_points = np.vstack((np.array(list(product((-1., 1.), repeat=3))) * half,
                              np.eye(3) * half * 1.6))
    projected = []
    for prefix in ('target', 'actual'):
        position = np.asarray(snapshot[f'{prefix}_position'], dtype=float)
        rotation = np.asarray(snapshot[f'{prefix}_rotation'], dtype=float)
        if np.isfinite(position).all() and np.isfinite(rotation).all():
            projected.append((local_points @ rotation.T + position - origin) @ _VIEW.T)
    if projected:
        extent = np.maximum(np.max(np.abs(np.vstack(projected)), axis=0), 1e-12)
        scale = min(scale, 190.0 / extent[0], 88.0 / extent[1])
    return scale


def _pose(image, snapshot, x, scale, half, actual=False):
    draw = ImageDraw.Draw(image)
    color, prefix = (_AMBER, 'actual') if actual else (_CYAN, 'target')
    draw.rounded_rectangle((x, 100, x + 464, 455), radius=16, fill=_CARD)
    preview = not actual and snapshot.get('_target_preview', False)
    _text(draw, (x + 20, 116), 'ACTUAL / GT' if actual else ('TARGET / PREVIEW' if preview else 'TARGET'), 17, color, True)
    subtitle = 'Simulation ground truth' if actual else ('Preview - release to apply' if preview else 'Desired object pose')
    _text(draw, (x + 20, 141), subtitle, 12, _MUTED)
    scene = Image.new('RGB', (444, 216), _CARD)
    sd = ImageDraw.Draw(scene)
    center = np.array([222.0, 111.0])
    origin = np.asarray(snapshot['target_position'], dtype=float)
    origin_valid = np.isfinite(origin).all()
    if not origin_valid:
        origin = np.zeros(3)
    position = np.asarray(snapshot[f'{prefix}_position'], dtype=float)
    rotation = np.asarray(snapshot[f'{prefix}_rotation'], dtype=float)

    def project(points):
        return (np.asarray(points) - origin) @ _VIEW.T * scale + center

    # Both panes share a reference point at the target position in BASE.
    for axis in (np.array([1., 0., 0.]), np.array([0., 1., 0.])):
        a, b = project(np.array([origin - 2.2 * half * axis, origin + 2.2 * half * axis]))
        sd.line((tuple(a), tuple(b)), fill='#2b3c4f', width=1)
    sd.ellipse((center[0] - 4, center[1] - 4, center[0] + 4, center[1] + 4), outline='#8295aa')
    finite = (bool(snapshot.get('valid', True)) and origin_valid and
              np.isfinite(position).all() and np.isfinite(rotation).all())
    if finite:
        signs = np.array(list(product((-1., 1.), repeat=3)))
        corners = project((signs * half) @ rotation.T + position)
        for a in range(8):
            for b in range(a + 1, 8):
                if np.count_nonzero(signs[a] != signs[b]) == 1:
                    sd.line((tuple(corners[a]), tuple(corners[b])), fill=color, width=2)
        p = project(position)
        if actual and np.linalg.norm(position - origin) > 1e-6:
            sd.line((tuple(center), tuple(p)), fill='#73859a', width=2)
        for axis, axis_color, label in zip(rotation.T, ('#ff7e8c', '#73dda8', '#79acff'), 'XYZ'):
            q = project(position + axis * half * 1.6)
            sd.line((tuple(p), tuple(q)), fill=axis_color, width=3)
            direction = q - p
            norm = np.linalg.norm(direction)
            if norm > 1:
                direction /= norm
                side = np.array([-direction[1], direction[0]])
                sd.polygon([tuple(q), tuple(q - 8 * direction + 4 * side),
                            tuple(q - 8 * direction - 4 * side)], fill=axis_color)
            _text(sd, tuple(q + np.array([4., -9.])), label, 13, axis_color, True)
        if np.any(corners < 0) or np.any(corners[:, 0] >= 444) or np.any(corners[:, 1] >= 216):
            _text(sd, (10, 196), 'Pose extends beyond view', 11, _AMBER)
    else:
        _text(sd, (139, 95), 'Pose unavailable', 17, _RED)
    image.paste(scene, (x + 10, 164))
    _text(draw, (x + 20, 383), 'Position XYZ (mm)', 11, _MUTED)
    _text(draw, (x + 20, 399), _vector(position, 1000) if finite else '--  --  --', 14)
    _text(draw, (x + 20, 421), 'Quaternion xyzw', 11, _MUTED)
    _text(draw, (x + 154, 419), _vector(snapshot[f'{prefix}_quaternion'], decimals=3) if finite else '--  --  --  --', 12)


def render_pose_panel(snapshot):
    """Render one snapshot as a 1000 x 740 RGB Pillow image, without opening a GUI."""
    image = Image.new('RGB', (1000, 740), _BG)
    draw = ImageDraw.Draw(image)
    _text(draw, (24, 20), 'Object pose alignment', 27, bold=True)
    interactive = bool(snapshot.get('interactive', False))
    goal_number = f"  /  Goal #{snapshot['target_index']}" if interactive and 'target_index' in snapshot else ''
    _text(draw, (25, 60), f"BASE frame  /  Simulation ground truth  /  Environment {snapshot['env_id']}{goal_number}", 13, _MUTED)
    success = bool(snapshot.get('success', False))
    timed_out = bool(snapshot.get('timed_out', False))
    valid = bool(snapshot.get('valid', True))
    stable = valid and bool(snapshot.get('stable', False))
    badge = 'SUCCESS RECORDED' if success else ('TIME LIMIT REACHED' if timed_out else 'TRACKING POSE')
    badge_color = _GREEN if success else (_AMBER if timed_out else _CYAN)
    if not valid:
        badge, badge_color = 'INVALID STATE', _RED
    draw.rounded_rectangle((749, 26, 976, 62), radius=10, fill=_CARD)
    _text(draw, (764, 36), badge, 13, badge_color, True)
    half = max(float(snapshot.get('half_extent', 0.03)), 0.001)
    if not np.isfinite(half):
        half = 0.03
    scale = _scene_scale(snapshot, half)
    _pose(image, snapshot, 24, scale, half)
    _pose(image, snapshot, 512, scale, half, actual=True)
    for x in (24, 347, 670):
        draw.rounded_rectangle((x, 473, x + 306, 588), radius=13, fill=_CARD)
    rotation = float(snapshot['rotation_error_deg'])
    position = float(snapshot['position_error_mm'])
    rot_tol = float(snapshot['rotation_tolerance_deg'])
    pos_tol = float(snapshot['position_tolerance_mm'])
    _text(draw, (42, 486), 'ROTATION ERROR', 11, _MUTED, True)
    _text(draw, (42, 507), f'{_number(rotation) if valid else "--"} deg', 27, _GREEN if valid and rotation < rot_tol else _AMBER, True)
    _text(draw, (42, 551), f'Allowed: < {_number(rot_tol)} deg', 12, _MUTED)
    _text(draw, (365, 486), 'POSITION ERROR', 11, _MUTED, True)
    _text(draw, (365, 507), f'{_number(position) if valid else "--"} mm', 27, _GREEN if valid and position < pos_tol else _AMBER, True)
    _text(draw, (365, 551), f'Allowed: < {_number(pos_tol)} mm', 12, _MUTED)
    _text(draw, (688, 486), 'CURRENT MOTION / LIMIT', 11, _MUTED, True)
    _text(draw, (688, 511), f"Linear  {_number(snapshot['linear_speed'], 3) if valid else '--'} / {_number(snapshot['max_linear_speed'], 3)} m/s", 13)
    _text(draw, (688, 541), f"Angular {_number(snapshot['angular_speed'], 3) if valid else '--'} / {_number(snapshot['max_angular_speed'], 3)} rad/s", 13)
    draw.rounded_rectangle((24, 606, 976, 697), radius=13, fill=_CARD)
    state = 'Currently stable' if stable else ('Invalid pose data' if not valid else 'Currently outside stability limits')
    _text(draw, (42, 620), state, 17, _GREEN if stable else _AMBER, True)
    hold = max(0.0, float(snapshot.get('hold_seconds', 0)))
    required = max(0.0, float(snapshot.get('hold_required_seconds', 0)))
    fraction = min(1., hold / required) if required > 0 else float(stable)
    _text(draw, (42, 650), f'Current stable hold: {_number(hold, 1)} / {_number(required, 1)} s', 13, _MUTED)
    _text(draw, (731, 625), f"Elapsed: {_number(snapshot.get('age_seconds', 0), 1)} s", 13, _MUTED)
    _text(draw, (731, 649), 'Success is a recorded event' if success else 'Hold requires pose + low motion', 11, _MUTED)
    draw.rounded_rectangle((42, 677, 958, 687), radius=5, fill='#2b3c4f')
    if fraction > 0:
        draw.rounded_rectangle((42, 677, 42 + 916 * fraction, 687), radius=5, fill=_GREEN if stable else _AMBER)
    history_rows = (('previous_goal', 'Last goal', 701), ('previous_episode', 'Last episode', 721)) if interactive else (('previous_episode', 'Last episode', 704),)
    for key, label, y in history_rows:
        previous = snapshot.get(key)
        if previous:
            summary = (f"{label}: {previous['status']}  |  Rotation {_number(previous['rotation_error_deg'])} deg"
                       f"  |  Position {_number(previous['position_error_mm'])} mm  |  Duration {_number(previous['age_seconds'], 1)} s")
            _text(draw, (25, y), summary, 11 if interactive else 12, _GREEN if previous['status'] == 'SUCCESS' else _AMBER)
        else:
            _text(draw, (25, y), f'{label}: none recorded', 11 if interactive else 12, _MUTED)
    if not interactive:
        _text(draw, (25, 725), 'Shared target-position reference and scale  /  XYZ axes: red, green, blue  /  Wireframe: object envelope', 10, _MUTED)
    return image


class GoalPosePanel:
    """A best-effort Tk viewer. Closing its window permanently disables this instance."""

    def __init__(self, refresh_hz=10.0, on_command=None):
        self._period = 1.0 / max(float(refresh_hz), 0.1)
        self._last_render = float('-inf')
        self._root = None
        self._label = None
        self._photo = None
        self._disabled = False
        self._warned = False
        self._image_tk = None
        self._tk = None
        self._on_command = on_command
        self._displayed_snapshot = None
        self._controls = None
        self._controls_visible = False
        self._status = None
        self._status_message = ''
        self._degree_step = None
        self._euler_entries = []
        self._drag = None
        self._last_preview = float('-inf')

    def _set_status(self, message, error=False):
        self._status_message = message
        if self._status is not None:
            self._status.configure(text=message, fg=_RED if error else _MUTED)

    def _submit(self, command):
        """Send one validated command for the environment actually on screen."""
        snapshot = self._displayed_snapshot
        if self._disabled or snapshot is None or not snapshot.get('interactive', False):
            return False
        try:
            if self._on_command is None:
                raise ValueError('Interactive controls are unavailable: no command callback.')
            payload = {'kind': command['kind'], 'env_id': int(snapshot['env_id'])}
            if 'physical_generation' in snapshot:
                payload['physical_generation'] = snapshot['physical_generation']
            if command['kind'] == 'rotate':
                axis = np.asarray(command['axis'], dtype=float)
                norm = np.linalg.norm(axis)
                if (axis.shape != (3,) or not np.isfinite(axis).all()
                        or not np.isfinite(norm) or norm < 1e-12):
                    raise ValueError('Rotation axis must be a finite, nonzero 3D vector.')
                payload.update(axis=(axis / norm).tolist(),
                               angle_deg=_finite_number(command['angle_deg'], 'Rotation angle'))
            elif command['kind'] == 'euler':
                if len(command['angles_deg']) != 3:
                    raise ValueError('Enter all three Euler angles in degrees.')
                payload['angles_deg'] = [_finite_number(v, f'Euler {axis}')
                                         for axis, v in zip('XYZ', command['angles_deg'])]
            elif command['kind'] != 'random':
                raise ValueError('Unknown target command.')
            self._on_command(payload)
            self._set_status(f"Target command queued for environment {payload['env_id']}.")
            return True
        except Exception as error:
            self._set_status(str(error), error=True)
            return False

    def _rotate_goal(self, axis_index, direction):
        try:
            step = _finite_number(self._degree_step.get(), 'Step')
            if step <= 0:
                raise ValueError('Step must be greater than zero.')
            axis = np.eye(3)[axis_index]
            self._submit({'kind': 'rotate', 'axis': axis, 'angle_deg': direction * step})
        except Exception as error:
            self._set_status(str(error), error=True)

    def _apply_euler(self):
        self._submit({'kind': 'euler', 'angles_deg': [entry.get() for entry in self._euler_entries]})

    def _create_controls(self):
        tk = self._tk
        frame = self._controls = tk.Frame(self._root, bg=_BG, padx=20, pady=6)
        first = tk.Frame(frame, bg=_BG)
        first.pack(fill='x')
        button_style = dict(bg=_CARD, fg=_TEXT, activebackground='#2b3c4f',
                            activeforeground=_TEXT, relief='flat', font=('DejaVu Sans', 10),
                            padx=8, pady=4, takefocus=True)
        label_style = dict(bg=_BG, fg=_TEXT, font=('DejaVu Sans', 10))
        entry_style = dict(bg=_CARD, fg=_TEXT, insertbackground=_TEXT, relief='flat',
                           font=('DejaVu Sans', 10), justify='center', width=7)
        tk.Button(first, text='Random goal', command=lambda: self._submit({'kind': 'random'}),
                  **button_style).pack(side='left', padx=(0, 16))
        tk.Label(first, text='Step (deg)', **label_style).pack(side='left', padx=(0, 6))
        self._degree_step = tk.Entry(first, **entry_style)
        self._degree_step.insert(0, '15')
        self._degree_step.pack(side='left', padx=(0, 10))
        for axis_index, axis in enumerate('XYZ'):
            for direction, sign in ((-1, '-'), (1, '+')):
                tk.Button(first, text=f'BASE {axis} {sign}',
                          command=lambda i=axis_index, d=direction: self._rotate_goal(i, d),
                          **button_style).pack(side='left', padx=3)
        second = tk.Frame(frame, bg=_BG)
        second.pack(fill='x', pady=(7, 3))
        tk.Label(second, text='Euler XYZ (deg)', **label_style).pack(side='left', padx=(0, 10))
        for axis in 'XYZ':
            tk.Label(second, text=axis, **label_style).pack(side='left', padx=(0, 4))
            entry = tk.Entry(second, **entry_style)
            entry.insert(0, '0')
            entry.pack(side='left', padx=(0, 10))
            entry.bind('<Return>', lambda event: self._apply_euler())
            self._euler_entries.append(entry)
        tk.Button(second, text='Apply Euler', command=self._apply_euler, **button_style).pack(side='left', padx=(0, 12))
        tk.Label(second, text='BASE orientation: Rz(z) Ry(y) Rx(x)',
                 **dict(label_style, fg=_MUTED)).pack(side='left')
        tk.Label(frame, text='Drag TARGET to rotate. Shift-drag or right-drag horizontally to roll. ACTUAL / GT is read-only.',
                 **dict(label_style, fg=_MUTED)).pack(anchor='w', pady=(3, 0))
        self._status = tk.Label(frame, text=self._status_message or 'Ready. The simulation keeps running while you edit the target.',
                                bg=_BG, fg=_MUTED, font=('DejaVu Sans', 10), anchor='w',
                                wraplength=950, justify='left')
        self._status.pack(fill='x', pady=(3, 0))

    def _sync_controls(self, snapshot):
        interactive = bool(snapshot.get('interactive', False))
        if interactive and self._controls is None:
            self._create_controls()
        if interactive != self._controls_visible:
            if interactive:
                self._controls.pack(fill='x')
            elif self._controls is not None:
                self._controls.pack_forget()
            self._controls_visible = interactive
        self._label.configure(cursor='hand2' if interactive else '')

    def _begin_drag(self, event):
        snapshot = self._displayed_snapshot
        if (self._disabled or snapshot is None or not snapshot.get('interactive', False)
                or not (24 <= event.x < 488 and 100 <= event.y < 455)):
            return
        if not snapshot.get('valid', True):
            self._set_status('Wait for a valid pose before dragging the target.', error=True)
            return
        if self._on_command is None:
            self._set_status('Interactive controls are unavailable: no command callback.', error=True)
            return
        self._drag = {'start': (event.x, event.y), 'snapshot': snapshot,
                      'roll': getattr(event, 'num', 1) == 3 or bool(getattr(event, 'state', 0) & 1),
                      'rotation': None}
        self._set_status('Drag preview only. Release to apply; live metrics describe the active goal.')

    def _drag_motion(self, event, force_preview=False):
        if self._drag is None:
            return
        x, y = self._drag['start']
        self._drag['rotation'] = _drag_rotation(event.x - x, event.y - y, self._drag['roll'])
        now = time.monotonic()
        if force_preview or now - self._last_preview >= self._period:
            self._paint(self._displayed_snapshot)
            self._last_preview = now

    def _end_drag(self, event):
        if self._drag is None:
            return
        self._drag_motion(event, force_preview=True)
        rotation = self._drag['rotation']
        self._drag = None
        if rotation is None:
            self._set_status('No orientation change. Drag the target to rotate it.')
        else:
            axis, angle = rotation
            self._submit({'kind': 'rotate', 'axis': axis, 'angle_deg': angle})
        # Keep the release preview visible until the next regular snapshot.

    def _paint(self, snapshot):
        display = snapshot
        if self._drag is not None and self._drag['rotation'] is not None:
            # Keep the initial target as the drag reference while actual pose updates.
            base = dict(snapshot)
            for key in ('target_rotation', 'target_quaternion'):
                base[key] = self._drag['snapshot'][key]
            display = _rotate_preview(base, *self._drag['rotation'])
        self._photo = self._image_tk.PhotoImage(render_pose_panel(display), master=self._root)
        self._label.configure(image=self._photo)

    def _disable(self, error):
        self.close()
        if not self._warned:
            warnings.warn(f'Goal pose panel unavailable; simulation continues: {error}', RuntimeWarning, stacklevel=2)
            self._warned = True

    def update(self, snapshot):
        """Pump Tk on every call and redraw at most refresh_hz times per second."""
        if self._disabled:
            return
        try:
            if self._root is None:
                import tkinter as tk
                from PIL import ImageTk
                self._tk = tk
                self._image_tk = ImageTk
                self._root = tk.Tk()
                self._root.title('Object pose alignment - simulation ground truth')
                self._root.resizable(False, False)
                self._root.protocol('WM_DELETE_WINDOW', self.close)
                self._label = tk.Label(self._root, borderwidth=0, highlightthickness=0)
                self._label.pack()
                for button in (1, 3):
                    self._label.bind(f'<ButtonPress-{button}>', self._begin_drag)
                    self._label.bind(f'<B{button}-Motion>', self._drag_motion)
                    self._label.bind(f'<ButtonRelease-{button}>', self._end_drag)
            self._root.update_idletasks()
            self._root.update()
            if self._disabled:
                return
            now = time.monotonic()
            if now - self._last_render >= self._period:
                if self._drag is not None:
                    original = self._drag['snapshot']
                    if (not snapshot.get('interactive', False)
                            or any(snapshot.get(key) != original.get(key)
                                   for key in ('env_id', 'target_index', 'physical_generation'))):
                        self._drag = None
                        self._set_status('Target changed while dragging; start a new drag.')
                self._displayed_snapshot = dict(snapshot)
                self._sync_controls(self._displayed_snapshot)
                self._paint(self._displayed_snapshot)
                self._last_render = now
        except Exception as error:
            self._disable(error)

    def close(self):
        """Close the viewer without stopping or altering the simulation."""
        self._disabled = True
        root, self._root = self._root, None
        self._photo = None
        self._label = None
        self._controls = None
        self._status = None
        self._displayed_snapshot = None
        self._drag = None
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass
