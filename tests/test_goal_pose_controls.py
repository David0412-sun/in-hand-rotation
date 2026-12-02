"""CPU checks for the optional panel; no Isaac Gym or display is required."""
import copy
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from _support import load_file


PANEL_PATH = Path(__file__).resolve().parents[1] / 'isaacgymenvs/utils/goal_pose_panel.py'
PANEL = load_file('goal_pose_panel_under_test', PANEL_PATH)


def snapshot(**overrides):
    result = dict(env_id=3, interactive=True, target_index=7, valid=True,
                  target_position=np.array([0., 0., .1]), actual_position=np.array([.001, 0., .1]),
                  target_rotation=np.eye(3), actual_rotation=np.eye(3),
                  target_quaternion=np.array([0., 0., 0., 1.]), actual_quaternion=np.array([0., 0., 0., 1.]),
                  rotation_error_deg=0., position_error_mm=1., rotation_tolerance_deg=5.,
                  position_tolerance_mm=5., linear_speed=.01, angular_speed=.02,
                  max_linear_speed=.05, max_angular_speed=.1, age_seconds=2.,
                  previous_goal=dict(status='SUCCESS', rotation_error_deg=1., position_error_mm=2., age_seconds=3.),
                  previous_episode=dict(status='TIMEOUT', rotation_error_deg=8., position_error_mm=9., age_seconds=20.))
    result.update(overrides)
    return result


def event(x, y, button=1, state=0):
    return SimpleNamespace(x=x, y=y, num=button, state=state)


class PanelCommandTests(unittest.TestCase):
    def setUp(self):
        self.commands = []
        self.panel = PANEL.GoalPosePanel(10, self.commands.append)
        self.panel._displayed_snapshot = snapshot()
        self.painted = []
        self.panel._paint = lambda snap: self.painted.append(snap)

    def test_commands_bind_to_displayed_environment_and_plain_numbers(self):
        self.assertTrue(self.panel._submit({'kind': 'random'}))
        self.panel._degree_step = SimpleNamespace(get=lambda: '15')
        self.panel._rotate_goal(1, -1)
        self.panel._euler_entries = [SimpleNamespace(get=lambda v=v: v) for v in ('20', '-30', '45')]
        self.panel._apply_euler()
        self.assertEqual(self.commands, [
            {'kind': 'random', 'env_id': 3},
            {'kind': 'rotate', 'env_id': 3, 'axis': [0., 1., 0.], 'angle_deg': -15.},
            {'kind': 'euler', 'env_id': 3, 'angles_deg': [20., -30., 45.]}])
        self.panel._displayed_snapshot = snapshot(env_id=8)
        self.panel._submit({'kind': 'random'})
        self.assertEqual(self.commands[-1]['env_id'], 8)

    def test_invalid_inputs_report_status_and_never_queue(self):
        for value in ('', 'oops', 'nan', 'inf', '-inf', '1e999'):
            self.assertFalse(self.panel._submit({'kind': 'euler', 'angles_deg': ['0', value, '0']}))
            self.assertIn('finite number', self.panel._status_message)
            self.panel._degree_step = SimpleNamespace(get=lambda: value)
            self.panel._rotate_goal(0, 1)
        for value in ('0', '-15'):
            self.panel._degree_step = SimpleNamespace(get=lambda: value)
            self.panel._rotate_goal(0, 1)
            self.assertIn('greater than zero', self.panel._status_message)
        for axis in ([0, 0, 0], [float('nan'), 1, 0], [1, 0]):
            self.assertFalse(self.panel._submit({'kind': 'rotate', 'axis': axis, 'angle_deg': 15}))
        self.assertEqual(self.commands, [])
        self.assertFalse(self.panel._disabled)

    def test_commands_preserve_displayed_generation_after_physics_reset(self):
        self.panel._displayed_snapshot = snapshot(physical_generation=4)
        physical_state = {'generation': 5}
        observed = []

        def queue_after_reset(command):
            observed.append((physical_state['generation'], command.copy()))

        self.panel._on_command = queue_after_reset
        for command in ({'kind': 'random'},
                        {'kind': 'rotate', 'axis': [0, 1, 0], 'angle_deg': 15},
                        {'kind': 'euler', 'angles_deg': [10, 20, 30]}):
            self.assertTrue(self.panel._submit(command))
        self.assertEqual(len(observed), 3)
        for current_generation, command in observed:
            self.assertEqual(current_generation, 5)
            self.assertEqual(command['physical_generation'], 4)
            self.assertEqual(command['env_id'], 3)

    def test_new_displayed_physical_generation_cancels_old_drag(self):
        self.panel._displayed_snapshot = snapshot(physical_generation=4)
        self.panel._begin_drag(event(200, 250))
        self.panel._drag_motion(event(230, 250))
        self.panel._root = SimpleNamespace(update_idletasks=lambda: None, update=lambda: None)
        self.panel._sync_controls = lambda displayed: None
        self.panel.update(snapshot(physical_generation=5))
        self.assertIsNone(self.panel._drag)
        self.panel._end_drag(event(260, 250))
        self.assertEqual(self.commands, [])
        self.assertEqual(self.panel._displayed_snapshot['physical_generation'], 5)

    def test_actual_pane_and_noninteractive_snapshots_are_read_only(self):
        self.panel._begin_drag(event(700, 250))
        self.panel._drag_motion(event(750, 250))
        self.panel._end_drag(event(750, 250))
        self.assertIsNone(self.panel._drag)
        self.panel._displayed_snapshot = snapshot(interactive=False)
        self.panel._begin_drag(event(200, 250))
        self.assertFalse(self.panel._submit({'kind': 'random'}))
        self.assertEqual(self.commands, [])
        self.assertEqual(self.painted, [])

    def test_drag_queues_once_on_release_with_base_view_axis(self):
        original = copy.deepcopy(self.panel._displayed_snapshot)
        self.panel._begin_drag(event(200, 250))
        for x in (205, 210, 220, 240):
            self.panel._drag_motion(event(x, 280))
        self.assertEqual(self.commands, [])
        self.assertIn('preview only', self.panel._status_message)
        self.panel._end_drag(event(240, 280))
        self.panel._end_drag(event(240, 280))
        self.assertEqual(len(self.commands), 1)
        command = self.commands[0]
        expected = 30 * PANEL._VIEW[0] - 40 * PANEL._VIEW[1]
        np.testing.assert_allclose(command['axis'], expected / np.linalg.norm(expected))
        self.assertAlmostEqual(command['angle_deg'], 20.)
        np.testing.assert_array_equal(self.panel._displayed_snapshot['target_rotation'], original['target_rotation'])
        np.testing.assert_array_equal(self.panel._displayed_snapshot['target_quaternion'], original['target_quaternion'])

    def test_click_without_movement_does_not_restart_goal(self):
        self.panel._begin_drag(event(200, 250))
        self.panel._end_drag(event(200, 250))
        self.assertEqual(self.commands, [])

    def test_shift_and_right_drag_roll_around_view_normal(self):
        expected = np.cross(PANEL._VIEW[0], PANEL._VIEW[1])
        expected /= np.linalg.norm(expected)
        for button, state in ((3, 0), (1, 1)):
            self.panel._begin_drag(event(200, 250, button, state))
            self.panel._end_drag(event(175, 280, button, state))
            np.testing.assert_allclose(self.commands[-1]['axis'], expected)
            self.assertAlmostEqual(self.commands[-1]['angle_deg'], -10.)

    def test_preview_rotates_target_only_and_matches_emitted_angle(self):
        original = self.panel._displayed_snapshot
        axis, angle = PANEL._drag_rotation(80, 40)
        preview = PANEL._rotate_preview(original, axis, angle)
        q = preview['target_quaternion']
        q_xyz, q_w = q[:3], q[3]
        expected = (q_w*q_w - q_xyz @ q_xyz) * np.eye(3) + 2 * np.outer(q_xyz, q_xyz)
        x, y, z = q_xyz
        expected += 2 * q_w * np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        np.testing.assert_allclose(preview['target_rotation'], expected)
        np.testing.assert_array_equal(original['target_rotation'], np.eye(3))
        np.testing.assert_array_equal(preview['actual_rotation'], original['actual_rotation'])
        self.assertTrue(preview['_target_preview'])

    def test_callback_failure_is_reported_without_disabling_viewer(self):
        def fail(command):
            raise ValueError('Command queue unavailable')
        self.panel._on_command = fail
        self.assertFalse(self.panel._submit({'kind': 'random'}))
        self.assertIn('Command queue unavailable', self.panel._status_message)
        self.assertFalse(self.panel._disabled)


class PanelRenderTests(unittest.TestCase):
    def test_interactive_history_is_separate_and_ordinary_style_kept(self):
        messages = []
        original_text = PANEL._text
        def record(draw, xy, text, *args, **kwargs):
            messages.append(str(text))
            return original_text(draw, xy, text, *args, **kwargs)
        with patch.object(PANEL, '_text', record):
            image = PANEL.render_pose_panel(snapshot())
            self.assertEqual(image.size, (1000, 740))
            self.assertTrue(any('Goal #7' in message for message in messages))
            self.assertTrue(any(message.startswith('Last goal: SUCCESS') for message in messages))
            self.assertTrue(any(message.startswith('Last episode: TIMEOUT') for message in messages))
            messages.clear()
            PANEL.render_pose_panel(snapshot(interactive=False))
            self.assertFalse(any('Goal #' in message or message.startswith('Last goal:') for message in messages))
            self.assertTrue(any(message.startswith('Shared target-position reference') for message in messages))

    def test_import_does_not_load_tk(self):
        code = ("import importlib.util,sys; "
                f"s=importlib.util.spec_from_file_location('panel', {str(PANEL_PATH)!r}); "
                "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                "m.GoalPosePanel(); assert 'tkinter' not in sys.modules")
        subprocess.run([sys.executable, '-c', code], check=True)

    @unittest.skipUnless(os.environ.get('GOAL_PANEL_TEST_TK'), 'Set GOAL_PANEL_TEST_TK=1 with a display or xvfb-run.')
    def test_real_tk_controls_events_and_changed_goal_cancel_drag(self):
        commands = []
        panel = PANEL.GoalPosePanel(on_command=commands.append)
        try:
            panel.update(snapshot())
            self.assertFalse(panel._disabled)
            self.assertIsNotNone(panel._controls)
            panel._root.update()
            for sequence, x in (('<ButtonPress-1>', 200), ('<B1-Motion>', 230), ('<ButtonRelease-1>', 230)):
                panel._label.event_generate(sequence, x=x, y=250)
                panel._root.update()
            self.assertEqual(len(commands), 1)
            panel._begin_drag(event(200, 250))
            panel._last_render = float('-inf')
            panel.update(snapshot(target_index=8))
            panel._end_drag(event(250, 250))
            self.assertEqual(len(commands), 1)
            self.assertIn('Target changed', panel._status_message)
            panel._last_render = float('-inf')
            panel.update(snapshot(interactive=False))
            self.assertFalse(panel._controls_visible)
        finally:
            panel.close()


if __name__ == '__main__':
    unittest.main()
