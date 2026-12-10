"""Camera controls preserve the free pose and reproduce the robot optical frame."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from config_run.nyx_preview_controls import PreviewCamera, PreviewWindow
from metasim.cfg.sensors import NyxGaussianSplatCameraCfg
from metasim.utils.camera_projection import make_camera_projection
from metasim.utils.nyx_calibration_camera import CalibrationCamera, CalibrationCameraSettings


class PreviewControlsTest(unittest.TestCase):
    def controller(self, *, preview_fov=None, base_quat=(1., 0., 0., 0.), **kwargs):
        free = NyxGaussianSplatCameraCfg(gaussian_splat_path='fixture.ply',pos=(0,0,1),look_at=(1,0,1),
            fov_vertical=preview_fov)
        robot = NyxGaussianSplatCameraCfg(gaussian_splat_path='fixture.ply',mount_to='g1',mount_link='head',
            mount_pos=(.1,0,0),mount_quat=(2**-.5,2**-.5,0,0))
        link = SimpleNamespace(name='head',get_pos=Mock(return_value=np.array([[1,2,3]])),
                               get_quat=Mock(return_value=np.array([[2**-.5,0,0,2**-.5]])))
        sensor = SimpleNamespace(update_camera_pose=Mock())
        robot_entity = SimpleNamespace(links=[link], get_quat=Mock(return_value=np.array([base_quat])))
        handler = SimpleNamespace(camera_inst_dict={'camera0':sensor},
                                  object_inst_dict={'g1':robot_entity})
        if kwargs.get('calibration') is not None:
            source = make_camera_projection(128, 72, 125, 115)
            projection = source.window(free.width, free.height, free.horizontal_fov, free.vertical_fov)
            handler._nyx_splat = SimpleNamespace(camera_projections={'camera0': projection},
                                                preview_render_sources={'camera0': source})
        return PreviewCamera(handler,free,robot,**kwargs),sensor,link

    def test_preview_fov_can_differ_from_robot_source_config(self):
        control,sensor,_ = self.controller(preview_fov=63.833)
        control.update(set(),{'2'},0)
        self.assertTrue(control.robot_view)
        np.testing.assert_allclose(sensor.update_camera_pose.call_args.kwargs['pos'],[1,2.1,3],atol=1e-12)

    def test_placed_camera_starts_level_with_robot_heading_and_resets_to_it(self):
        x, y, z, w = Rotation.from_euler('xyz', [20., 35., 90.], degrees=True).as_quat()
        settings = CalibrationCameraSettings(align_with_robot=True)
        camera = CalibrationCamera(settings)
        control, _, _ = self.controller(calibration=camera, base_quat=(w, x, y, z))
        control.update(set(), {'c'}, 0)
        position, look_at, up = control.pose()
        np.testing.assert_allclose(position, settings.pos)
        np.testing.assert_allclose(look_at - position, [0., 1., 0.], atol=1e-12)
        np.testing.assert_allclose(up, [0., 0., 1.], atol=1e-12)

        camera.update({'kp_7', 'kp_add'}, set(), .1)
        self.assertFalse(np.allclose(camera.pose()[1], look_at))
        camera.update(set(), {'kp_0'}, 0)
        np.testing.assert_allclose(camera.pose(), (position, look_at, up), atol=1e-12)

    def test_keypad_placement_and_live_fov_are_independent_of_robot_view(self):
        parts = [(Mock(), (-.18, 0., .05)), (Mock(), (-.134, 0., 0.))]
        camera = CalibrationCamera(CalibrationCameraSettings(), parts)
        control, sensor, link = self.controller(calibration=camera)
        self.assertEqual(control.mode, 'TPV')
        initial = camera.position.copy()
        camera.update({'kp_6', 'control'}, set(), .1)
        np.testing.assert_allclose(camera.position - initial, [.0025, 0, 0])
        camera.update({'kp_7', 'kp_add'}, set(), .1)
        for index, (part, offset) in enumerate(parts):
            np.testing.assert_allclose(part.set_pos.call_args.args[0], camera.position + camera.rotation.apply(offset))
            np.testing.assert_allclose(part.set_quat.call_args.args[0], camera.rotation.as_quat()[[3, 0, 1, 2]])
            self.assertEqual(part.set_pos.call_args.kwargs['skip_forward'], index == 0)
        initial_tpv = control.pose()[0]
        link.get_pos.return_value = np.array([[2, 2, 3]])
        np.testing.assert_allclose(control.pose()[0] - initial_tpv, [1, 0, 0])
        control.set_calibration_fov(89.7246, 63.833)
        control.update(set(), {'c'}, 0)
        self.assertEqual(control.mode, 'CALIBRATION CAMERA')
        self.assertEqual(control.projections['camera0'].vertical_fov, 63.833)
        np.testing.assert_allclose(sensor.update_camera_pose.call_args.kwargs['pos'], camera.position)
        control.apply(robot_view=True)
        self.assertIs(control.projections['camera0'], control.base_projection)
        control.apply()
        self.assertIs(control.projections['camera0'], control.calibration_projection)
        control.update(set(), {'c'}, 0)
        self.assertEqual(control.mode, 'TPV')
        self.assertIs(control.projections['camera0'], control.base_projection)
        camera.update(set(), {'kp_0'}, 0)
        np.testing.assert_allclose(camera.position, initial)

    def test_wasd_and_rf_translation_and_diagonal_speed(self):
        for key,direction in [('w',(1,0,0)),('s',(-1,0,0)),('a',(0,1,0)),
                              ('d',(0,-1,0)),('r',(0,0,1)),('f',(0,0,-1))]:
            with self.subTest(key=key):
                control,_,_ = self.controller()
                before = control.free_pos.copy()
                control.update({key},set(),.1)
                np.testing.assert_allclose(control.free_pos-before,np.array(direction)*.1,atol=1e-12)
        control,_,_ = self.controller()
        before = control.free_pos.copy()
        control.update({'w','d','r'},set(),.1)
        self.assertAlmostEqual(np.linalg.norm(control.free_pos-before),.1)

    def test_tpv_navigation_preserves_calibration_pose_and_resumes_after_switch(self):
        camera = CalibrationCamera(CalibrationCameraSettings())
        control, _, _ = self.controller(calibration=camera)
        initial = control.pose()
        placed = tuple(value.copy() for value in camera.pose())

        control.update({'w'}, set(), .1)
        np.testing.assert_allclose(control.pose()[0] - initial[0], .1 * (initial[1] - initial[0]))
        before_height = control.pose()[0]
        control.update({'r', 'shift'}, set(), .1)
        np.testing.assert_allclose(control.pose()[0] - before_height, [0., 0., .3])
        before_turn = control.pose()
        control.update({'q', 'up'}, set(), .1)
        np.testing.assert_allclose(control.pose()[0], before_turn[0])
        self.assertFalse(np.allclose(control.pose()[1], before_turn[1]))
        moved = control.pose()

        control.update(set(), {'c'}, 0)
        for actual, expected in zip(control.pose(), placed):
            np.testing.assert_allclose(actual, expected)
        control.update(set(), {'c'}, 0)
        for actual, expected in zip(control.pose(), moved):
            np.testing.assert_allclose(actual, expected)
        control.update(set(), {'h'}, 0)
        self.assertEqual(control.mode, 'TPV')
        for actual, expected in zip(control.pose(), initial):
            np.testing.assert_allclose(actual, expected)

    def test_turning_pitch_shift_and_stall_limit(self):
        control,_,_ = self.controller(turn_speed=90)
        control.update({'q'},set(),.1)
        np.testing.assert_allclose(control.free_direction,[np.cos(np.pi/20),np.sin(np.pi/20),0],atol=1e-12)
        control.update({'e'},set(),.1)
        np.testing.assert_allclose(control.free_direction,[1,0,0],atol=1e-12)
        before = control.free_pos.copy()
        control.update({'w','shift'},set(),10)
        self.assertAlmostEqual(np.linalg.norm(control.free_pos-before),.3)
        for _ in range(30):
            control.update({'up'},set(),.1)
        self.assertLess(control.free_direction[2],1)
        control.update({'a'},set(),.1)
        self.assertTrue(np.isfinite(control.free_pos).all())

    def test_robot_camera_matches_optical_minus_z_plus_y_and_preserves_free_pose(self):
        control,sensor,link = self.controller()
        control.update({'w'},set(),.1)
        free = tuple(x.copy() for x in control.pose())
        control.update(set(),{'c'},0)
        self.assertTrue(control.robot_view)
        pos,lookat,up = control.pose()
        np.testing.assert_allclose(pos,[1,2.1,3],atol=1e-12)
        np.testing.assert_allclose(lookat,[0,2.1,3],atol=1e-12)
        np.testing.assert_allclose(up,[0,0,1],atol=1e-12)
        control.update({'w','q','r'},set(),.1)
        np.testing.assert_allclose(control.pose()[0],pos,atol=1e-12)
        link.get_pos.return_value = np.array([[4,5,6]])
        control.update(set(),set(),.1)
        np.testing.assert_allclose(control.pose()[0],[4,5.1,6],atol=1e-12)
        control.update(set(),{'tab'},0)
        for actual,expected in zip(control.pose(),free):
            np.testing.assert_allclose(actual,expected,atol=1e-12)
        self.assertFalse(control.robot_view)
        sensor.update_camera_pose.assert_called()

    def test_direct_camera_selection_and_home_reset(self):
        control,_,_ = self.controller()
        control.update({'w'},set(),.1)
        control.update(set(),{'2'},0)
        self.assertTrue(control.robot_view)
        control.update(set(),{'1'},0)
        self.assertFalse(control.robot_view)
        control.update(set(),{'h'},0)
        np.testing.assert_allclose(control.free_pos,[0,0,1])
        for invalid in (0,float('nan'),-1):
            with self.assertRaises(ValueError):
                self.controller(speed=invalid)

    def test_temporary_policy_camera_does_not_change_selected_view_or_free_pose(self):
        control,sensor,_ = self.controller()
        control.update({'w','q'},set(),.1)
        free = tuple(x.copy() for x in control.pose())
        robot = control.pose(robot_view=True)
        control.apply(robot_view=True)
        self.assertFalse(control.robot_view)
        for name,expected in zip(('pos','lookat','up'),robot):
            np.testing.assert_allclose(sensor.update_camera_pose.call_args.kwargs[name],expected)
        control.apply()
        for name,expected in zip(('pos','lookat','up'),free):
            np.testing.assert_allclose(sensor.update_camera_pose.call_args.kwargs[name],expected)
        for actual,expected in zip(control.pose(),free):
            np.testing.assert_allclose(actual,expected)

    def test_window_only_moves_on_held_keys_when_focused_and_consumes_presses(self):
        window = object.__new__(PreviewWindow)
        window.window = object()
        window.pressed = {'c'}
        window.keys = {'w':1,'c':2}
        window.glfw = SimpleNamespace(poll_events=Mock(),FOCUSED=10,PRESS=1,
            KEY_LEFT_SHIFT=3,KEY_RIGHT_SHIFT=4,get_window_attrib=Mock(return_value=True),
            KEY_LEFT_CONTROL=5,KEY_RIGHT_CONTROL=6,
            get_key=lambda win,key: int(key in (1,3)))
        held,pressed = window.poll()
        self.assertEqual(held,{'w','shift'})
        self.assertEqual(pressed,{'c'})
        self.assertEqual(window.poll()[1],set())
        window.glfw.get_window_attrib.return_value = False
        self.assertEqual(window.poll()[0],set())


if __name__ == '__main__':
    unittest.main()
