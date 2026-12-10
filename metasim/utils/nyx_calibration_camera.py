"""A movable camera marker and optical pose for the interactive Nyx preview."""
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from metasim.utils.nyx_ruler import move_with_keypad


@dataclass
class CalibrationCameraSettings:
    pos: tuple = (-2.7, -1.0, 1.3)
    look_at: tuple = (-2.0, 0.0, 1.1)
    up: tuple = (0., 0., 1.)
    render_fov: tuple = (125., 115.)
    move_speed: float = .25
    turn_speed: float = 45.
    align_with_robot: bool = False

    def __post_init__(self):
        if not isinstance(self.align_with_robot, bool):
            raise ValueError('nyx_preview_calibration_camera.align_with_robot must be true or false')
        for field in ('pos', 'look_at', 'up', 'render_fov'):
            value = np.asarray(getattr(self, field), dtype=float)
            size = 2 if field == 'render_fov' else 3
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f'nyx_preview_calibration_camera.{field} needs {size} finite numbers')
            setattr(self, field, tuple(value))
        if not all(0. < angle < 180. for angle in self.render_fov):
            raise ValueError('Calibration render FOVs must be between 0 and 180 degrees')
        for field in ('move_speed', 'turn_speed'):
            value = float(getattr(self, field))
            if not math.isfinite(value) or value <= 0.:
                raise ValueError(f'nyx_preview_calibration_camera.{field} must be finite and positive')
            setattr(self, field, value)
        forward = np.subtract(self.look_at, self.pos)
        if np.linalg.norm(np.cross(self.up, forward)) < 1e-8:
            raise ValueError('Calibration camera needs a look_at distinct from pos and a nonparallel up vector')


class CalibrationCamera:
    def __init__(self, settings, marker_parts=()):
        self.settings = settings
        self.marker_parts = marker_parts
        self._last_marker_pose = None
        forward = np.subtract(settings.look_at, settings.pos)
        forward /= np.linalg.norm(forward)
        left = np.cross(settings.up, forward)
        left /= np.linalg.norm(left)
        self._initial_rotation = Rotation.from_matrix(np.column_stack((forward, left, np.cross(forward, left))))
        self.reset_pose()

    def set_initial_heading(self, forward):
        x, y = forward[:2]
        if math.hypot(x, y) >= 1e-8:
            self._initial_rotation = Rotation.from_euler('z', math.atan2(y, x))
            self.rotation = self._initial_rotation

    def reset_pose(self):
        self.position = np.array(self.settings.pos)
        self.rotation = self._initial_rotation

    def pose(self):
        return (self.position, self.position + self.rotation.apply([1., 0., 0.]),
                self.rotation.apply([0., 0., 1.]))

    def update(self, held, pressed, dt):
        if 'kp_0' in pressed:
            self.reset_pose()
        else:
            self.rotation = move_with_keypad(self.position, self.rotation, held, dt,
                                             self.settings.move_speed, self.settings.turn_speed)
            roll = ('kp_add' in held) - ('kp_subtract' in held)
            if roll:
                angle = roll * self.settings.turn_speed * min(max(dt, 0.), .1)
                self.rotation *= Rotation.from_euler('x', angle * (.1 if 'control' in held else 1.), degrees=True)
        self.apply_marker()

    def apply_marker(self, *, force=False):
        if not self.marker_parts:
            return
        pos = tuple(self.position)
        x, y, z, w = self.rotation.as_quat()
        quat = (w, x, y, z)
        if force or (pos, quat) != self._last_marker_pose:
            for index, (part, offset) in enumerate(self.marker_parts):
                part_pos = tuple(self.position + self.rotation.apply(offset))
                part.set_quat(quat, relative=False, zero_velocity=False, skip_forward=True)
                part.set_pos(part_pos, relative=False, zero_velocity=False,
                             skip_forward=index < len(self.marker_parts) - 1)
            self._last_marker_pose = pos, quat


def build_calibration_camera(scene, config, *, show_marker):
    settings = CalibrationCameraSettings(**config)
    if not show_marker:
        return CalibrationCamera(settings)

    import genesis as gs

    # Nyx loads GLB entities directly. OBJ would use its legacy vgeom exporter.
    arrow_path = Path(__file__).resolve().parents[1] / 'data' / 'nyx_camera_marker_arrow.glb'
    visual_only = dict(pos=(0., 0., -100.), fixed=True, collision=False)
    # Keep even the arrow tip behind the optical centre to avoid self-occlusion.
    parts = (
        (gs.morphs.Box(size=(.1, .1, .1), **visual_only), (-.1825, 0., 0.), (.04, .16, .85)),
        (gs.morphs.Plane(plane_size=(.1, .1), **visual_only), (-.1825, 0., .0502), (.9, .04, .04)),
        (gs.morphs.Mesh(file=str(arrow_path), align=False, **visual_only), (-.134, 0., 0.), (.95, .72, .07)),
    )
    marker_parts = []
    for morph, offset, color in parts:
        entity = scene.add_entity(
            morph,
            material=gs.materials.Rigid(gravity_compensation=1.),
            surface=gs.surfaces.Emission(color=color),
        )
        marker_parts.append((entity, offset))
    return CalibrationCamera(settings, marker_parts)
