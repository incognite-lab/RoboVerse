"""Free-flight camera and a focused GLFW window for Nyx-rendered RGB."""
import math

import numpy as np
from scipy.spatial.transform import Rotation


class PreviewCamera:
    def __init__(self, handler, camera, robot_camera, *, speed=1., turn_speed=75., calibration=None):
        self.camera = handler.camera_inst_dict[camera.name]
        self.camera_name = camera.name
        self.free_pos = np.array(camera.pos,dtype=float)
        self.free_direction = np.array(camera.look_at,dtype=float)-self.free_pos
        if np.linalg.norm(self.free_direction) < 1e-8:
            raise ValueError('Preview camera pos and look_at must differ')
        self.free_direction /= np.linalg.norm(self.free_direction)
        self.initial = (self.free_pos.copy(),self.free_direction.copy())
        self.speed,self.turn_speed = float(speed),float(turn_speed)
        if not all(math.isfinite(x) and x > 0 for x in (self.speed,self.turn_speed)):
            raise ValueError('Preview move/turn speeds must be finite and positive')
        # One sensor sees the same scene in both modes: no duplicate splat asset.
        entity_name = robot_camera.mount_to
        entity = handler.object_inst_dict.get(entity_name)
        if entity is None:
            raise ValueError(f'Robot camera entity {entity_name!r} is not in the preview scene')
        self.link = next((link for link in entity.links if link.name == robot_camera.mount_link),None)
        if self.link is None:
            raise ValueError(f'Robot camera link {robot_camera.mount_link!r} does not exist')
        # The preview sensor owns the projection. The robot config supplies its mount.
        self.mount_pos = np.array(robot_camera.mount_pos or (0.05,0.,0.),dtype=float)
        w,x,y,z = robot_camera.mount_quat or (1.,0.,0.,0.)
        self.mount_rotation = Rotation.from_quat([x,y,z,w])
        self.calibration = calibration
        self.view = 'free'
        if calibration is not None:
            runtime = handler._nyx_splat
            self.projections = runtime.camera_projections
            self.source_projection = runtime.preview_render_sources[camera.name]
            self.base_projection = self.calibration_projection = self.projections[camera.name]
            self.tpv_offset = self.free_pos - self._tpv_target()
            distance = np.linalg.norm(self.tpv_offset)
            self.tpv_direction = -self.tpv_offset / distance if distance >= 1e-8 else self.free_direction.copy()
            self.initial_tpv = (self.tpv_offset.copy(), self.tpv_direction.copy())
            self.view = 'tpv'
            if calibration.settings.align_with_robot:
                w, x, y, z = self._first(entity.get_quat(envs_idx=[0]))
                forward = Rotation.from_quat([x, y, z, w]).apply([1., 0., 0.])
                calibration.set_initial_heading(forward)
            calibration.apply_marker(force=True)
        self.apply()

    @property
    def robot_view(self):
        return self.view == 'robot'

    @staticmethod
    def _first(value):
        if hasattr(value,'detach'):
            value = value.detach().cpu().numpy()
        array = np.asarray(value,dtype=float)
        return array[0] if array.ndim > 1 else array

    def _tpv_target(self):
        return self._first(self.link.get_pos(envs_idx=[0])) - np.array([0., 0., .45])

    def pose(self, *, robot_view=None):
        view = self.view if robot_view is None else ('robot' if robot_view else 'free')
        if view == 'calibration':
            return self.calibration.pose()
        if view == 'tpv':
            position = self._tpv_target() + self.tpv_offset
            up = [0., 1., 0.] if np.linalg.norm(self.tpv_direction[:2]) < 1e-8 else [0., 0., 1.]
            return position, position + self.tpv_direction, np.array(up)
        if view == 'free':
            return self.free_pos,self.free_pos+self.free_direction,np.array([0.,0.,1.])
        position = self._first(self.link.get_pos(envs_idx=[0]))
        w,x,y,z = self._first(self.link.get_quat(envs_idx=[0]))
        rotation = Rotation.from_quat([x,y,z,w])
        position = position+rotation.apply(self.mount_pos)
        rotation = rotation*self.mount_rotation
        return position,position+rotation.apply([0.,0.,-1.]),rotation.apply([0.,1.,0.])

    def apply(self, *, robot_view=None):
        if self.calibration is not None:
            use_calibration_fov = robot_view is None and self.view == 'calibration'
            self.projections[self.camera_name] = self.calibration_projection if use_calibration_fov else self.base_projection
        pos,lookat,up = self.pose(robot_view=robot_view)
        self.camera.update_camera_pose(pos=tuple(pos),lookat=tuple(lookat),up=tuple(up))

    def set_calibration_fov(self, horizontal, vertical):
        self.calibration_projection = self.source_projection.window(
            self.base_projection.width, self.base_projection.height, horizontal, vertical,
        )

    def print_calibration(self):
        pos, look_at, up = self.calibration.pose()
        print(f'nyx_preview_calibration_camera:\n'
              f'  pos: {pos.tolist()}\n  look_at: {look_at.tolist()}\n  up: {up.tolist()}\n'
              f'\n# cameras.camera1.params\n'
              f'fov_horizontal: {self.calibration_projection.horizontal_fov:.12g}\n'
              f'fov_vertical: {self.calibration_projection.vertical_fov:.12g}', flush=True)

    def _move_view(self, position, direction, held, dt):
        dt = min(max(float(dt), 0.), .1)  # Limit jumps after a slow render.
        yaw = math.atan2(direction[1], direction[0])
        pitch = math.asin(float(np.clip(direction[2], -1., 1.)))
        turn = math.radians(self.turn_speed) * dt
        yaw += turn * (('q' in held or 'left' in held) - ('e' in held or 'right' in held))
        pitch += turn * (('up' in held) - ('down' in held))
        pitch = np.clip(pitch, -math.radians(89), math.radians(89))
        direction = np.array([math.cos(pitch) * math.cos(yaw),
                              math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        up = np.array([0., 0., 1.])
        right = np.cross(direction, up)
        right /= np.linalg.norm(right)
        move = (direction * (('w' in held) - ('s' in held))
                + right * (('d' in held) - ('a' in held))
                + up * (('r' in held) - ('f' in held)))
        length = np.linalg.norm(move)
        if length > 0:
            position += move / length * self.speed * dt * (3 if 'shift' in held else 1)
        return direction

    def update(self, held, pressed, dt):
        if self.calibration is None:
            if 'c' in pressed or 'tab' in pressed:
                self.view = 'free' if self.robot_view else 'robot'
            selections = {'1': 'free', '2': 'robot'}
        else:
            if 'c' in pressed or 'tab' in pressed:
                self.view = 'tpv' if self.view == 'calibration' else 'calibration'
            selections = {'1': 'tpv', '2': 'calibration', '3': 'robot', '4': 'free'}
        for key, view in selections.items():
            if key in pressed:
                self.view = view
        if 'h' in pressed:
            if self.view == 'tpv':
                self.tpv_offset, self.tpv_direction = (x.copy() for x in self.initial_tpv)
            else:
                self.free_pos, self.free_direction = (x.copy() for x in self.initial)
                self.view = 'free'
        if self.view == 'tpv':
            self.tpv_direction = self._move_view(self.tpv_offset, self.tpv_direction, held, dt)
        elif self.view == 'free':
            self.free_direction = self._move_view(self.free_pos, self.free_direction, held, dt)
        self.apply()
        if 'p' in pressed:
            pos,lookat,up = self.pose()
            print('Preview camera:',dict(mode=self.mode,pos=pos.tolist(),look_at=lookat.tolist(),up=up.tolist()),flush=True)

    @property
    def mode(self):
        if self.calibration is not None:
            return {'tpv': 'TPV', 'calibration': 'CALIBRATION CAMERA',
                    'robot': 'ROBOT HEAD', 'free': 'FREE'}[self.view]
        return 'ROBOT (C: free)' if self.robot_view else 'FREE (C: robot)'


class PreviewWindow:
    """Own the displayed camera image and input instead of Nyx's opaque GUI."""
    def __init__(self, width, height):
        import glfw
        from OpenGL import GL
        self.glfw,self.gl = glfw,GL
        self.window,self.texture = None,None
        if not glfw.init():
            raise RuntimeError('Cannot initialize GLFW; open the preview in a desktop/VNC session')
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR,2)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR,1)
        self.window = glfw.create_window(width,height,'Nyx calibration',None,None)
        if not self.window:
            raise RuntimeError('Cannot open the Nyx calibration window (OpenGL 2.1 required)')
        try:
            glfw.make_context_current(self.window)
            glfw.swap_interval(1)
            self.texture = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D,self.texture)
            GL.glTexParameteri(GL.GL_TEXTURE_2D,GL.GL_TEXTURE_MIN_FILTER,GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D,GL.GL_TEXTURE_MAG_FILTER,GL.GL_LINEAR)
            self.texture_shape = None
            self.pressed = set()
            self.keys = {name:getattr(glfw,'KEY_'+name.upper()) for name in
                         ('w','s','a','d','q','e','r','f','c','tab','1','2','3','4','h','p','g','v','m','f8',
                          'space','left','right','up','down',
                          'kp_0','kp_1','kp_2','kp_3','kp_4','kp_5','kp_6','kp_7','kp_8','kp_9',
                          'kp_add','kp_subtract','kp_divide','kp_multiply','kp_enter','kp_decimal')}
            reverse = {key:name for name,key in self.keys.items()}
            def on_key(window,key,scancode,action,mods):
                if action == glfw.PRESS or (action == glfw.REPEAT and key in
                                            (glfw.KEY_KP_ADD,glfw.KEY_KP_SUBTRACT)):
                    if key == glfw.KEY_ESCAPE:
                        glfw.set_window_should_close(window,True)
                    elif key in reverse:
                        self.pressed.add(reverse[key])
            glfw.set_key_callback(self.window,on_key)
        except BaseException:
            self.close()
            raise

    def poll(self):
        glfw = self.glfw
        glfw.poll_events()
        pressed,self.pressed = self.pressed,set()
        held = set()
        if glfw.get_window_attrib(self.window,glfw.FOCUSED):
            held = {name for name,key in self.keys.items() if glfw.get_key(self.window,key) == glfw.PRESS}
            if any(glfw.get_key(self.window,key) == glfw.PRESS for key in
                   (glfw.KEY_LEFT_SHIFT,glfw.KEY_RIGHT_SHIFT)):
                held.add('shift')
            if any(glfw.get_key(self.window,key) == glfw.PRESS for key in
                   (glfw.KEY_LEFT_CONTROL,glfw.KEY_RIGHT_CONTROL)):
                held.add('control')
        return held,pressed

    @property
    def closed(self):
        return self.glfw.window_should_close(self.window)

    def show(self, rgb, mode):
        if hasattr(rgb,'detach'):
            rgb = rgb.detach().cpu().numpy()
        if rgb.ndim == 4:
            rgb = rgb[0]
        rgb = np.ascontiguousarray(rgb[...,:3],dtype=np.uint8)
        h,w = rgb.shape[:2]
        gl = self.gl
        self.glfw.make_context_current(self.window)
        self.glfw.set_window_title(self.window,f'Nyx | {mode}')
        gl.glBindTexture(gl.GL_TEXTURE_2D,self.texture)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT,1)
        if self.texture_shape != (h,w):
            gl.glTexImage2D(gl.GL_TEXTURE_2D,0,gl.GL_RGB,w,h,0,gl.GL_RGB,gl.GL_UNSIGNED_BYTE,rgb)
            self.texture_shape = (h,w)
        else:
            gl.glTexSubImage2D(gl.GL_TEXTURE_2D,0,0,0,w,h,gl.GL_RGB,gl.GL_UNSIGNED_BYTE,rgb)
        fw,fh = self.glfw.get_framebuffer_size(self.window)
        gl.glViewport(0,0,fw,fh)
        gl.glClearColor(.04,.04,.04,1.)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        ratio = min(fw/w,fh/h)
        vw,vh = int(w*ratio),int(h*ratio)
        gl.glViewport((fw-vw)//2,(fh-vh)//2,vw,vh)
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadIdentity()
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        gl.glEnable(gl.GL_TEXTURE_2D)
        gl.glBegin(gl.GL_QUADS)
        for uv,xy in [((0,1),(-1,-1)),((1,1),(1,-1)),((1,0),(1,1)),((0,0),(-1,1))]:
            gl.glTexCoord2f(*uv)
            gl.glVertex2f(*xy)
        gl.glEnd()
        gl.glDisable(gl.GL_TEXTURE_2D)
        self.glfw.swap_buffers(self.window)

    def close(self):
        if self.window:
            self.glfw.make_context_current(self.window)
            if self.texture is not None:
                self.gl.glDeleteTextures([self.texture])
                self.texture = None
            self.glfw.destroy_window(self.window)
            self.window = None
        # Do not terminate GLFW globally: Genesis/Nyx may still own windows.
