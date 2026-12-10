from __future__ import annotations

import genesis as gs
import numpy as np
import torch
import random
gs.init(backend=gs.gpu,logging_level=gs._logging.WARNING)  # TODO: add option for cpu

import genesis.utils.geom as gu
from genesis.engine.entities.rigid_entity import RigidEntity, RigidJoint
from genesis.vis.camera import Camera
from loguru import logger as log


from metasim.cfg.sensors import PinholeCameraCfg, NyxGaussianSplatCameraCfg, GyroSensorCfg, CommandCfg
from metasim.cfg.objects import ArticulationObjCfg, PrimitiveCubeCfg, PrimitiveSphereCfg, RigidObjCfg, _FileBasedMixin
from metasim.cfg.scenario import ScenarioCfg
from metasim.queries.base import BaseQueryType
from metasim.sim import BaseSimHandler, GymEnvWrapper
from metasim.types import Action, EnvState
from metasim.utils.collision_filter import apply_genesis_link_self_collision_filter
from metasim.utils.state import CameraState, ObjectState, RobotState, TensorState

from .gaussian_splat import (
    NyxGaussianSplatRuntime,
    patch_nyx_rigid_solver_compat,
    prepare_urdfs_for_nyx,
)

# Apply IGL compatibility patch
try:
    import genesis.engine.entities.rigid_entity.rigid_geom as _rigid_geom_module
    import igl as _igl

    _original_compute_sd = _rigid_geom_module.RigidGeom._compute_sd

    def _patched_compute_sd(self, query_points):
        """Patched version that handles different IGL return values"""
        result = _igl.signed_distance(query_points, self._sdf_verts, self._sdf_faces)
        if isinstance(result, tuple):
            return result[0] if len(result) > 0 else None
        return result

    _rigid_geom_module.RigidGeom._compute_sd = _patched_compute_sd
except Exception:
    pass


class GenesisHandler(BaseSimHandler):
    def __init__(self, scenario: ScenarioCfg, optional_queries: dict[str, BaseQueryType] | None = None):

        super().__init__(scenario, optional_queries)
        self._actions_cache: list[Action] = []
        self.object_inst_dict: dict[str, RigidEntity] = {}
        self.camera_inst_dict: dict[str, Camera] = {}
        self.camera_debug_markers: dict[str, dict[str, object]] = {}
        self._nyx_splat = NyxGaussianSplatRuntime()
        self._camera_states_cache = None
        self.cached_top_offsets: dict[str, torch.Tensor] = {}
        self._cache_joint_names: dict[str, list[str]] = {}

    def launch(self) -> None:
        show_viewer = not self.headless
        print(show_viewer," show_viewer")
        # zde změna ve vypisování logů - genesis je moc hlučný (nevypisujíse info logy ani debug)
        self.scene_inst = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=self.scenario.sim_params.dt if self.scenario.sim_params.dt is not None else 1 / 100,
                substeps=1,
            ),  # TODO: substeps > 1 doesn't work
            # Link-level masks below narrow this global switch before build.
            # This retains useful upper-body contacts without enabling the
            # full quadratic set of robot link pairs.
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=bool(self.robot.enabled_self_collisions),
                # Parent-child contacts are both physically unhelpful and a
                # needless broad-phase cost for articulated arms.
                enable_adjacent_collision=False,
            ),
            vis_options=gs.options.VisOptions(n_rendered_envs=self.scenario.num_envs),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(3.5, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
            ),
            renderer=gs.renderers.Rasterizer(),
            show_viewer=show_viewer,
        )
        #print(not self.headless)
        prepare_urdfs_for_nyx(self.robot, self.scenario.objects, self.cameras)
        ## Add ground
        # Visuals and collisions are independent. An invisible floor must
        # remain a real collider; fail startup if creating it ever fails.
        self.ground_inst = self.scene_inst.add_entity(
            gs.morphs.Plane(visualization=self.scenario.render_ground,collision=True)
        )
        ## Add robot
        self.robot_inst: RigidEntity = self.scene_inst.add_entity(
            gs.morphs.URDF(
                file=self.robot.urdf_path,
                merge_fixed_links=self.robot.collapse_fixed_joints,
                fixed=self.robot.fix_base_link,
            ),
            material=gs.materials.Rigid(gravity_compensation=1 if not self.robot.enabled_gravity else 0),
        )
        self.object_inst_dict[self.robot.name] = self.robot_inst

        self_collision_patterns = getattr(self.robot, "self_collision_link_patterns", None)
        if self.robot.enabled_self_collisions and self_collision_patterns:
            enabled_links, enabled_geoms = apply_genesis_link_self_collision_filter(
                self.robot_inst, self_collision_patterns
            )
            log.info(
                "Genesis self-collision filter: {} links / {} geoms enabled for robot '{}'",
                enabled_links,
                enabled_geoms,
                self.robot.name,
            )

        log.info(f"robot: {self.robot_inst}")

        ## Add objects
        for obj in self.scenario.objects:
            if isinstance(obj, _FileBasedMixin):
                if isinstance(obj.scale, tuple) or isinstance(obj.scale, list):
                    obj.scale = obj.scale[0]
                    log.warning(
                        f"Genesis does not support different scaling for each axis for {obj.name}, using scale={obj.scale}"
                    )
            if isinstance(obj, PrimitiveCubeCfg):
                obj_inst = self.scene_inst.add_entity(
                    gs.morphs.Box(size=obj.size), surface=gs.surfaces.Default(color=obj.color)
                )
            elif isinstance(obj, PrimitiveSphereCfg):
                obj_inst = self.scene_inst.add_entity(
                    gs.morphs.Sphere(radius=obj.radius), surface=gs.surfaces.Default(color=obj.color)
                )
            elif isinstance(obj, RigidObjCfg):
                obj_inst = self.scene_inst.add_entity(
                    gs.morphs.URDF(file=obj.urdf_path, fixed=obj.fix_base_link, scale=obj.scale),
                )
            elif isinstance(obj, ArticulationObjCfg):
                obj_inst = self.scene_inst.add_entity(
                    gs.morphs.URDF(file=obj.urdf_path, fixed=obj.fix_base_link, scale=obj.scale, merge_fixed_links=obj.colapse_fixed_joints, batch_fixed_verts=obj.batch_fixed_verts),

                )
            else:
                raise NotImplementedError(f"Object type {type(obj)} not supported")
            self.object_inst_dict[obj.name] = obj_inst

        # Calibration-only geometry stays out of task observations/snapshots.
        self._nyx_ruler = None
        ruler_config = getattr(self.scenario,'nyx_preview_ruler',None)
        if ruler_config:
            from metasim.utils.nyx_ruler import build_ruler
            self._nyx_ruler = build_ruler(self.scene_inst,ruler_config)
        self._nyx_calibration_camera = None
        calibration_config = getattr(self.scenario, 'nyx_preview_calibration_camera', None)
        calibration_name = getattr(self.scenario, 'nyx_preview_camera_name', None)

        # ## Add cameras
        # for camera in self.cameras:
        #     camera_inst = self.scene_inst.add_camera(
        #         res=(camera.width, camera.height),
        #         pos=camera.pos,
        #         lookat=camera.look_at,
        #         fov=camera.vertical_fov,
        #     )
        #     self.camera_inst_dict[camera.name] = camera_inst
        ## Add cameras
        for camera in self.cameras:
            mount_entity = None
            mount_link = None

            attached_obj_name = getattr(camera, "mount_to", None)
            attached_link_name = getattr(camera, "mount_link", None)
            if isinstance(camera, NyxGaussianSplatCameraCfg) and camera.debug_detach_from_mount:
                attached_obj_name = None
                attached_link_name = None

            if attached_obj_name and attached_obj_name in self.object_inst_dict:
                mount_entity = self.object_inst_dict[attached_obj_name]
                # Získáme lokální offsety
                pos = getattr(camera, "mount_pos", (0.05, 0.0, 0.0))
                quat = getattr(camera, "mount_quat", (1.0, 0.0, 0.0, 0.0))

                for link in mount_entity.links:
                    if link.name == attached_link_name:
                        mount_link = link
                        break

            if isinstance(camera, NyxGaussianSplatCameraCfg):
                render_fov = None
                if (calibration_config is not None and self._nyx_calibration_camera is None
                        and calibration_name in (None, camera.name)):
                    from metasim.utils.nyx_calibration_camera import build_calibration_camera
                    self._nyx_calibration_camera = build_calibration_camera(
                        self.scene_inst, calibration_config, show_marker=camera.render_sim_geometry,
                    )
                    render_fov = self._nyx_calibration_camera.settings.render_fov
                camera_inst = self._nyx_splat.make_camera(
                    self.scene_inst,
                    camera,
                    mount_entity,
                    mount_link,
                    robot=self.robot,
                    objects=self.scenario.objects,
                    calibration_light_intensity=self._nyx_ruler.settings.light_intensity if self._nyx_ruler else 0.,
                    preview_render_fov=render_fov,
                )
                if mount_link is not None:
                    self._add_camera_debug_marker(
                        camera.name,
                        mount_link,
                        getattr(camera, "mount_pos", None) or (0.05, 0.0, 0.0),
                        getattr(camera, "mount_quat", None) or (1.0, 0.0, 0.0, 0.0),
                    )
                log.info(f"Nyx Gaussian splat camera '{camera.name}' added")
            elif mount_entity and mount_link:
                camera_inst = self.scene_inst.add_camera(
                    res=(camera.width, camera.height),
                    fov=camera.vertical_fov,
                )

                # --- OPRAVA: Převod pos a quat na 4x4 matici (offset_T) ---
                pos_t = torch.tensor(pos, dtype=gs.tc_float, device=gs.device)
                quat_t = torch.tensor(quat, dtype=gs.tc_float, device=gs.device)

                # Vytvoření 4x4 offset matice
                offset_T = gu.trans_quat_to_T(pos_t, quat_t)

                # Připojení kamery pomocí matice
                camera_inst.attach(mount_link, offset_T=offset_T)
                self._add_camera_debug_marker(camera.name, mount_link, pos, quat)

                log.info(f"Camera '{camera.name}' attached to {attached_obj_name}::{attached_link_name}")
            else:
                # Statická kamera
                camera_inst = self.scene_inst.add_camera(
                    res=(camera.width, camera.height),
                    pos=camera.pos,
                    lookat=camera.look_at,
                    fov=camera.vertical_fov,
                )

            self.camera_inst_dict[camera.name] = camera_inst


        self.scene_inst.build(
            n_envs=self.scenario.num_envs, env_spacing=(self.scenario.env_spacing, self.scenario.env_spacing)
        )
        self._apply_robot_actuator_properties()
        log.info(
            "Genesis rigid-body configuration: self collisions={}, link filter={} (from robot config)",
            bool(self.robot.enabled_self_collisions),
            getattr(self.robot, "self_collision_link_patterns", None),
        )
        if any(isinstance(camera, NyxGaussianSplatCameraCfg) and camera.render_sim_geometry for camera in self.cameras):
            patch_nyx_rigid_solver_compat(self.scene_inst)
        self._previous_dof_pos_target: dict[str, torch.Tensor] = {}
        self._previous_dof_vel_target: dict[str, torch.Tensor] = {}

        self._build_link_map()

    def _actuated_dof_indices(self, obj_name: str) -> list[int]:
        """Return local DOF indices in the same order as ``get_joint_names``."""
        cache_key = f"_dof_idx_local_{obj_name}"
        if hasattr(self, cache_key):
            return getattr(self, cache_key)

        obj_inst = self.object_inst_dict[obj_name]
        try:
            base_joint_name = obj_inst.base_joint.name
        except (AttributeError, IndexError):
            # A fixed-base Genesis entity may not expose a base joint at all.
            base_joint_name = None
        dof_idx_local = []
        for joint in obj_inst.joints:
            indices = joint.dofs_idx_local
            if (
                len(indices) > 0
                and indices[0] is not None
                and joint.name != base_joint_name
                and joint.name != "root_joint"
            ):
                dof_idx_local.append(indices[0])
        setattr(self, cache_key, dof_idx_local)
        return dof_idx_local

    @staticmethod
    def _first_property_row(values: torch.Tensor) -> torch.Tensor:
        """Normalize a global/per-environment Genesis property to one row."""
        values = values.detach().cpu()
        return values[0] if values.ndim > 1 else values

    def _apply_robot_actuator_properties(self) -> None:
        """Apply configured PD gains and torque limits after Genesis is built.

        Genesis does not import :class:`BaseActuatorCfg` by itself. Position
        targets therefore used Genesis/URDF defaults before this explicit
        setup, even though stiffness and damping were present in the MetaSim
        robot configuration.
        """
        joint_names = self.get_joint_names(self.robot.name, sort=False)
        dof_indices = self._actuated_dof_indices(self.robot.name)
        if len(joint_names) != len(dof_indices):
            raise RuntimeError(
                f"Genesis joint/DOF mapping mismatch for {self.robot.name}: "
                f"{len(joint_names)} joints, {len(dof_indices)} DOFs"
            )

        joint_to_dof = dict(zip(joint_names, dof_indices))
        missing_actuators = [name for name in joint_names if name not in self.robot.actuators]
        if missing_actuators:
            log.warning(
                "No actuator configuration for Genesis joints: {}",
                ", ".join(missing_actuators),
            )

        def configured(property_name: str):
            names, indices, values = [], [], []
            for name in joint_names:
                actuator = self.robot.actuators.get(name)
                value = getattr(actuator, property_name, None) if actuator is not None else None
                if value is not None:
                    names.append(name)
                    indices.append(joint_to_dof[name])
                    values.append(float(value))
            return names, indices, values

        _, kp_indices, kp_values = configured("stiffness")
        _, kd_indices, kd_values = configured("damping")
        if kp_indices:
            self.robot_inst.set_dofs_kp(kp_values, dofs_idx_local=kp_indices)
        if kd_indices:
            self.robot_inst.set_dofs_kv(kd_values, dofs_idx_local=kd_indices)

        torque_names, torque_indices, torque_values = configured("torque_limit")
        configured_torque = set(torque_names)
        for name in joint_names:
            if name in configured_torque:
                continue
            value = getattr(self.robot, "torque_limits", {}).get(name)
            if value is not None:
                torque_indices.append(joint_to_dof[name])
                torque_values.append(float(value))
        if torque_indices:
            self.robot_inst.set_dofs_force_range(
                [-value for value in torque_values],
                torque_values,
                dofs_idx_local=torque_indices,
            )

        # Read the values back from Genesis. This is deliberately logged once
        # at launch so the output shows what the simulator actually received.
        all_kp = self._first_property_row(self.robot_inst.get_dofs_kp(dofs_idx_local=dof_indices))
        all_kd = self._first_property_row(self.robot_inst.get_dofs_kv(dofs_idx_local=dof_indices))
        force_lower, force_upper = self.robot_inst.get_dofs_force_range(dofs_idx_local=dof_indices)
        force_lower = self._first_property_row(force_lower)
        force_upper = self._first_property_row(force_upper)
        self.applied_actuator_properties = {
            name: {
                "dof_index": int(dof_index),
                "kp": float(all_kp[i]),
                "kd": float(all_kd[i]),
                "force_lower": float(force_lower[i]),
                "force_upper": float(force_upper[i]),
            }
            for i, (name, dof_index) in enumerate(zip(joint_names, dof_indices))
        }
        rows = ["joint | dof | Kp | Kd | force range [Nm]"]
        for name in joint_names:
            values = self.applied_actuator_properties[name]
            rows.append(
                f"{name} | {values['dof_index']} | {values['kp']:.3f} | "
                f"{values['kd']:.3f} | [{values['force_lower']:.3f}, {values['force_upper']:.3f}]"
            )
        log.info("Genesis actuator properties applied (printed once):\n{}", "\n".join(rows))

    def _add_camera_debug_marker(self, camera_name: str, mount_link, local_pos, local_quat) -> None:
        """Register a viewer-only camera origin and -Z viewing-direction marker."""
        self.camera_debug_markers[camera_name] = {
            # Debug meshes can only be created after scene.build(), so they
            # are initialized lazily in _update_camera_debug_marker().
            "origin": None,
            "direction_arrow": None,
            "link": mount_link,
            "local_pos": tuple(float(v) for v in local_pos),
            "local_quat": tuple(float(v) for v in local_quat),
        }

    def _update_camera_debug_marker(self, camera_name: str, env_ids: list[int] | None = None) -> None:
        marker = self.camera_debug_markers.get(camera_name)
        if marker is None:
            return

        link = marker["link"]
        # Viewer debug meshes are not simulation entities and therefore do
        # not receive Genesis' per-environment render offset automatically.
        # Visualize env 0, which is the environment shown by the viewer.
        link_pos = link.get_pos(envs_idx=[0])
        link_quat = link.get_quat(envs_idx=[0])
        link_T = gu.trans_quat_to_T(link_pos, link_quat)
        local_pos = torch.tensor(marker["local_pos"], dtype=gs.tc_float, device=gs.device)
        local_quat = torch.tensor(marker["local_quat"], dtype=gs.tc_float, device=gs.device)
        camera_T = torch.matmul(link_T, gu.trans_quat_to_T(local_pos, local_quat))

        camera_pos = camera_T[:, :3, 3]
        # Attached Nyx cameras look along local -Z (with local +Y as up).
        forward = -camera_T[:, :3, 2]

        # Genesis debug arrows point along local +Z, so rotate +Z onto camera -Z.
        # A 180-degree rotation around local Y keeps this a proper rotation.
        arrow_to_camera = camera_T.new_tensor(
            ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
        )
        viewer_offset = torch.as_tensor(
            self.scene_inst.envs_offset[0], dtype=gs.tc_float, device=gs.device
        )
        viewer_pos = camera_pos[0] + viewer_offset
        origin_T = camera_T[0].detach().cpu().numpy()
        origin_T[:3, 3] = viewer_pos.detach().cpu().numpy()
        arrow_T = origin_T.copy()
        arrow_T[:3, :3] = (
            torch.matmul(camera_T[0, :3, :3], arrow_to_camera).detach().cpu().numpy()
        )

        if marker["origin"] is None:
            marker["origin"] = self.scene_inst.draw_debug_sphere(
                viewer_pos, radius=0.01, color=(1.0, 0.0, 0.0, 1.0)
            )
            marker["direction_arrow"] = self.scene_inst.draw_debug_arrow(
                viewer_pos, vec=0.20 * forward[0], radius=0.004, color=(1.0, 0.85, 0.0, 1.0)
            )
        else:
            self.scene_inst.update_debug_objects(
                (marker["origin"], marker["direction_arrow"]),
                (origin_T, arrow_T),
            )


    def _build_link_map(self):
        """
        Vytvoří slovník, který mapuje globální index linku (int) na dvojici (název_objektu, název_linku).
        Toto je nutné, protože Genesis vrací kolize jen jako čísla.
        """
        self.global_link_map = {}

        # Projdeme všechny objekty, které jsme si uložili
        for obj_name, entity in self.object_inst_dict.items():
            if isinstance(entity, RigidEntity):
                for link in entity.links:
                    # link.idx je globální index v solveru pro první environment (env 0)
                    if hasattr(link, 'idx'):
                        self.global_link_map[link.idx] = (obj_name, link.name)

        # Zjistíme celkový počet rigidních těles v jednom prostředí pro výpočet offsetů u n_envs > 1
        # (Pokud máte jen 1 env, není to kritické, ale pro batching je to nutné)
        try:
            # Tohle je heuristika, najdeme nejvyšší index a přičteme 1
            max_idx = max(self.global_link_map.keys()) if self.global_link_map else 0
            self.num_bodies_per_env = max_idx + 1
        except Exception:
            self.num_bodies_per_env = 1000 # Fallback

    def get_contact(self, contact_data: dict) -> list[dict]:
        """
        Zpracuje surová data z get_contacts() a vrátí seznam slovníků s informacemi o kolizích.
        Přidává informace o síle kontaktu.
        """
        if contact_data is None:
            return []

        readable_collisions = []

        # Přesun dat na CPU
        link_a = contact_data['link_a'].cpu().numpy()
        link_b = contact_data['link_b'].cpu().numpy()
        valid_mask = contact_data['valid_mask'].cpu().numpy()

        # --- NOVÉ: Získání sil ---
        # Genesis vrací tensor 'force' o rozměrech [n_envs, max_contacts, 3]
        if 'force_b' in contact_data:
            raw_forces = contact_data['force_b'].cpu().numpy()
        else:
            # Fallback pro případ, že solver síly nevrací (např. jen detekce kolizí)
            raw_forces = np.zeros((*link_a.shape, 3))

        # Získáme indexy, kde je kolize platná
        env_indices, contact_indices = np.where(valid_mask)

        # Iterujeme pouze přes aktivní kolize
        for env_id, i in zip(env_indices, contact_indices):

            # Získáme raw indexy
            idx_a_raw = int(link_a[env_id, i])
            idx_b_raw = int(link_b[env_id, i])

            # Přepočet na základní index
            base_idx_a = idx_a_raw % self.num_bodies_per_env
            base_idx_b = idx_b_raw % self.num_bodies_per_env

            def resolve_name(idx):
                if idx == 0:
                    return "World", "Ground"
                return self.global_link_map.get(idx, (f"Unknown_{idx}", "unknown"))

            obj_a, link_name_a = resolve_name(base_idx_a)
            obj_b, link_name_b = resolve_name(base_idx_b)

            # Ignorování self-collision
            if obj_a == obj_b:
                continue

            # --- ZPRACOVÁNÍ SÍLY ---
            # Získáme vektor síly pro tento konkrétní kontakt
            force_vec = raw_forces[env_id, i] # shape (3,)
            force_magnitude = np.linalg.norm(force_vec)

            # Vytvoření slovníku
            collision_entry = {
                "env_id": int(env_id),
                "body_a": obj_a,
                "link_a": link_name_a,
                "body_b": obj_b,
                "link_b": link_name_b,
                "formatted": f"{obj_a}::{link_name_a} <-> {obj_b}::{link_name_b}",
                "force": float(force_magnitude),      # Skalární velikost
                "force_vec": force_vec.tolist()       # Vektor [x, y, z]
            }

            readable_collisions.append(collision_entry)

        return readable_collisions





    def _get_states(self, env_ids: list[int] | None = None) -> list[EnvState]:
        # All fresh physics-state reads, including resets at the same scene.t,
        # invalidate the deferred camera snapshot.
        self._camera_states_cache = None
        extra = {
            "global_link_map": self.global_link_map,
            "num_bodies_per_env": self.num_bodies_per_env,
        }
        select_contact_envs = env_ids is not None
        if env_ids is None:
            env_ids = list(range(self.num_envs))
        object_states = {}
        for obj in self.objects:
            obj_inst = self.object_inst_dict[obj.name]
            joints_names_arr = np.array(self.get_joint_names(obj.name))
            if isinstance(obj, ArticulationObjCfg):
                #joint_reindex = self.get_joint_reindex(obj.name)
                state = ObjectState(
                    root_state=torch.cat(
                        [
                            obj_inst.get_pos(envs_idx=env_ids),
                            obj_inst.get_quat(envs_idx=env_ids),
                            obj_inst.get_vel(envs_idx=env_ids),
                            obj_inst.get_ang(envs_idx=env_ids),
                        ],
                        dim=-1,
                    ),
                    joint_names=joints_names_arr,
                    body_names=self.get_body_names(obj.name),
                    body_state=self.get_body_states(obj.name, envs_idx=env_ids),
                    joint_pos=obj_inst.get_dofs_position(envs_idx=env_ids),#[:, joint_reindex],
                    joint_vel=obj_inst.get_dofs_velocity(envs_idx=env_ids),#[:, joint_reindex],
                )
            else:
                state = ObjectState(
                    root_state=torch.cat(
                        [
                            obj_inst.get_pos(envs_idx=env_ids),
                            obj_inst.get_quat(envs_idx=env_ids),
                            obj_inst.get_vel(envs_idx=env_ids),
                            obj_inst.get_ang(envs_idx=env_ids),
                        ],
                        dim=-1,
                    ),
                )
            #print(obj_inst.control_dofs_force())
            object_states[obj.name] = state

        robot_states = {}
        for obj in [self.robot]:

            joints_names_arr = np.array(self.get_joint_names(obj.name))
            #joints_names_reindexed = joints_names_arr[joint_reindex].tolist()
            obj_inst = self.object_inst_dict[obj.name]
            # get_contacts returns all environments; select the same rows as
            # joint/body state, including reordered or partial reset batches.
            raw_contact = obj_inst.get_contacts()
            if select_contact_envs:
                raw_contact = {key: value[env_ids] for key, value in raw_contact.items()}
            #readable_contacts = self.get_contact(raw_contact)
            if self._previous_dof_pos_target is None or obj.name not in self._previous_dof_pos_target:
                self._previous_dof_pos_target[obj.name] = torch.zeros_like(obj_inst.get_dofs_position(envs_idx=env_ids))
            joint_reindex = self.get_joint_reindex(obj.name)
            if obj_inst.base_link.is_fixed:
                joint_pos = obj_inst.get_dofs_position(envs_idx=env_ids)
                joint_vel = obj_inst.get_dofs_velocity(envs_idx=env_ids)
            else:
                joint_pos = obj_inst.get_dofs_position(envs_idx=env_ids)[:, 6:] # pokud není fixní, první 6 DOF jsou pro base link, takže je ignorujeme
                joint_vel = obj_inst.get_dofs_velocity(envs_idx=env_ids)[:, 6:]
            state = RobotState(
                root_state=torch.cat(
                    [
                        obj_inst.get_pos(envs_idx=env_ids),
                        obj_inst.get_quat(envs_idx=env_ids),
                        obj_inst.get_vel(envs_idx=env_ids),
                        obj_inst.get_ang(envs_idx=env_ids),
                    ],
                    dim=-1,
                ),
                joint_names=joints_names_arr,
                body_names=self.get_body_names(obj.name),
                body_state=self.get_body_states(obj.name, envs_idx=env_ids),
                joint_pos=joint_pos,
                joint_vel=joint_vel,
                joint_pos_target=self._previous_dof_pos_target[obj.name],
                joint_effort_target=self._get_effort_targets(),
                contact=raw_contact,
                joint_vel_target=None # TODO




                # if self._get_control_mode(obj.name) == "effort"
                # else None,
            )
            robot_states[obj.name] = state

        camera_states = (
            {} if self.scenario.defer_camera_rendering else self.get_camera_states(env_ids)
        )
        sensors = {}
        for sensor in self.scenario.sensors:
            if isinstance(sensor, GyroSensorCfg):
                gyro_data = sensor.get_data(robot_states,envs_ids=env_ids)  # shape (num_envs, 3)
                gyro_tensor = torch.tensor(gyro_data, dtype=torch.float32).unsqueeze(0)
                sensors[sensor.name] = gyro_tensor
            elif isinstance(sensor, CommandCfg):
                command_data = sensor.get_command()
                #command_tensor = torch.tensor(command_data, dtype=torch.float32).unsqueeze(1)
                sensors[sensor.name] = command_data
            else:
                log.warning(f"Unknown sensor type: {sensor.cfg_type}, skipping...")

        return TensorState(objects=object_states, robots=robot_states, cameras=camera_states, sensors=sensors, extras=extra)


    def get_camera_states(self, env_ids=None):
        """Render the current state once, after physics/checker/reset processing.

        Deferred mode deliberately returns no images from get_states(). The
        image consumer calls this method, which refreshes physics first if
        needed and reuses the image until the next physics-state invalidation.
        """
        if self.scenario.defer_camera_rendering:
            self.get_states()
            if self._camera_states_cache is not None:
                return self._camera_states_cache
            # A reset can change geometry without advancing scene.t. Bypass
            # the visualizer's timestamp cache before Nyx reads transforms.
            self.scene_inst.visualizer.update_visual_states(force_render=True)
        if env_ids is None:
            env_ids = list(range(self.num_envs))
        camera_states = {}
        for camera in self.cameras:
            camera_inst = self.camera_inst_dict[camera.name]

            if isinstance(camera, NyxGaussianSplatCameraCfg):
                if camera.render_sim_geometry:
                    patch_nyx_rigid_solver_compat(self.scene_inst, camera_inst)
                else:
                    self._nyx_splat.step_standalone_scene(camera.name, self.object_inst_dict, camera_inst)
                self._update_camera_debug_marker(camera.name, env_ids)
                camera_inst._stale = True
                rgb = camera_inst.read().rgb
                rgb = self._nyx_splat.project_camera_rgb(camera.name, rgb)
                self._nyx_splat.show_debug_frame(camera_inst, camera, rgb)
                if rgb.dim() == 3:
                    rgb = rgb.unsqueeze(0)
                if camera.render_sim_geometry and rgb.shape[0] != self.num_envs:
                    raise RuntimeError(
                        f"Nyx camera '{camera.name}' returned {rgb.shape[0]} env frame(s), "
                        f"but scenario.num_envs={self.num_envs}. "
                        "For parallel visual training, render_sim_geometry=true must return one RGB frame per env."
                    )
                if not camera.render_sim_geometry and self.num_envs > 1 and rgb.shape[0] != self.num_envs:
                    log.warning(
                        f"Nyx standalone camera '{camera.name}' returned {rgb.shape[0]} frame(s) for "
                        f"num_envs={self.num_envs}; standalone mode is intended for single-env debug/eval."
                    )
                state = CameraState(
                    rgb=rgb,
                    depth=None,
                )
                camera_states[camera.name] = state
                continue

            if getattr(camera_inst, "_attached_link", None) is not None:
                camera_inst.move_to_attach()

                self._update_camera_debug_marker(camera.name, env_ids)

            # Render obrazu
            rgb, depth, _, _ = camera_inst.render(depth=True)

            state = CameraState(
                rgb=torch.from_numpy(rgb.copy()).unsqueeze(0).repeat_interleave(self.num_envs, dim=0),
                depth=torch.from_numpy(depth.copy()).unsqueeze(0).repeat_interleave(self.num_envs, dim=0),
            )
            camera_states[camera.name] = state
        self._camera_states_cache = camera_states
        return camera_states

    def get_body_names(self, obj_name: str, sort: bool = False) -> list[str]:
        if isinstance(self.object_dict[obj_name], ArticulationObjCfg):
            links = self.object_inst_dict[obj_name].links
            body_names = [b.name for b in links]
            if sort:
                body_names.sort()
            return body_names
        else:
            return []

    def get_body_states(self, obj_name: str, envs_idx: list[int] | None = None) -> torch.Tensor | None:
        if isinstance(self.object_dict[obj_name], ArticulationObjCfg):
            entity = self.object_inst_dict[obj_name]
            # Entity getters preserve entity.links order and the same reference
            # frames as the individual link getters, with four batched reads
            # instead of four reads (and GPU launches) for every link.
            pos = entity.get_links_pos(envs_idx=envs_idx)
            quat = entity.get_links_quat(envs_idx=envs_idx)
            vel = entity.get_links_vel(envs_idx=envs_idx)
            ang = entity.get_links_ang(envs_idx=envs_idx)
            # Concatenate along last dimension: [pos, quat, vel, ang] -> [3+4+3+3=13]
            body_states = torch.cat([pos, quat, vel, ang], dim=-1)                        # [num_envs, n_links, 13]
            return body_states
        else:
            return None

    @staticmethod
    def _state_value_tensor(value, *, device: torch.device) -> torch.Tensor:
        """Convert one legacy EnvState value without routing through NumPy."""
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    @classmethod
    def _state_vector_or_zeros(cls, row, keys: tuple[str, ...], *, device: torch.device) -> torch.Tensor:
        for key in keys:
            value = row.get(key)
            if value is not None:
                return cls._state_value_tensor(value, device=device)
        return torch.zeros(3, dtype=torch.float32, device=device)

    def pack_state_batch(self, states: list[EnvState]) -> dict[str, dict[str, torch.Tensor]]:
        """Pack legacy nested states once into batched tensors on the sim GPU.

        The returned representation is reusable.  Chairman uses it for its
        stage-0 template and snapshot banks, so the nested dictionaries are
        not traversed on every reset.
        """
        if not states:
            raise ValueError("Cannot pack an empty state batch")

        states_flat = [state["objects"] | state["robots"] for state in states]
        packed: dict[str, dict[str, torch.Tensor]] = {}
        for obj in self.objects + [self.robot]:
            obj_name = obj.name
            if any(obj_name not in state for state in states_flat):
                # Fixed scenery is often intentionally absent from curriculum
                # snapshots and does not need to be rewritten during reset.
                continue

            rows = [state[obj_name] for state in states_flat]
            pos = torch.stack(
                [self._state_value_tensor(row["pos"], device=self.device) for row in rows]
            )
            quat = torch.stack(
                [self._state_value_tensor(row["rot"], device=self.device) for row in rows]
            )
            quat = quat / torch.linalg.vector_norm(quat, dim=1, keepdim=True).clamp_min(1.0e-8)

            entity = {"pos": pos, "quat": quat}
            obj_inst = self.object_inst_dict[obj_name]
            valid_joints = [joint for joint in obj_inst.joints if joint.name != "root_joint"]
            if valid_joints:
                joint_pos = torch.tensor(
                    [
                        [float((row.get("dof_pos") or {}).get(joint.name, 0.0)) for joint in valid_joints]
                        for row in rows
                    ],
                    dtype=torch.float32,
                    device=self.device,
                )
                joint_vel = torch.tensor(
                    [
                        [float((row.get("dof_vel") or {}).get(joint.name, 0.0)) for joint in valid_joints]
                        for row in rows
                    ],
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                joint_pos = torch.empty((len(rows), 0), dtype=torch.float32, device=self.device)
                joint_vel = torch.empty_like(joint_pos)

            root_qpos = torch.cat((pos, quat), dim=1)
            root_vel = torch.stack([
                self._state_vector_or_zeros(row, ("vel",), device=self.device)
                for row in rows
            ])
            root_ang = torch.stack(
                [
                    self._state_vector_or_zeros(row, ("ang_vel", "ang"), device=self.device)
                    for row in rows
                ]
            )

            expected_qs = getattr(obj_inst, "n_qs", 0)
            if expected_qs > 0 and expected_qs == joint_pos.shape[1]:
                entity["qpos"] = joint_pos
            elif expected_qs == 7 + joint_pos.shape[1]:
                entity["qpos"] = torch.cat((root_qpos, joint_pos), dim=1)
            elif expected_qs == 7:
                entity["qpos"] = root_qpos
            elif expected_qs > 0:
                raise RuntimeError(
                    f"Genesis qpos size mismatch for {obj_name}: expected {expected_qs}, "
                    f"got {joint_pos.shape[1]} fixed-base or {7 + joint_pos.shape[1]} floating-base values"
                )

            expected_dofs = getattr(obj_inst, "n_dofs", 0)
            root_qvel = torch.cat((root_vel, root_ang), dim=1)
            if expected_dofs > 0 and expected_dofs == joint_vel.shape[1]:
                entity["qvel"] = joint_vel
            elif expected_dofs == 6 + joint_vel.shape[1]:
                entity["qvel"] = torch.cat((root_qvel, joint_vel), dim=1)
            elif expected_dofs == 6:
                entity["qvel"] = root_qvel
            elif expected_dofs > 0:
                raise RuntimeError(
                    f"Genesis qvel size mismatch for {obj_name}: expected {expected_dofs}, "
                    f"got {joint_vel.shape[1]} fixed-base or {6 + joint_vel.shape[1]} floating-base values"
                )

            entity["joint_pos"] = joint_pos
            packed[obj_name] = entity
        return packed

    def set_packed_state_batch(
        self,
        packed: dict[str, dict[str, torch.Tensor]],
        env_ids: list[int] | torch.Tensor | None = None,
    ) -> None:
        """Install a prepacked state batch directly from GPU tensors."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)

        self._state_cache_expire = True
        for obj in self.objects + [self.robot]:
            entity = packed.get(obj.name)
            if entity is None:
                continue
            obj_inst = self.object_inst_dict[obj.name]
            if (
                isinstance(obj, RigidObjCfg)
                and obj.fix_base_link
                and env_ids.numel() != self.num_envs
            ):
                continue
            qpos = entity.get("qpos")
            qvel = entity.get("qvel")
            has_qvel = qvel is not None and qvel.shape[1] > 0
            if qpos is not None:
                # Fixed-base qpos cannot restore the root transform itself.
                # Defer these root writes until set_qpos recomputes link poses.
                if obj_inst.base_link.is_fixed:
                    obj_inst.set_pos(
                        entity["pos"], envs_idx=env_ids, relative=False,
                        zero_velocity=False, skip_forward=True,
                    )
                    obj_inst.set_quat(
                        entity["quat"], envs_idx=env_ids, relative=False,
                        zero_velocity=False, skip_forward=True,
                    )
                # set_dofs_velocity only updates forward VELOCITY in Genesis.
                # Link poses must be recomputed here before reset observations
                # and checker anchors are read, even when qvel follows.
                obj_inst.set_qpos(
                    qpos,
                    envs_idx=env_ids,
                    zero_velocity=False,
                    skip_forward=False,
                )
            else:
                obj_inst.set_pos(entity["pos"], envs_idx=env_ids, relative=False)
                obj_inst.set_quat(entity["quat"], envs_idx=env_ids, relative=False)

            if has_qvel:
                obj_inst.set_dofs_velocity(qvel, envs_idx=env_ids)

            if obj.name == self.robot.name:
                target = entity["joint_pos"]
                previous = self._previous_dof_pos_target.get(obj.name)
                if previous is None or previous.shape != (self.num_envs, target.shape[1]):
                    previous = torch.zeros(
                        (self.num_envs, target.shape[1]), dtype=target.dtype, device=self.device
                    )
                    self._previous_dof_pos_target[obj.name] = previous
                previous.index_copy_(0, env_ids, target)

    def _set_states(
        self,
        states: list[EnvState],
        env_ids: list[int] | torch.Tensor | None = None,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            selected_states = states
        else:
            if isinstance(env_ids, torch.Tensor):
                env_ids = env_ids.to(device=self.device, dtype=torch.long)
                env_ids_for_selection = env_ids.detach().cpu().tolist()
            else:
                env_ids_for_selection = env_ids
            if len(states) == len(env_ids_for_selection):
                selected_states = states
            else:
                selected_states = [states[env_id] for env_id in env_ids_for_selection]

        packed = self.pack_state_batch(selected_states)
        self.set_packed_state_batch(packed, env_ids=env_ids)


    def _set_states_advanced(self, states: list[EnvState], env_ids: list[int] | None = None) -> None:
        """
        Pokročilé nastavení stavu scény. Nastavuje pozice (pos, quat, joints)
        I RYCHLOSTI (linear vel, angular vel, joint vel) pomocí přímého zápisu do DOFs.
        """
        if env_ids is None:
            env_ids = list(range(self.num_envs))

        # Replikace stavů pokud je jich méně než prostředí
        if len(states) < self.num_envs:
            states = states * (len(env_ids) // len(states))

        states_flat = [state["objects"] | state["robots"] for state in states]

        for obj in self.objects + [self.robot]:
            obj_inst = self.object_inst_dict[obj.name]
            obj_name = obj.name

            # 1. Příprava dat z EnvState (vše jako numpy arrays [N, ...])
            # -----------------------------------------------------------
            # Root Position [N, 3]
            pos = torch.stack([states_flat[eid][obj_name]["pos"] for eid in env_ids]).cpu().numpy()

            # Root Rotation [N, 4]
            quat_tensor = torch.stack([states_flat[eid][obj_name]["rot"] for eid in env_ids])
            quat = quat_tensor.cpu().numpy()
            # Normalizace quaternionů (kritické pro stabilitu simulace)
            norms = np.linalg.norm(quat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            quat = quat / norms

            # Root Velocity (Linear) [N, 3] - defaultně nuly
            vel = torch.stack([
                states_flat[eid][obj_name].get("vel", torch.zeros(3)) for eid in env_ids
            ]).cpu().numpy()

            # Root Velocity (Angular) [N, 3] - defaultně nuly
            ang = torch.stack([
                states_flat[eid][obj_name].get("ang", torch.zeros(3)) for eid in env_ids
            ]).cpu().numpy()

            # Joint Positions & Velocities
            joint_names = self.get_joint_names(obj_name, sort=False)

            # Filtrujeme jointy, které nejsou 'root_joint' (Genesis internal)
            # Pokud je objekt RigidObj bez kloubů, joint_names bude prázdné
            valid_joints = [j for j in obj_inst.joints if j.name != "root_joint"]

            if valid_joints:
                # [N, n_joints]
                dof_pos_arr = np.array([
                    [states_flat[eid][obj_name]["dof_pos"].get(j.name, 0.0) for j in valid_joints]
                    for eid in env_ids
                ], dtype=np.float32)

                # [N, n_joints]
                dof_vel_arr = np.array([
                    [states_flat[eid][obj_name].get("dof_vel", {}).get(j.name, 0.0) for j in valid_joints]
                    for eid in env_ids
                ], dtype=np.float32)
            else:
                dof_pos_arr = np.empty((len(env_ids), 0), dtype=np.float32)
                dof_vel_arr = np.empty((len(env_ids), 0), dtype=np.float32)

            # 2. Logika sestavení QPOS (Positions)
            # ------------------------------------
            # Genesis vyžaduje set_qpos s vektorem délky `n_qs`.
            # Pro floating base (volný objekt) je n_qs = 7 (3 pos + 4 quat) + n_joints
            # Pro fixed base (připevněný robot) je n_qs = n_joints

            expected_qs = getattr(obj_inst, "n_qs", 0)
            root_pos_state = np.concatenate([pos, quat], axis=1) # [N, 7]

            qpos_to_set = None

            # A) Fixed base (jen klouby)
            if expected_qs == dof_pos_arr.shape[1]:
                qpos_to_set = dof_pos_arr

            # B) Floating base (root + klouby)
            elif expected_qs == 7 + dof_pos_arr.shape[1]:
                qpos_to_set = np.concatenate([root_pos_state, dof_pos_arr], axis=1)

            # C) Pouze Floating base bez dalších kloubů (např. kostka)
            elif expected_qs == 7:
                qpos_to_set = root_pos_state

            if qpos_to_set is not None:
                # Používáme set_qpos, který je v rigid_entity.py
                # Nastavujeme zero_velocity=False, protože rychlost nastavíme explicitně níže
                obj_inst.set_qpos(qpos_to_set, envs_idx=env_ids, zero_velocity=False)

            # 3. Logika sestavení DOFS VELOCITY (Velocities)
            # ----------------------------------------------
            # Genesis vyžaduje set_dofs_velocity s vektorem délky `n_dofs`.
            # Pro floating base je n_dofs = 6 (3 lin + 3 ang) + n_joints
            # Root DOFs jsou v Genesis typicky: [vel_x, vel_y, vel_z, ang_x, ang_y, ang_z]

            expected_dofs = getattr(obj_inst, "n_dofs", 0)
            root_vel_state = np.concatenate([vel, ang], axis=1) # [N, 6]

            qvel_to_set = None

            # A) Fixed base (jen klouby)
            if expected_dofs == dof_vel_arr.shape[1]:
                qvel_to_set = dof_vel_arr

            # B) Floating base (root 6DOF + klouby)
            elif expected_dofs == 6 + dof_vel_arr.shape[1]:
                qvel_to_set = np.concatenate([root_vel_state, dof_vel_arr], axis=1)

            # C) Pouze Floating base (např. kostka, 6DOF)
            elif expected_dofs == 6:
                qvel_to_set = root_vel_state

            if qvel_to_set is not None:
                # Používáme set_dofs_velocity
                # POZOR: RigidEntity nemá set_vel/set_ang, toto je jediný způsob jak nastavit rychlost báze.
                obj_inst.set_dofs_velocity(qvel_to_set, envs_idx=env_ids)


    def set_dof_targets(self, obj_name: str, actions: list[Action] | torch.Tensor | np.ndarray) -> None:
        self._actions_cache = actions
        control_mode = self._get_control_mode(obj_name)

        # --- 1. CACHE INDEXŮ (odstranění for-cyklu z každého kroku simulace) ---
        dof_idx_local = self._actuated_dof_indices(obj_name)

        # --- 2. OPTIMALIZOVANÝ PŘEVOD NA TORCH TENSOR ---
        # A) Přišel rovnou PyTorch Tensor (Nejrychlejší)
        if isinstance(actions, torch.Tensor):
            target_tensor = actions.to(device=self.device, dtype=torch.float32)

        # B) Přišel Numpy Array přímo ze Stable Baselines 3
        elif isinstance(actions, np.ndarray):
            target_tensor = torch.tensor(actions, dtype=torch.float32, device=self.device)

        # C) Fallback: Přišel starý formát list[dict]
        else:
            joint_names = self.get_joint_names(obj_name, sort=False)
            target_key = "dof_effort_target" if control_mode == "effort" else "dof_pos_target"
            raw_targets = [
                [actions[env_id][obj_name][target_key][jn] for jn in joint_names]
                for env_id in range(self.num_envs)
            ]
            target_tensor = torch.tensor(raw_targets, dtype=torch.float32, device=self.device)

        # --- 3. PŘÍMÉ VOLÁNÍ GENESIS (bez Python listů) ---
        if control_mode == "effort":
            self.object_inst_dict[obj_name].control_dofs_force(
                force=target_tensor,
                dofs_idx_local=dof_idx_local,
            )
        else:
            self.object_inst_dict[obj_name].control_dofs_position(
                position=target_tensor,
                dofs_idx_local=dof_idx_local,
            )

        # Uložení předchozího stavu přímo na GPU
        self._previous_dof_pos_target[obj_name] = target_tensor

    def refresh_render(self):
        """Refresh the render."""
        if self.headless:
            return
        self.scene_inst.viewer.update()
        self.scene_inst.visualizer.update()

    def close(self):
        pass


    def _get_effort_targets(self) -> torch.Tensor | None:
        """Get the effort targets from cached actions."""
        # Bezpečný check, zda cache existuje a není None (zabrání ValueError u numpy polí)
        if getattr(self, "_actions_cache", None) is None:
            return None

        # --- NOVÁ RYCHLÁ CESTA PRO TENSORY A NUMPY POLE ---
        if isinstance(self._actions_cache, (np.ndarray, torch.Tensor)):
            # Pokud robot používá "effort" control mode, samotné akce jsou effort targets
            if self._get_control_mode(self.robot.name) == "effort":
                if isinstance(self._actions_cache, np.ndarray):
                    return torch.tensor(self._actions_cache, dtype=torch.float32, device=self.device)
                return self._actions_cache.clone().to(dtype=torch.float32, device=self.device)
            else:
                # Pokud používá "position" control mode, tak effort targety z akcí nevyčítáme
                return None

        # --- STARÁ CESTA PRO LIST[DICT] ---
        if isinstance(self._actions_cache, list):
            if len(self._actions_cache) == 0:
                return None

            joint_names = self.get_joint_names(self.robot.name, sort=False)
            effort_targets = []
            for action in self._actions_cache:
                # Ochrana proti nekompletním dictům
                if isinstance(action, dict) and self.robot.name in action:
                    if "dof_effort_target" in action[self.robot.name] and action[self.robot.name]["dof_effort_target"]:
                        effort_values = [action[self.robot.name]["dof_effort_target"][jn] for jn in joint_names]
                        effort_targets.append(effort_values)

            if effort_targets:
                return torch.tensor(effort_targets, dtype=torch.float32, device=self.device)

        return None
    def _get_control_mode(self, obj_name: str) -> str:
        """Get the control mode for the object."""
        if hasattr(self.object_dict[obj_name], "control_type"):
            control_types = list(set(self.object_dict[obj_name].control_type.values()))
            if len(control_types) > 1:
                raise ValueError(f"Multiple control types not supported: {control_types}")
            return control_types[0] if control_types else "position"
        return "position"

    def get_joint_names(self, obj_name: str, sort: bool = False) -> list[str]:
        cache_key = f"{obj_name}_{sort}"
        if cache_key in getattr(self, "_cached_joint_names", {}):
            return self._cached_joint_names[cache_key]
        if isinstance(self.object_dict[obj_name], ArticulationObjCfg):
            joints: list[RigidJoint] = self.object_inst_dict[obj_name].joints
            try:
                base_joint_name = self.object_inst_dict[obj_name].base_joint.name
            except (AttributeError, IndexError):
                base_joint_name = None

            joint_names = []

            for j in joints:
                indices = j.dofs_idx_local
                if (
                    len(indices) > 0
                    and indices[0] is not None
                    and j.name != base_joint_name
                    and j.name != "root_joint"
                ):
                    joint_names.append(j.name)

            if sort:
                joint_names.sort()
            # Uložit do cache!
            if not hasattr(self, "_cached_joint_names"):
                self._cached_joint_names = {}
            self._cached_joint_names[cache_key] = joint_names
            return joint_names
        else:
            return []
    def _simulate(self):

        for _ in range(self.scenario.decimation):
            self.scene_inst.step()

    @property
    def num_envs(self) -> int:
        return self.scene_inst.n_envs

    @property
    def actions_cache(self) -> list[Action]:
        return self._actions_cache

    @property
    def device(self) -> torch.device:
        return gs.device


GenesisEnv = GymEnvWrapper(GenesisHandler)
