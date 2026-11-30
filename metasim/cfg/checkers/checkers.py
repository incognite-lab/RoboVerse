## ruff: noqa: D102
from __future__ import annotations

import random

from dataclasses import MISSING
from typing import Literal
from xml.sax import handler

import torch
from loguru import logger as log

from metasim.cfg.objects import BaseObjCfg
from metasim.utils.configclass import configclass
from metasim.utils.math import euler_xyz_from_quat, matrix_from_quat, quat_from_matrix
from metasim.utils.tensor_util import tensor_to_str
from metasim.utils.humanoid_robot_util import (
    neck_height_tensor,
    neck_height,
    right_palm_position,
    right_palm_orientation,
    door_angle_tensor,
)

from .base_checker import BaseChecker
from .detectors import BaseDetector

try:
    from metasim.sim import BaseSimHandler
except:
    pass


@configclass
class EmptyChecker(BaseChecker):
    """A checker that always returns False."""

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        pass

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        return torch.zeros(handler.num_envs, dtype=torch.bool, device=handler.device)

    def get_debug_viewers(self) -> list[BaseObjCfg]:
        return []


@configclass
class DetectedChecker(BaseChecker):
    """Check if the object with ``obj_name`` is detected by the detector.

    This class should always be used with a detector.
    """

    obj_name: str = MISSING
    """The name of the object to be checked."""
    detector: BaseDetector = MISSING
    """The detector to be used."""
    ignore_if_first_check_success: bool = False
    """If True, the checker will ignore the success of the first check. Default to False."""

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        self._first_check = torch.ones(handler.num_envs, dtype=torch.bool, device=handler.device)  # True
        self._ignore = torch.zeros(handler.num_envs, dtype=torch.bool, device=handler.device)  # False
        self.detector.reset(handler, env_ids=env_ids)

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        success = self.detector.is_detected(handler, self.obj_name)
        if self.ignore_if_first_check_success:
            self._ignore[self._first_check & success] = True
        self._first_check[self._first_check] = False

        success[self._ignore] = False
        return success

    def get_debug_viewers(self) -> list[BaseObjCfg]:
        return self.detector.get_debug_viewers()


@configclass
class JointPosChecker(BaseChecker):
    """Check if the joint with ``joint_name`` of the object with ``obj_name`` has position ``radian_threshold`` units.

    - ``mode`` should be one of "ge", "le". "ge" for greater than or equal to, "le" for less than or equal to.
    - ``radian_threshold`` is the threshold for the joint position.
    """

    obj_name: str = MISSING
    """The name of the object to be checked."""
    joint_name: str = MISSING
    """The name of the joint to be checked."""
    mode: Literal["ge", "le"] = MISSING
    """The mode of the joint position checker. "ge" for greater than or equal to, "le" for less than or equal to."""
    radian_threshold: float = MISSING
    """The threshold for the joint position. (in radian)"""

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        dof_pos = handler.get_dof_pos(self.obj_name, self.joint_name)
        log.debug(f"Joint {self.joint_name} of object {self.obj_name} has position {tensor_to_str(dof_pos)}")
        if self.mode == "ge":
            return dof_pos >= self.radian_threshold
        elif self.mode == "le":
            return dof_pos <= self.radian_threshold
        else:
            raise ValueError(f"Invalid mode: {self.mode}")

    def get_debug_viewers(self) -> list[BaseObjCfg]:
        return []


@configclass
class JointPosShiftChecker(BaseChecker):
    """Check if the joint with ``joint_name`` of the object with ``obj_name`` was moved more than ``threshold`` units.

    - ``threshold`` is negative for moving towards the negative direction and positive for moving towards the positive direction.
    """

    obj_name: str = MISSING
    """The name of the object to be checked."""
    joint_name: str = MISSING
    """The name of the joint to be checked."""
    threshold: float = MISSING
    """The threshold for the joint position. (in radian)"""

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        if env_ids is None:
            env_ids = list(range(handler.num_envs))

        if not hasattr(self, "init_joint_pos"):
            self.init_joint_pos = torch.zeros(handler.num_envs, dtype=torch.float32, device=handler.device)

        self.init_joint_pos[env_ids] = handler.get_dof_pos(self.obj_name, self.joint_name, env_ids=env_ids)

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        cur_joint_pos = handler.get_dof_pos(self.obj_name, self.joint_name)
        joint_pos_diff = cur_joint_pos - self.init_joint_pos

        log.debug(f"Joint {self.joint_name} of object {self.obj_name} moved {tensor_to_str(joint_pos_diff)} units")

        if self.threshold > 0:
            return joint_pos_diff >= self.threshold
        else:
            return joint_pos_diff <= self.threshold


@configclass
class RotationShiftChecker(BaseChecker):
    """Check if the object with ``obj_name`` was rotated more than ``radian_threshold`` radians around the given ``axis``.

    - ``radian_threshold`` is negative for clockwise rotations and positive for counter-clockwise rotations.
    - ``radian_threshold`` should be in the range of [-pi, pi].
    - ``axis`` should be one of "x", "y", "z". default is "z".
    """

    ## ref: https://github.com/mees/calvin_env/blob/c7377a6485be43f037f4a0b02e525c8c6e8d24b0/calvin_env/envs/tasks.py#L54
    obj_name: str = MISSING
    """The name of the object to be checked."""
    radian_threshold: float = MISSING
    """The threshold for the rotation. (in radian)"""
    axis: Literal["x", "y", "z"] = "z"
    """The axis to detect the rotation around."""

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        if env_ids is None:
            env_ids = list(range(handler.num_envs))

        if not hasattr(self, "init_quat"):
            self.init_quat = torch.zeros(handler.num_envs, 4, dtype=torch.float32, device=handler.device)

        self.init_quat[env_ids] = handler.get_rot(self.obj_name, env_ids=env_ids)

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        cur_quat = handler.get_rot(self.obj_name)
        init_rot_mat = matrix_from_quat(self.init_quat)
        cur_rot_mat = matrix_from_quat(cur_quat)
        rot_diff = torch.matmul(cur_rot_mat, init_rot_mat.transpose(-1, -2))
        x, y, z = euler_xyz_from_quat(quat_from_matrix(rot_diff))
        v = {"x": x, "y": y, "z": z}[self.axis]

        ## Normalize the rotation angle to be within [-pi, pi]
        v[v > torch.pi] -= 2 * torch.pi
        v[v < -torch.pi] += 2 * torch.pi
        assert ((v >= -torch.pi) & (v <= torch.pi)).all()

        log.debug(f"Object {self.obj_name} rotated {tensor_to_str(v / torch.pi * 180)} degrees around {self.axis}-axis")

        if self.radian_threshold > 0:
            return v >= self.radian_threshold
        else:
            return v <= self.radian_threshold


@configclass
class PositionShiftChecker(BaseChecker):
    """Check if the object with ``obj_name`` was moved more than ``distance`` meters in given ``axis``.

    - ``distance`` is negative for moving towards the negative direction and positive for moving towards the positive direction.
    - ``max_distance`` is the maximum distance the object can move.
    - ``axis`` should be one of "x", "y", "z".
    """

    obj_name: str = MISSING
    """The name of the object to be checked."""
    distance: float = MISSING
    """The threshold for the position shift. (in meters)"""
    bounding_distance: float = 1e2
    """The maximum distance the object can move. (in meters)"""
    axis: Literal["x", "y", "z"] = MISSING
    """The axis to detect the position shift along."""

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        if env_ids is None:
            env_ids = list(range(handler.num_envs))

        if not hasattr(self, "init_pos"):
            self.init_pos = torch.zeros((handler.num_envs, 3), dtype=torch.float32, device=handler.device)

        tmp = handler.get_pos(self.obj_name, env_ids=env_ids)
        assert tmp.shape == (len(env_ids), 3)
        self.init_pos[env_ids] = tmp

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        cur_pos = handler.get_pos(self.obj_name)
        if torch.isnan(cur_pos).any():
            log.debug(f"Object {self.obj_name} moved to nan position")
            return torch.ones(cur_pos.shape[0], dtype=torch.bool, device=handler.device)
        dim = {"x": 0, "y": 1, "z": 2}[self.axis]
        dis_diff = cur_pos - self.init_pos
        dim_diff = dis_diff[:, dim]
        tot_dis = torch.norm(dis_diff, dim=-1)
        log.debug(f"Object {self.obj_name} moved {tensor_to_str(dim_diff)} meters in {self.axis} direction")
        if self.distance > 0:
            return (dim_diff >= self.distance) * (tot_dis <= self.bounding_distance)
        else:
            return dim_diff <= self.distance


################################################################################
## The following checkers are deprecated, we should remove them in the future!
################################################################################


## XXX: this checker is hacky, we should remove it!
@configclass
class _JointPosPercentShiftChecker(BaseChecker):
    """Check if the joint with ``joint_name`` of the object with ``obj_name`` was moved more than ``threshold`` percent.

    - ``threshold`` is negative for moving towards the negative direction and positive for moving towards the positive direction.
    """

    obj_name: str = MISSING
    joint_name: str = MISSING
    threshold: float = MISSING
    percentage_target: float = MISSING
    scale: float = 100.0
    type: Literal["prismatic", "revolute"] = "prismatic"

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        if env_ids is None:
            env_ids = list(range(handler.num_envs))

        if not hasattr(self, "init_joint_pos"):
            self.init_joint_pos = torch.zeros(handler.num_envs, dtype=torch.float32, device=handler.device)

        self.init_joint_pos[env_ids] = handler.get_dof_pos(self.obj_name, self.joint_name, env_ids=env_ids)

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        # Get the current joint position as a tensor.
        cur_joint_pos = handler.get_dof_pos(self.obj_name, self.joint_name)

        # Get the joint limits tensor and joint names list.
        joint_limits = handler.get_joint_limits(self.obj_name, self.joint_name)
        joint_lower_limit = joint_limits[:, 0]
        if self.type == "prismatic":
            joint_upper_limit = joint_limits[:, 1] / self.scale
        elif self.type == "revolute":
            joint_upper_limit = joint_limits[:, 1]
        else:
            raise ValueError(f"Invalid joint type: {self.type}")
        # Compute the joint range and the percentage of the position within that range.
        joint_range = joint_upper_limit - joint_lower_limit
        joint_pos_percentage = (cur_joint_pos - joint_lower_limit) / joint_range

        # Check if the current position is within the desired threshold of the target percentage.
        # Use the bitwise '&' operator for element-wise logical AND on tensors.
        condition = (joint_pos_percentage >= self.percentage_target - self.threshold) & (
            joint_pos_percentage <= self.percentage_target + self.threshold
        )

        log.debug(
            f"joint_pos_percentage {tensor_to_str(joint_pos_percentage)}, percentage_target {self.percentage_target}, threshold {self.threshold}"
        )
        return condition


## FIXME: this function is redundant with PositionShiftChecker, we should remove it!
@configclass
class _PositionShiftCheckerWithTolerance(BaseChecker):
    """Check if the object with ``obj_name`` was moved to ``distance`` meters in given ``axis`` with a tolerance of ``tolerance``.

    - ``distance`` is negative for moving towards the negative direction and positive for moving towards the positive direction.
    - ``max_distance`` is the maximum distance the object can move.
    - ``axis`` should be one of "x", "y", "z".
    """

    obj_name: str = MISSING
    distance: float = MISSING
    bounding_distance: float = 1e2
    tolerance: float = 0.01
    axis: Literal["x", "y", "z"] = MISSING

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        if env_ids is None:
            env_ids = list(range(handler.num_envs))

        if not hasattr(self, "init_pos"):
            self.init_pos = torch.zeros((handler.num_envs, 3), dtype=torch.float32, device=handler.device)

        tmp = handler.get_pos(self.obj_name, env_ids=env_ids)
        assert tmp.shape == (len(env_ids), 3)
        self.init_pos[env_ids] = tmp

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        cur_pos = handler.get_pos(self.obj_name)
        cur_vel = handler.get_vel(self.obj_name)

        if torch.isnan(cur_pos).any():
            log.debug(f"Object {self.obj_name} moved to nan position")
            return torch.ones(cur_pos.shape[0], dtype=torch.bool, device=handler.device)
        dim = {"x": 0, "y": 1, "z": 2}[self.axis]
        dis_diff = cur_pos - self.init_pos
        dim_diff = dis_diff[:, dim]
        tot_dis = torch.norm(dis_diff, dim=-1)
        log.debug(f"Object {self.obj_name} moved {tensor_to_str(dim_diff)} meters in {self.axis} direction")
        # TODO: velocity check
        if self.distance > 0:
            return (
                (dim_diff >= self.distance - self.tolerance)
                * (dim_diff <= self.distance + self.tolerance)
                * (tot_dis <= self.bounding_distance)
            )

        else:
            return dim_diff <= self.distance + self.tolerance


## FIXME: this function is redundant with RotationShiftChecker, we should remove it!
@configclass
class _UpAxisRotationChecker(BaseChecker):
    """Check if the object with ``obj_name`` was rotated away ``target_degree`` degrees from the given ``axis`` (for example,  "z", [0,0,1] ) by more than ``degree_threshold`` degrees.

    - ``degree_threshold`` should be in the range of [0, 180].
    - ``axis`` should be one of "x", "y", "z". default is "z".
    """

    ## ref: https://github.com/mees/calvin_env/blob/c7377a6485be43f037f4a0b02e525c8c6e8d24b0/calvin_env/envs/tasks.py#L54
    obj_name: str = MISSING
    degree_threshold: float = MISSING
    target_degree: float = MISSING
    axis: Literal["x", "y", "z"] = "z"

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        if env_ids is None:
            env_ids = list(range(handler.num_envs))

        if not hasattr(self, "init_quat"):
            self.init_quat = torch.zeros(handler.num_envs, 4, dtype=torch.float32, device=handler.device)

        self.init_quat[env_ids] = handler.get_rot(self.obj_name, env_ids=env_ids)

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        cur_quat = handler.get_rot(self.obj_name)
        cur_rot_mat = matrix_from_quat(cur_quat)

        v = {"x": 0, "y": 1, "z": 2}[self.axis]

        # Get the rotation around the up axis.
        # If cur_rot_mat is batched (e.g. shape [B, 3, 3]), this indexing works over the batch.
        up_axis = cur_rot_mat[..., v, :]

        # Compute the norm (magnitude) of the up_axis vector along the last dimension.
        norm = torch.norm(up_axis, dim=-1)

        # Compute the cosine of the angle using batch division.
        cos_angle = up_axis[..., 1] / norm

        # Calculate the angle in radians then convert to degrees.
        angle = torch.acos(cos_angle)
        angle = angle * 180.0 / torch.pi

        # Compute the absolute difference from the target degree.
        delta_angle = torch.abs(angle - self.target_degree)

        log.debug(
            f"Object {self.obj_name} rotated {angle} degrees away from {self.axis}-axis, the delta is {delta_angle}"
        )

        return delta_angle <= self.degree_threshold


## FIXME: This checker should be removed!
@configclass
class _SlideChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.utils.humanoid_robot_util import torso_upright_tensor

        states = handler.get_states()
        return torso_upright_tensor(states, handler._robot.name) < 0.6


## FIXME: This checker should be removed!
@configclass
class _WalkChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.utils.humanoid_robot_util import robot_position_tensor

        states = handler.get_states()
        terminated = robot_position_tensor(states, handler.robot.name)[:, 2] < 0.4
        return terminated


## FIXME: This checker should be removed!
@configclass
class _StandChecker(BaseChecker):
    """A checker that always returns False."""
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        states = handler.get_states()
        terminated = neck_height_tensor(states, handler.robot.name)[:] < 0.3
        #print(terminated)
        return terminated


## FIXME: This checker should be removed!
@configclass
class _RunChecker(_WalkChecker):
    pass


## FIXME: This checker should be removed!
@configclass
class _CrawlChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        terminated = [False] * handler.num_envs
        return torch.tensor(terminated)


## FIXME: This checker should be removed!
@configclass
class _HurdleChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        states = handler.get_states()
        terminated = [False] * len(states)
        return torch.tensor(terminated)


## FIXME: This checker should be removed!
@configclass
class _MazeChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.utils.humanoid_robot_util import robot_position

        states = handler.get_states()
        terminated = []
        for state in states:
            if robot_position(state, handler.robot.name)[2] < 0.2:
                terminated.append(True)
            else:
                terminated.append(False)
        return torch.tensor(terminated)


## FIXME: This checker should be removed!
@configclass
class _PoleChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.utils.humanoid_robot_util import robot_position

        states = handler.get_states()
        terminated = []
        for state in states:
            if robot_position(state, handler.robot.name)[2] < 0.6:
                terminated.append(True)
            else:
                terminated.append(False)
        return torch.tensor(terminated)


## FIXME: This checker should be removed!
@configclass
class _SitChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.utils.humanoid_robot_util import robot_position_tensor

        states = handler.get_states()
        pelvis_z = robot_position_tensor(states, handler.robot.name)[:, 2]
        terminated = pelvis_z < 0.5  # (B,) bool
        return terminated


## FIXME: This checker should be removed!
@configclass
class _StairChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.utils.humanoid_robot_util import torso_upright_tensor

        states = handler.get_states()
        return torso_upright_tensor(states, handler.robot.name) < 0.1


## FIXME: This checker should be removed!
@configclass
class _PushChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        states = handler.get_states()
        terminated = []

        for state in states:
            # Get box position
            box_pos = state["object"]["pos"]

            # Get destination position
            dest_pos = state["destination"]["pos"]

            # Calculate distance between box and destination
            dgoal = torch.norm(box_pos - dest_pos)

            # Terminate when dgoal < 0.05 (success)
            if dgoal < 0.05:
                terminated.append(True)
            else:
                terminated.append(False)

        return torch.tensor(terminated)


## FIXME: This checker should be removed!
@configclass
class _CubeChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        states = handler.get_states()
        terminated = []

        for state in states:
            # Get the z-coordinate of the robot pelvis
            pelvis_z = state[f"metasim_body_{handler.robot.name}/pelvis"]["com"][2]  # 骨盆 z 坐标

            # Get the z-coordinate of the cube in the left and right hands
            cube_left_z = state["metasim_body_cube_1/cube_1"]["pos"][2]  # z-coordinate of the cube in the left hand
            cube_right_z = state["metasim_body_cube_2/cube_2"]["pos"][2]  # z-coordinate of the cube in the right hand

            # When the pelvis z-coordinate or any cube z-coordinate is less than 0.5, terminate
            if pelvis_z < 0.5 or cube_left_z < 0.5 or cube_right_z < 0.5:
                terminated.append(True)
            else:
                terminated.append(False)

        return torch.tensor(terminated)

from scipy.spatial.transform import Rotation as R
@configclass
class _ReachCheckerPosOri(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        states = handler.get_states()
        for obj in states.objects.keys():
            if obj == "cube_1":
                cube1_state = states.objects[obj].root_state
                cube1_state = cube1_state[:, :3]
        if handler.scenario.sim == "mujoco":
            ee = "right_hand_palm_link"
        else:
            ee = "endeffector"
        right_hand_pos = right_palm_position(states, handler.robot.name, ee_name=ee)
        right_hand_ori = right_palm_orientation(states, handler.robot.name, ee_name=ee)
        cube1_orient = states.objects["cube_1"].root_state[:, 3:7]


        dot_product = torch.abs(torch.sum(right_hand_ori * cube1_orient, dim=1))
        #print(dot_product)


        # If you want to print, use .cpu().numpy() only for printing

        distance = torch.norm(right_hand_pos - cube1_state, dim=1)
        #print("distance", distance.cpu().numpy())

        terminated = ((distance < 0.05) & (dot_product > 0.9)) | (cube1_state[:,2] < 0.1)
        if terminated.any():

            print("some env was successful in reach checker pos ori")
        # Najdi indexy envů, které splnily podmínku
        success_indices = terminated.nonzero(as_tuple=False).squeeze(-1)

        if len(success_indices) > 0:
            print(f"Env(s) {success_indices.cpu().numpy()} were successful!")

            # Vypiš pozici a orientaci ruky pro tyto envy
        return terminated
    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        num_envs = handler.num_envs if hasattr(handler, "num_envs") else handler.env.num_envs
        if env_ids is None:
            env_ids = list(range(num_envs))
        states = []
        for i in range(num_envs):
            x = random.uniform(-0.2, 0.2)
            y = random.uniform(-0.3, 0.3)

            if handler.scenario.sim == "mujoco":
                robot_pos = torch.tensor([-0.5,0.0,0.0])
                z_cube = 0.2
            else:
                robot_pos = torch.tensor([-0.5,0.0,0.8])
                z_cube = 0.8 #0.73

            states.append({
                "robots": {
                    handler.robot.name: {
                        "pos": robot_pos,
                        "rot": torch.tensor([1.0,0.0,0.0,0.0]),
                        "dof_pos": handler.robot.default_joint_positions,
                    }
                },
                "objects": {
                    "cube_1": {
                        "pos": torch.tensor([x, y, z_cube]),
                        "rot": torch.tensor([1, 0, 0, 0]),
                    },
                    "table": {
                        "pos": torch.tensor([0.5, 0.0, -0.1]),
                        "rot": torch.tensor([0, 0, 0, 1]),
                    },
                },
            })

        handler.set_states(states=states, env_ids=env_ids)
        #print("reset reach checker")

class _ReachCheckerPos(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        states = handler.get_states()
        for obj in states.objects.keys():
            if obj == "cube_1":
                cube1_state = states.objects[obj].root_state
                cube1_state = cube1_state[:, :3]
                #cube1_state = cube1_state[0]
                #print("cube1 pos", cube1_state)
        if handler.scenario.sim == "mujoco":
            ee = "right_hand_palm_link"
        else:
            ee = "endeffector"
        right_hand_pos = right_palm_position(states, handler.robot.name, ee_name=ee)
        cube1_orient = states.objects["cube_1"].root_state[:, 3:7]
        # If you want to print, use .cpu().numpy() only for printing

        distance = torch.norm(right_hand_pos - cube1_state, dim=1)
        terminated = (distance < 0.03) | (cube1_state[:,2] < 0.1)


        return terminated #torch.tensor(terminated)
    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        num_envs = handler.num_envs if hasattr(handler, "num_envs") else handler.env.num_envs
        if env_ids is None:
            env_ids = list(range(num_envs))

        states = []
        for i in range(num_envs):
            x = random.uniform(-0.2, 0.2)
            y = random.uniform(-0.3, 0.3)

            if handler.scenario.sim == "mujoco":
                robot_pos = torch.tensor([-0.5,0.0,0.0])
                z_cube = 0.2
            else:
                robot_pos = torch.tensor([-0.5,0.0,0.8])
                z_cube = 0.73

            states.append({
                "robots": {
                    "g1_with_hands": {
                        "pos": robot_pos,
                        "rot": torch.tensor([1.0,0.0,0.0,0.0]),
                        "dof_pos": handler.robot.default_joint_positions,
                    }
                },
                "objects": {
                    "cube_1": {
                        "pos": torch.tensor([x, y, z_cube]),
                        "rot": torch.tensor([1, 0, 0, 0]),
                    },
                    "table": {
                        "pos": torch.tensor([0.6, 0.0, -0.1]),
                        "rot": torch.tensor([0, 0, 0, 1]),
                    },
                },
            })

        handler.set_states(states=states, env_ids=env_ids)
        print("reset reach checker")
## FIXME: This checker should be removed!
@configclass
class _DoorChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.utils.humanoid_robot_util import robot_position
        from metasim.utils.humanoid_robot_util import right_palm_orientation
        from metasim.utils.humanoid_robot_util import right_palm_position
        # eefektor_name = "endeffector"
        # ee_pos = right_palm_position(handler.get_states(), handler.robot.name, ee_name=eefektor_name)
        # ee_ori = right_palm_orientation(handler.get_states(), handler.robot.name, ee_name=eefektor_name)
        obj_name = "door"
        states = handler.get_states()
        #terminated = neck_height_tensor(states, handler.robot.name)[:] < 0.4

        terminated = door_angle_tensor(states, obj_name)[:] >0.785
        return terminated
    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        """
        dveře se budou spawnovat ve 4 různých pozicích náhodně. tedy robot bude mít dveře bud vpravo vlevo před sebou nebo za sebou
        robot se bude spawnovat v náhodné pozici v malém kruhu kolem počátku
        scéna se resetuje bud pokud robot spadne nebo pokud otevře dveře
        """
        num_envs = handler.num_envs if hasattr(handler, "num_envs") else handler.env.num_envs
        if env_ids is None:
            env_ids = list(range(num_envs))
        states = []
        door_positions = [
            # y x z nevím proč to je takhle obráceně
            #(torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32),  torch.tensor([0.0, 0.0, 0.0,1.0], dtype=torch.float32)),  # front (yaw 0)
            #(torch.tensor([0.0, -1.0, 0.0], dtype=torch.float32), torch.tensor([0.0,0.0,0.0,-1.0],       dtype=torch.float32)),  # back (yaw 90)
            (torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),  torch.tensor([1.0,0.0, 0.0,0.0],       dtype=torch.float32)),  # left (yaw 180)
            #(torch.tensor([0.0, -1.0, 0.0], dtype=torch.float32), torch.tensor([0.5,        -0.5,       -0.5,        0.5],       dtype=torch.float32)),  # right (yaw 270)
        ]
        for i in range(num_envs):
            # device = handler.device if hasattr(handler, "device") else torch.device("cpu")
            # angle = torch.rand((), device=device) * 2 * torch.pi
            # radius = torch.rand((), device=device) * 0.2
            # robot_x = radius * torch.cos(angle)
            # robot_y = radius * torch.sin(angle)

            door_pos, door_quat = random.choice(door_positions)
            states.append({
                "robots": {
                    "g1_with_hands_simple": {
                        "pos": torch.tensor([-0.5, 0.0, 0.8]),
                        "rot": torch.tensor([1.0, 0.0, 0.0, 0.0]),
                        "dof_pos": handler.robot.default_joint_positions,
                    }
                },
                "objects": {
                    "door": {
                        "pos": door_pos,
                        "rot": door_quat,
                        "dof_pos":{'door_hinge': 0.0,
                                   'door_handle_joint' :0.0

                                   },

                    },
                },
            })

        handler.set_states(states=states, env_ids=env_ids)
        print("reset door checker")




class _DoorManChecker(BaseChecker):
    def handles_state_reset(self) -> bool:
            """DoorMan selects and installs its own stage/curriculum state."""
            return True
    def reset_counters(self, handler: BaseSimHandler,env):
        idx = handler.task.function_index_success_save_time #TODO součást debilního řešení potřeba předělat
        handler.task.reward_functions[idx].reset_steps(env)

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.utils.humanoid_robot_util import robot_position
        from metasim.utils.humanoid_robot_util import right_palm_orientation
        from metasim.utils.humanoid_robot_util import right_palm_position
        from metasim.cfg.checkers.steges_doorman import (
            stege0_chacker,
            stege1_chacker,
            stege2_chacker,
            stege3_chacker,
            stege4_chacker,
            stege5_chacker,
            save_snapshot_doorman,
            load_snapshot_doorman,
        )
        num_envs = handler.num_envs if hasattr(handler, "num_envs") else handler.env.num_envs
        terminated = torch.zeros(num_envs, dtype=torch.bool, device=handler.device)
        states = handler.get_states()

        for env in range(num_envs):
            stage = handler.task.reward_functions[0].actual_stage[env]
            if stage == 0:
                terminated[env],success = stege0_chacker(states,handler, env)
                if success:
                    save_snapshot_doorman(handler, env, 1)
                    #handler.task.reward_functions[0]
                    terminated[env] = False
                    handler.task.reward_functions[0].actual_stage[env] = 1
                    handler.task.reward_functions[0].completed_stages[env] = 1
                if terminated[env]:
                    self.reset_counters(handler, env)



            elif stage == 1:
                terminated[env],success = stege1_chacker(states,handler, env)
                if success:
                    save_snapshot_doorman(handler, env, 2)
                    terminated[env] = False
                    handler.task.reward_functions[0].actual_stage[env] = 2
                    handler.task.reward_functions[0].completed_stages[env] = 1
                if terminated[env]:
                    self.reset_counters(handler, env)
            elif stage == 2:
                terminated[env],success = stege2_chacker(states,handler, env)
                if success:
                    save_snapshot_doorman(handler, env, 3)
                    terminated[env] = False
                    handler.task.reward_functions[0].actual_stage[env] = 3
                    handler.task.reward_functions[0].completed_stages[env] = 1
                if terminated[env]:
                    self.reset_counters(handler, env)
            elif stage == 3:
                terminated[env],success = stege3_chacker(states,handler, env)
                if success:
                    save_snapshot_doorman(handler, env, 4)
                    terminated[env] = False
                    handler.task.reward_functions[0].actual_stage[env] = 4
                    handler.task.reward_functions[0].completed_stages[env] = 1
                if terminated[env]:
                    self.reset_counters(handler, env)
            elif stage == 4:
                terminated[env],success  = stege4_chacker(states,handler, env)
                if success:
                    save_snapshot_doorman(handler, env, 5)
                    terminated[env] = False
                    handler.task.reward_functions[0].actual_stage[env] = 5
                    handler.task.reward_functions[0].completed_stages[env] = 1
                if terminated[env]:
                    self.reset_counters(handler, env)
            elif stage == 5:
                terminated[env],success = stege5_chacker(states,handler, env)
                if success:
                    handler.task.reward_functions[0].actual_stage[env] = 6
                    handler.task.reward_functions[0].completed_stages[env] = 1
                    terminated[env] = False
                    print(f"env {env} finished the door task")
            elif stage == 6:
                terminated[env] = True
        return terminated

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        """
        RESET
        """
        from metasim.cfg.checkers.steges_doorman import reset_doorman
        reset_doorman(handler, env_ids)
        print("reset door checker")

class _ChairManChecker(BaseChecker):
    def handles_state_reset(self) -> bool:
            """ChairMan selects and installs its own stage/curriculum state."""
            return True
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.cfg.checkers.stages_chairman import (
            stege0_chacker, stege1_chacker, stege2_chacker,
            stege3_chacker, stege4_chacker, stege5_chacker,
            RAM_SNAPSHOT_BUFFER, chairman_random_generator,
            save_snapshots_chairman,
        )
        import random
        import time

        # --- INICIALIZACE PAMĚTI PRO VÝPISY PRŮLOMŮ ---
        # Vytvoří množinu (set) pouze při prvním zavolání checkeru
        if not hasattr(self, "announced_stages"):
            self.announced_stages = set()
            self.announced_stages.add(0) # Stage 0 nás nezajímá, tu už umí od začátku

        save_probability = float(
            getattr(handler.task, "snapshot_save_probability", 0.5)
        )
        if not 0.0 <= save_probability <= 1.0:
            raise ValueError(
                "snapshot_save_probability must be in [0, 1], got "
                f"{save_probability}"
            )

        states = handler.get_states()
        # Získáme tenzor se všemi aktuálními stages [num_envs]
        stages = handler.task.reward_functions[0].actual_stage
        num_envs = handler.num_envs if hasattr(handler, "num_envs") else handler.env.num_envs
        device = handler.device if hasattr(handler, "device") else torch.device("cpu")

        # pomocné flagy pro wrapper
        if not hasattr(handler.task, "just_finished"):
            handler.task.just_finished = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if not hasattr(handler.task, "stage_success"):
            handler.task.stage_success = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if not hasattr(handler.task, "completed_stage_events"):
            handler.task.completed_stage_events = torch.full(
                (num_envs,), -1, dtype=torch.long, device=device
            )

        handler.task.just_finished[:] = False
        handler.task.stage_success[:] = False
        # One-step event consumed by training callbacks.  The separate
        # ``completed_stages`` flag is consumed by the completion reward while
        # rewards are evaluated.
        handler.task.completed_stage_events.fill_(-1)

        # Rewards are evaluated only after this checker returns.  Preserve the
        # stage which produced the current transition before successful rows
        # are advanced to the policy that will act on the *next* transition.
        # MetaSimVecEnv temporarily exposes this tensor to every reward.
        handler.task.reward_stage = stages.detach().clone()
        handler.task.failure_masks = {}

        # --- 1. VYTVOŘENÍ MASEK ---
        mask_0 = (stages == 0)
        mask_1 = (stages == 1)
        mask_2 = (stages == 2)
        mask_3 = (stages == 3)
        mask_4 = (stages == 4)
        mask_5 = (stages == 5)
        mask_6 = (stages == 6)

        # --- 2. HROMADNÝ VÝPOČET PRO KAŽDOU STAGE ---
        term_0, succ_0 = stege0_chacker(states, handler, mask_0)
        term_1, succ_1 = stege1_chacker(states, handler, mask_1)
        term_2, succ_2 = stege2_chacker(states, handler, mask_2)
        term_3, succ_3 = stege3_chacker(states, handler, mask_3)
        term_4, succ_4 = stege4_chacker(states, handler, mask_4)
        term_5, succ_5 = stege5_chacker(states, handler, mask_5)

        # --- 3. SPOJENÍ VÝSLEDKŮ ---
        all_terminated = term_0 | term_1 | term_2 | term_3 | term_4 | term_5 | mask_6
        all_success = succ_0 | succ_1 | succ_2 | succ_3 | succ_4 | succ_5

        # --- 4. ZPRACOVÁNÍ ÚSPĚCHŮ ---
        handler.task.completed_stage_events[all_success] = stages[all_success]
        handler.task.reward_functions[0].actual_stage[all_success] += 1

        handler.task.reward_functions[0].completed_stages[all_success] = 1

        all_terminated[all_success] = False

        # Rewards are evaluated after this checker returns.  Publish the final
        # unsuccessful-termination mask so TerminationCfg also penalizes chair
        # displacement and stage timeout, not only a low neck/fall.  Successful
        # stage transitions were removed from the mask just above and therefore
        # never receive the termination penalty.
        for reward_fn in handler.task.reward_functions:
            if hasattr(reward_fn, "termination_events"):
                reward_fn.termination_events = all_terminated

        # --- 5. UKLÁDÁNÍ SNAPSHOTŮ A LOGOVÁNÍ PRŮLOMŮ ---

        # A) Finále (Stage 6) - Jelikož se Stage 6 neukládá do snapshotů, vypíšeme průlom rovnou
        target_stage = getattr(handler.task, 'dagger_target_stage', None)
        target_stage = 5 if target_stage is None else int(target_stage)
        goal_stage = getattr(handler.task, "eval_goal_stage", None)
        if goal_stage is not None:
            target_stage = goal_stage - 1
        evaluation = getattr(handler.task, "dagger_inline_evaluation", None)
        row_targets = target_stage if evaluation is None else torch.where(
            evaluation.targets >= 0, evaluation.targets, target_stage
        )
        just_finished = all_success & (handler.task.completed_stage_events == row_targets)
        handler.task.stage_success[:] = just_finished
        handler.task.just_finished[:] = just_finished

        verbose_stage_events = bool(
            getattr(handler.task, "verbose_stage_events", False)
        )
        if verbose_stage_events and just_finished.any():
            if target_stage + 1 not in self.announced_stages:
                print("\n" + "="*50)
                print(f"🏆 Robot poprvé dokončil cílovou stage {target_stage}!")
                print("="*50 + "\n")
                self.announced_stages.add(target_stage + 1)

        # B) Náhodný výběr pro uložení snapshotu
        use_snapshot_curriculum = bool(
            getattr(handler.task, "use_snapshot_curriculum", True)
        )
        success_to_save = all_success & ~just_finished & (stages <= 5)
        if evaluation is not None:
            success_to_save &= evaluation.targets < 0
        if not use_snapshot_curriculum:
            success_to_save = torch.zeros_like(success_to_save)

        if use_snapshot_curriculum and save_probability > 0.0:
            num_envs = handler.num_envs if hasattr(handler, "num_envs") else handler.env.num_envs
            if save_probability >= 1.0:
                rand_mask = torch.ones(num_envs, dtype=torch.bool, device=handler.device)
            else:
                rand_mask = torch.rand(
                    num_envs,
                    device=handler.device,
                    generator=chairman_random_generator(handler),
                ) < save_probability

            # A newly reached stage must always get at least one restart
            # snapshot. Afterwards probabilistic reservoir replacement keeps
            # snapshot work bounded even when thousands of envs succeed in
            # the same simulator step.
            mandatory = torch.zeros_like(success_to_save)
            for stage in range(1, 6):
                if len(RAM_SNAPSHOT_BUFFER.get(stage, ())) == 0:
                    candidates = success_to_save & (stages == stage)
                    mandatory |= candidates & (candidates.cumsum(dim=0) == 1)
            envs_to_save = (
                mandatory | (success_to_save & rand_mask)
            ).nonzero(as_tuple=False).squeeze(-1)

            saved = save_snapshots_chairman(
                handler, envs_to_save, stages.index_select(0, envs_to_save)
            )
            if verbose_stage_events:
                for env_idx, new_stage in saved:
                    if new_stage not in self.announced_stages:
                        print("\n" + "*"*50)
                        print(f"🚀 PRŮLOM: Robot se poprvé posunul a ULOŽIL stav pro STAGE {new_stage}! (Env: {env_idx})")
                        print("*"*50 + "\n")
                        self.announced_stages.add(new_stage)

        return all_terminated
    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        """
        RESET
        """
        from metasim.cfg.checkers.stages_chairman import reset_chairman
        import time
        reset_chairman(handler, env_ids)
        if hasattr(handler.task, "just_finished"):
            if env_ids is None:
                handler.task.just_finished[:] = False
            else:
                handler.task.just_finished[env_ids] = False

        if hasattr(handler.task, "stage_success"):
            if env_ids is None:
                handler.task.stage_success[:] = False
            else:
                handler.task.stage_success[env_ids] = False
        #print("reset chairman checker")
class _ChairManCheckerSimple(BaseChecker):
    def handles_state_reset(self) -> bool:
            """ChairMan selects and installs its own stage/curriculum state."""
            return True
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.cfg.checkers.stages_chairman_simple import (
            stege0_chacker, stege1_chacker, stege2_chacker,
            stege3_chacker, save_snapshot_chairman
        )
        import random
        import time

        # --- INICIALIZACE PAMĚTI PRO VÝPISY PRŮLOMŮ ---
        # Vytvoří množinu (set) pouze při prvním zavolání checkeru
        if not hasattr(self, "announced_stages"):
            self.announced_stages = set()
            self.announced_stages.add(0) # Stage 0 nás nezajímá, tu už umí od začátku

        SAVE_PROBABILITY = 0.1

        states = handler.get_states()
        # Získáme tenzor se všemi aktuálními stages [num_envs]
        stages = handler.task.reward_functions[0].actual_stage
        num_envs = handler.num_envs if hasattr(handler, "num_envs") else handler.env.num_envs
        device = handler.device if hasattr(handler, "device") else torch.device("cpu")

        # pomocné flagy pro wrapper
        if not hasattr(handler.task, "just_finished"):
            handler.task.just_finished = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if not hasattr(handler.task, "stage_success"):
            handler.task.stage_success = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if not hasattr(handler.task, "completed_stage_events"):
            handler.task.completed_stage_events = torch.full(
                (num_envs,), -1, dtype=torch.long, device=device
            )

        handler.task.just_finished[:] = False
        handler.task.stage_success[:] = False
        # Keep completion logging independent of the reward function, which
        # consumes/reset its own ``completed_stages`` flag in the same step.
        handler.task.completed_stage_events.fill_(-1)

        # --- 1. VYTVOŘENÍ MASEK ---
        mask_0 = (stages == 0)
        mask_1 = (stages == 1)
        mask_2 = (stages == 2)
        mask_3 = (stages == 3)


        # --- 2. HROMADNÝ VÝPOČET PRO KAŽDOU STAGE ---
        term_0, succ_0 = stege0_chacker(states, handler, mask_0)
        term_1, succ_1 = stege1_chacker(states, handler, mask_1)
        term_2, succ_2 = stege2_chacker(states, handler, mask_2)
        term_3, succ_3 = stege3_chacker(states, handler, mask_3)

        # --- 3. SPOJENÍ VÝSLEDKŮ ---
        all_terminated = term_0 | term_1 | term_2 | term_3
        all_success = succ_0 | succ_1 | succ_2 | succ_3
        # --- 4. ZPRACOVÁNÍ ÚSPĚCHŮ ---
        if all_success.any():
            print(f"complete success stage {handler.task.reward_functions[0].actual_stage[all_success]}")
        handler.task.completed_stage_events[all_success] = stages[all_success]
        handler.task.reward_functions[0].actual_stage[all_success] += 1

        handler.task.reward_functions[0].completed_stages[all_success] = 1

        all_terminated[all_success] = False

        # --- 5. UKLÁDÁNÍ SNAPSHOTŮ A LOGOVÁNÍ PRŮLOMŮ ---

        # A) Finále (Stage 4) - Jelikož se Stage 6 neukládá do snapshotů, vypíšeme průlom rovnou
        just_finished = all_success & (stages == 4) # (protože jsme v kroku 4 zvedli stages na 6)
        handler.task.stage_success[:] = just_finished
        handler.task.just_finished[:] = just_finished

        if just_finished.any():
            if 4 not in self.announced_stages:
                print("\n" + "="*50)
                print(f"🏆 ABSOLUTNÍ PRŮLOM! Robot poprvé dokončil celou úlohu (Stage 4)!")
                print("="*50 + "\n")
                self.announced_stages.add(4)

        # B) Náhodný výběr pro uložení snapshotu
        success_to_save = all_success & (stages <= 3)

        if success_to_save.any():
            num_envs = handler.num_envs if hasattr(handler, "num_envs") else handler.env.num_envs
            rand_mask = torch.rand(num_envs, device=handler.device) < SAVE_PROBABILITY

            envs_to_save = (success_to_save & rand_mask).nonzero(as_tuple=False).squeeze(-1)

            if len(envs_to_save) > 0:
                envs_to_save_cpu = envs_to_save.cpu().numpy()
                stages_cpu = stages[envs_to_save].cpu().numpy()

                for i in range(len(envs_to_save_cpu)):
                    env_idx = int(envs_to_save_cpu[i])
                    new_stage = int(stages_cpu[i])

                    # 1. Nejprve fyzicky uložíme snapshot
                    save_snapshot_chairman(handler, env_idx, new_stage)

                    # 2. Pokud se uložení provedlo a stage ještě nebyla oznámena -> Vypiš to!
                    if new_stage not in self.announced_stages:
                        print("\n" + "*"*50)
                        print(f"🚀 PRŮLOM: Robot se poprvé posunul a ULOŽIL stav pro STAGE {new_stage}! (Env: {env_idx})")
                        print("*"*50 + "\n")
                        # Zapíšeme do paměti, ať už to nikdy nevypíše
                        self.announced_stages.add(new_stage)

        return all_terminated
    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        """
        RESET
        """
        from metasim.cfg.checkers.stages_chairman_simple import reset_chairman
        import time
        reset_chairman(handler, env_ids)

        if hasattr(handler.task, "just_finished"):
            if env_ids is None:
                handler.task.just_finished[:] = False
            else:
                handler.task.just_finished[env_ids] = False

        if hasattr(handler.task, "stage_success"):
            if env_ids is None:
                handler.task.stage_success[:] = False
            else:
                handler.task.stage_success[env_ids] = False
        #print("reset chairman checker")


class _ChairMan2Checker(BaseChecker):
    """Run all five Chairman2 stages and publish events/anchors for rewards."""
    def handles_state_reset(self) -> bool:
        return True

    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.cfg.checkers import stages_chairman2 as checks

        task = handler.task
        states = handler.get_states()
        stages = task.reward_functions[0].actual_stage
        task.reward_stage = stages.detach().clone()
        # Rewards are evaluated after transitions; reward_stage keeps shaping
        # assigned to the policy that performed this action (gym_vec_env).
        task.completed_stage_events = torch.full_like(stages, -1)
        task.reward_functions[0].completed_stages.zero_()
        failed, succeeded = checks.evaluate_stages(states, handler, stages)
        if getattr(task, "log_termination_reasons", False) and failed.any():
            metrics = task.chairman2_metrics
            neck = neck_height_tensor(states, handler.robot.name)
            for env_id in failed.nonzero(as_tuple=True)[0].detach().cpu().tolist():
                log.warning(
                    "Chairman2 failure: env={}, stage={}, stage_step={}, "
                    "finite={}, neck_height={:.4f} (min 0.4), upright={:.4f} (min 0.5), "
                    "chair_drift={:.4f} (max 0.15 outside pull), "
                    "robot_drift={:.4f} (max 0.25 in stationary stages), "
                    "lateral={:.4f}, chair_yaw={:.4f}, contact_loss_steps={}",
                    env_id, int(stages[env_id]), int(task.stage_steps[env_id]),
                    bool(metrics["finite"][env_id]), float(neck[env_id]),
                    float(metrics["upright"][env_id]), float(metrics["chair_drift"][env_id]),
                    float(metrics["robot_drift"][env_id]), float(metrics["lateral"][env_id]),
                    float(metrics["chair_yaw"][env_id]), int(task.contact_loss_steps[env_id]),
                )
        task.completed_stage_events[succeeded] = stages[succeeded]
        task.just_finished = succeeded & (stages == checks.NUM_STAGES - 1)
        task.stage_success = task.just_finished.clone()
        stages[succeeded] += 1
        task.reward_functions[0].completed_stages[succeeded] = 1

        for reward in task.reward_functions:
            if hasattr(reward, "control_dt"):
                reward.control_dt = (handler.scenario.sim_params.dt or 0.002) * handler.scenario.decimation
            if hasattr(reward, "metrics"):
                reward.metrics = task.chairman2_metrics
            if hasattr(reward, "termination_events"):
                reward.termination_events = failed
            if hasattr(reward, "robot_anchor"):
                reward.robot_anchor = getattr(task, "chairman_robot_anchor", None)
                reward.chair_anchor = getattr(task, "chairman_chair_anchor", None)
                reward.pull_direction = getattr(task, "chairman_pull_direction", None)

        probability = float(getattr(task, "snapshot_save_probability", 1.0))
        if not 0 <= probability <= 1:
            raise ValueError("snapshot_save_probability must be in [0, 1]")
        if bool(getattr(task, "use_snapshot_curriculum", True)) and probability > 0:
            save = succeeded & ~task.just_finished
            if probability < 1:
                sampled = torch.rand(stages.shape, device=stages.device) < probability
                # Always retain the first entry into a newly reached stage.
                for target_stage in range(1, checks.NUM_STAGES):
                    if not checks.RAM_SNAPSHOT_BUFFER[target_stage]:
                        candidates = (save & (stages == target_stage)).nonzero(as_tuple=True)[0]
                        if candidates.numel():
                            sampled[candidates[0]] = True
                save &= sampled
            ids = save.nonzero(as_tuple=True)[0]
            checks.save_snapshots_chairman(handler, ids, stages[ids])
        entering = (succeeded & ~task.just_finished).nonzero(as_tuple=True)[0]
        if entering.numel():
            checks.begin_stage(states, handler, entering, stages)
        return failed

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        from metasim.cfg.checkers.stages_chairman2 import reset_chairman

        reset_chairman(handler, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        for name in ("just_finished", "stage_success"):
            flags = getattr(handler.task, name, None)
            if flags is not None:
                flags[ids] = False
        events = getattr(handler.task, "completed_stage_events", None)
        if events is not None:
            events[ids] = -1
        reward_stage = getattr(handler.task, "reward_stage", None)
        if reward_stage is not None:
            reward_stage[ids] = handler.task.reward_functions[0].actual_stage[ids]


class _ChairManCheckerSimpleGRPO(BaseChecker):
    def handles_state_reset(self) -> bool:
            """ChairMan selects and installs its own stage/curriculum state."""
            return True
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.cfg.checkers.stages_chairman_simple import (
            common_chairman_checker,
            _robot_near_back_target,
            _robot_is_still,
            _arms_up_ok,
            _chair_moved_back_enough,
            _chair_is_still,
            _robot_facing_forward,
        )

        states = handler.get_states()
        device = handler.device
        num_envs = handler.num_envs if hasattr(handler, "num_envs") else handler.env.num_envs
        idx = torch.arange(num_envs, device=device)

        # pomocné flagy pro wrapper
        if not hasattr(handler.task, "just_finished"):
            handler.task.just_finished = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if not hasattr(handler.task, "stage_success"):
            handler.task.stage_success = torch.zeros(num_envs, dtype=torch.bool, device=device)

        handler.task.just_finished[:] = False
        handler.task.stage_success[:] = False

        # fail logika:
        # - pád
        # - stage timeouty jsou při scenario.dagger == 2 v common_chairman_checker vypnuté
        fail_common = common_chairman_checker(states, handler, idx, stage_id=3)

        robot_near_target = _robot_near_back_target(states, handler, idx)
        robot_still = _robot_is_still(states, handler, idx)
        arms_up = _arms_up_ok(states, handler, idx)
        chair_moved = _chair_moved_back_enough(states, idx)

        # volitelné zpřísnění:
        chair_still = _chair_is_still(states, idx)
        facing_forward = _robot_facing_forward(states, handler, idx)

        success_cond = (
            robot_near_target &
            robot_still &
            arms_up &
            chair_moved
            # & chair_still
            # & facing_forward
        )

        just_finished = success_cond & (~fail_common)

        handler.task.stage_success[:] = just_finished
        handler.task.just_finished[:] = just_finished

        if just_finished.any():
            print("\n" + "=" * 50)
            print("🏆 ÚLOHA SPLNĚNA!")
            print(f"Envy: {just_finished.nonzero(as_tuple=True)[0].tolist()}")
            print("=" * 50 + "\n")

        # Vracíme jen NEÚSPĚŠNÉ terminace.
        # Úspěšné envy se resetnou přes handler.task.just_finished ve wrapperu.
        return fail_common

    def reset(self, handler: BaseSimHandler, env_ids: list[int] | None = None):
        from metasim.cfg.checkers.stages_chairman_simple import reset_chairman

        reset_chairman(handler, env_ids)

        if hasattr(handler.task, "just_finished"):
            if env_ids is None:
                handler.task.just_finished[:] = False
            else:
                handler.task.just_finished[env_ids] = False

        if hasattr(handler.task, "stage_success"):
            if env_ids is None:
                handler.task.stage_success[:] = False
            else:
                handler.task.stage_success[env_ids] = False
## FIXME: This checker should be removed!
@configclass
class _PackageChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        states = handler.get_states()
        terminated = []
        for state in states:
            package_pos = state["metasim_body_package/package"]["pos"]
            target_pos = state["metasim_body_target/target"]["pos"]
            package_target_dist = torch.norm(package_pos - target_pos)

            if package_target_dist < 0.1:
                terminated.append(True)
            else:
                terminated.append(False)
        return torch.tensor(terminated)


## FIXME: This checker should be removed!
@configclass
class _PowerliftChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        from metasim.utils.humanoid_robot_util import robot_position

        states = handler.get_states()
        terminated = []
        for state in states:
            if robot_position(state, handler.robot.name)[2] < 0.2:
                terminated.append(True)
            else:
                terminated.append(False)
        return torch.tensor(terminated)


## FIXME: This checker should be removed!
@configclass
class _SpoonChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        states = handler.get_states()
        terminated = [False] * len(states)
        return torch.tensor(terminated)


## FIXME: This checker should be removed!
@configclass
class _HighbarChecker(BaseChecker):
    def check(self, handler: BaseSimHandler) -> torch.BoolTensor:
        states = handler.get_states()
        terminated = [False] * len(states)
        return torch.tensor(terminated)
