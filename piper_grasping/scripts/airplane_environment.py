"""Task-level API wrapper for the Piper airplane extraction environment.

This file exposes a small set of methods that students can call from
``piper_airplane_solution.py`` without touching Isaac Lab internals.
"""

from __future__ import annotations
import os
import sys
import gymnasium as gym
import numpy as np
import torch
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import matrix_from_quat, quat_inv, quat_slerp, subtract_frame_transforms
from isaaclab_tasks.utils import parse_env_cfg

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AIRPLANE_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))
EXTENSION_SOURCE_DIR = os.path.join(PROJECT_ROOT, "source", "piper_grasping")

for path in (AIRPLANE_ROOT, EXTENSION_SOURCE_DIR):
    if path not in sys.path:
        sys.path.append(path)

import piper_grasping.tasks  # noqa: E402,F401

class PiperAirplaneEnv:
    """Convenience wrapper around the single-env Piper Isaac Lab task."""

    def __init__(
        self,
        gym_env,
        *,
        command_type: str = "pose",
        ik_method: str = "dls",
        dls_lambda: float = 0.05,
        ik_gain: float = 0.6,
        gripper_open: float = 0.04,
        gripper_closed: float = 0.0,
    ):
        """Create the wrapper and initialize the differential IK controller."""

        self.env = gym_env
        self.unwrapped = gym_env.unwrapped
        self.robot = self.unwrapped.robot
        self.airplane = self.unwrapped.airplane
        self.device = self.unwrapped.device
        self.command_type = command_type
        self.gripper_open = float(gripper_open)
        self.gripper_closed = float(gripper_closed)
        self.gripper_value = self.gripper_open
        self.elapsed_steps = 0

        if self.unwrapped.num_envs != 1:
            raise ValueError("PiperAirplaneEnv currently supports num_envs=1 only.")
        self.ik_controller = self._build_ik_controller(ik_method, dls_lambda, ik_gain)

    # ------------------------------------------------------------------------- #
    # Reset and raw stepping
    # ------------------------------------------------------------------------- #
    def reset(
        self,
    ) -> None:
        """Reset robot and the airplane inside the cabinet."""
        self.env.reset()
        self.ik_controller.reset()

    def step(self, action) -> None:
        """Advance the environment with an 8-D action.

        Action format is ``[joint1..joint6, gripper_joint7, gripper_joint8]``.
        """

        obs = self.env.step(action)
        return obs

    def close(self) -> None:
        """Close the underlying Isaac Lab environment."""

        self.env.close()

    def _gripper_action(self, gripper_value: float) -> torch.Tensor:
        """Build an action that holds the arm still and commands both gripper joints."""
        arm_joint_pos = self.robot.data.joint_pos[:, self.env.unwrapped._arm_joint_idx]
        gripper_joint_pos = torch.full(
            (arm_joint_pos.shape[0], len(self.env.unwrapped._gripper_idx)),
            float(gripper_value),
            dtype=arm_joint_pos.dtype,
            device=arm_joint_pos.device,
        )
        return torch.cat((arm_joint_pos, gripper_joint_pos), dim=-1)

    def _hold_gripper(self, gripper_value: float, seconds: int = 30) -> None:
        """Keep sending a gripper target for several environment steps."""

        self.gripper_value = float(gripper_value)
        num_steps = max(1, seconds)
        for _ in range(num_steps):
            obs = self.step(self._gripper_action(self.gripper_value))

    def open_gripper(self, seconds: int = 30) -> None:
        """Open the gripper while holding the current arm joint positions.

        Args:
            seconds: Number of environment steps to keep sending the open command.
        """

        self._hold_gripper(self.gripper_open, seconds=seconds)

    def close_gripper(self, seconds: int = 30) -> None:
        """Close the gripper while holding the current arm joint positions.

        Args:
            seconds: Number of environment steps to keep sending the close command.
        """

        self._hold_gripper(self.gripper_closed, seconds=seconds)

    # ------------------------------------------------------------------------- #
    # IK waypoint control
    # ------------------------------------------------------------------------- #
    def _build_ik_controller(self, ik_method: str, dls_lambda: float, ik_gain: float) -> DifferentialIKController:
        if ik_method == "dls":
            ik_params = {"lambda_val": dls_lambda}
        elif ik_method == "svd":
            ik_params = {"k_val": ik_gain, "min_singular_value": 1e-5}
        else:
            ik_params = {"k_val": ik_gain}
        cfg = DifferentialIKControllerCfg(
            command_type=self.command_type,
            use_relative_mode=False,
            ik_method=ik_method,
            ik_params=ik_params,
        )
        return DifferentialIKController(cfg=cfg, num_envs=1, device=self.device)
    
    def move_ee_to(
        self,
        target_pos_w,
        target_quat_wxyz=None,
        seconds: int = 100,
        gripper_open: bool | None = None,
    ) -> None:
        """Move the end effector toward a world-frame target pose with IK.

        Args:
            target_pos_w: Target world position ``[x, y, z]`` in meters.
            target_quat_wxyz: Optional target world quaternion ``[w, x, y, z]``.
            seconds: Number of interpolation/control steps to execute.
            gripper_open: ``True`` keeps the gripper open during the move,
                ``False`` keeps it closed, and ``None`` keeps the current value.
        """

        if gripper_open is not None:
            self.gripper_value = self.gripper_open if gripper_open else self.gripper_closed

        start_pos_b, start_quat_b = self._compute_ee_pose_b(self.robot, self.env.unwrapped._ee_body_ids)
        target_pos_b, target_quat_b = self._world_pose_to_base(target_pos_w, target_quat_wxyz)

        num_steps = max(2, int(seconds))
        for step_id in range(num_steps):
            alpha = float(step_id + 1) / float(num_steps)
            pos_cmd_b = (1.0 - alpha) * start_pos_b + alpha * target_pos_b
            quat_cmd_b = quat_slerp(start_quat_b[0], target_quat_b[0], alpha).unsqueeze(0)
            self.ik_step(pos_cmd_b, quat_cmd_b)



    def ik_step(self, target_pos_b: torch.Tensor, target_quat_b: torch.Tensor) -> None:
        """Run one differential IK step toward a base-frame target pose."""

        ee_pos_b, ee_quat_b = self._compute_ee_pose_b(self.robot, self.env.unwrapped._ee_body_ids)
        jacobian_b = self._compute_jacobian_b(self.robot, self.env.unwrapped.ee_jacobi_id, self.env.unwrapped.jacobian_joint_ids)
        joint_pos = self.robot.data.joint_pos[:, self.env.unwrapped._arm_joint_idx]
        self._set_ik_command(target_pos_b, target_quat_b)
        joint_pos_des = self.ik_controller.compute(ee_pos_b, ee_quat_b, jacobian_b, joint_pos)
        gripper_des = torch.full(
            (joint_pos_des.shape[0], len(self.env.unwrapped._gripper_idx)),
            self.gripper_value,
            dtype=joint_pos_des.dtype,
            device=joint_pos_des.device,
        )
        action = torch.cat((joint_pos_des, gripper_des), dim=-1)
        obs = self.step(action)
        
    def _set_ik_command(self, pos_b: torch.Tensor, quat_b: torch.Tensor) -> None:
        if self.command_type == "position":
            self.ik_controller.set_command(pos_b, ee_quat=quat_b)
        else:
            self.ik_controller.set_command(torch.cat((pos_b, quat_b), dim=-1))

    def _compute_jacobian_b(self,robot, ee_jacobi_id: int, jacobian_joint_ids: list[int]) -> torch.Tensor:
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_id, :, jacobian_joint_ids].clone()
        base_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    # ------------------------------------------------------------------------- #
    # Internal helpers
    # ------------------------------------------------------------------------- #
    def _world_pose_to_base(self, pos_w, quat_wxyz=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert a target pose from world frame to the robot base frame."""

        pos_w_t = self._as_row_tensor(pos_w, self.device)
        if quat_wxyz is None:
            quat_w_t = self.robot.data.body_pose_w[:, self.env.unwrapped._ee_body_ids, 3:7]
        else:
            quat_w_t = self._as_row_tensor(quat_wxyz, self.device)
        root_pose_w = self.robot.data.root_pose_w
        return subtract_frame_transforms(root_pose_w[:, :3], root_pose_w[:, 3:7], pos_w_t, quat_w_t)
    
    
    def _as_row_tensor(self , value, device: str, dtype=torch.float32) -> torch.Tensor:
        """Convert an input value to a single-row tensor on the target device."""

        tensor = torch.as_tensor(value, dtype=dtype, device=device)
        return tensor.reshape(1, -1)


    def _compute_ee_pose_b(self, robot, ee_body_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute end-effector pose in the robot base frame."""

        ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
        root_pose_w = robot.data.root_pose_w
        return subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3],
            ee_pose_w[:, 3:7],
        )
    
    # ------------------------------------------------------------------------- #
    # Student-facing state query APIs
    # ------------------------------------------------------------------------- #
    def get_airplane_position(self) -> np.ndarray:
        """Return the toy airplane world position ``[x, y, z]`` in meters."""

        return self.airplane.data.root_pos_w[0].detach().cpu().numpy().copy()

    def get_ee_pose_w(self) -> tuple[np.ndarray, np.ndarray]:
        """Return end-effector world pose as ``(position, quaternion)``.

        The position is ``[x, y, z]`` in meters and the quaternion is
        ``[w, x, y, z]``.
        """

        ee_pose_w = self.robot.data.body_pose_w[:, self.env.unwrapped._ee_body_ids][0]
        ee_pose_w = ee_pose_w.detach().cpu().numpy()
        return ee_pose_w[:3].copy(), ee_pose_w[3:7].copy()

    def get_ee_pose_b(self) -> tuple[np.ndarray, np.ndarray]:
        """Return end-effector pose in the robot base frame.

        The return format is ``(position, quaternion)`` with quaternion order
        ``[w, x, y, z]``.
        """

        ee_pos_b, ee_quat_b = self._compute_ee_pose_b(
            self.robot,
            self.env.unwrapped._ee_body_ids,
        )
        return (
            ee_pos_b[0].detach().cpu().numpy().copy(),
            ee_quat_b[0].detach().cpu().numpy().copy(),
        )
    

def make_piper_airplane_env(
    task: str = "Piper-Grasping-Direct-v0",
    device: str = "cuda:0",
    use_fabric: bool = True,
    **wrapper_kwargs,
) -> PiperAirplaneEnv:
    """Create the single-environment Isaac Lab task wrapper."""

    env_cfg = parse_env_cfg(task, device=device, num_envs=1, use_fabric=use_fabric)
    gym_env = gym.make(task, cfg=env_cfg)
    return PiperAirplaneEnv(gym_env, **wrapper_kwargs)
