# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Sequence
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.assets import RigidObject
from .piper_grasping_env_cfg import PiperGraspingEnvCfg
from isaaclab.sensors import CameraCfg , TiledCamera , TiledCameraCfg


class PiperGraspingEnv(DirectRLEnv):
    cfg: PiperGraspingEnvCfg

    def __init__(self, cfg: PiperGraspingEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._arm_joint_idx, _ = self.robot.find_joints(self.cfg.arm_joint_name)
        self._gripper_idx, _ = self.robot.find_joints(self.cfg.gripper_name)
        self._ee_body_ids = self.robot.find_bodies(self.cfg.ee_body_name, preserve_order=True)[0][0]

        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel

        self.ee_jacobi_id = self._ee_body_ids - 1
        self.jacobian_joint_ids = self._arm_joint_idx


    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.cfg.cabinet_cfg.func(
            "/World/envs/env_.*/Cabinet",
            self.cfg.cabinet_cfg,
            translation=(0.60822, 0.0, 0.0),
            orientation=(0.0, 0.0, 0.0, 1.0),
        )
        
        self.airplane = RigidObject(self.cfg.airplane_cfg)
        self.scene.rigid_objects["airplane"] = self.airplane

        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        # add articulation to scene
        self.scene.articulations["robot"] = self.robot
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        # self.watch_tiled_camera_cfg = TiledCameraCfg(
        # prim_path="/World/WatchCamera",
        # update_period=0.01,
        # height=480,
        # width=640,
        # data_types=["rgb"],
        # spawn=sim_utils.PinholeCameraCfg(
        #     focal_length=13.5, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
        # ),
        # offset=CameraCfg.OffsetCfg(pos=(-0.24739, -0.43826, 0.39762), rot=(0.69763, 0.50626, -0.35473, -0.36219), convention="opengl"),
        # )
        # self.watch_tiled_camera = TiledCamera(self.watch_tiled_camera_cfg)
        # self.scene.sensors["watch_tiled_camera"] = self.watch_tiled_camera

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()

    def _apply_action(self) -> None:
        joint_actions = self.actions[:, : len(self._arm_joint_idx)] * self.cfg.action_scale
        gripper_actions = self.actions[:, len(self._arm_joint_idx) :] * self.cfg.gripper_action_scale

        self.robot.set_joint_position_target(joint_actions, joint_ids=self._arm_joint_idx)
        self.robot.set_joint_position_target(gripper_actions, joint_ids=self._gripper_idx)

    def _get_observations(self) -> dict:
        joint_pos = self.robot.data.joint_pos[:, self._arm_joint_idx]
        joint_vel = self.robot.data.joint_vel[:, self._arm_joint_idx]
        gripper_pos = self.robot.data.joint_pos[:, self._gripper_idx]
        gripper_vel = self.robot.data.joint_vel[:, self._gripper_idx]
        # cam_rgb = self.scene['watch_tiled_camera'].data.output['rgb'].squeeze().cpu().numpy()
        observations = {"joint_pos": joint_pos , 
                        "joint_vel": joint_vel ,
                        "gripper_pos": gripper_pos,
                        "gripper_vel": gripper_vel,
                        # "cam_rgb": cam_rgb
                        }
        return observations


    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_out = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]

        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.joint_pos[env_ids] = joint_pos
        self.joint_vel[env_ids] = joint_vel

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
