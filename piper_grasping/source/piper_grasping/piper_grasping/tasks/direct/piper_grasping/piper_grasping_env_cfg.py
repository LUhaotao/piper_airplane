# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from piper_grasping.robot_CFG.PIPER_CFG import PIPER_CFG
from isaaclab.assets import RigidObjectCfg

@configclass
class PiperGraspingEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 4
    episode_length_s = 5.0
    # - spaces definition
    action_space = 8
    observation_space = 16
    action_scale = 1.0
    gripper_action_scale = 1.0

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)

    # robot(s)
    robot_cfg: ArticulationCfg = PIPER_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    cabinet_cfg: sim_utils.UsdFileCfg = sim_utils.UsdFileCfg(
        usd_path=os.path.join("/workspace/airplane/assets/cabinet", "cabinet.usd"),
    )
    airplane_cfg = RigidObjectCfg(
            prim_path="/World/envs/env_.*/Airplane",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.61023, 0.03406, 0.09183], rot=(0.99409 , 0.07553 , -0.02445 , 0.07402)),
            spawn=sim_utils.UsdFileCfg(
                usd_path=os.path.join("/workspace/airplane/assets/toy_airplane", "airplane.usd"),
            ),)

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

    arm_joint_name = "joint[1-6]"
    gripper_name = "joint[7-8]"
    ee_body_name = "link6"
