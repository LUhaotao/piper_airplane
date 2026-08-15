"""Student solution for the Piper airplane extraction task.

Your task is to complete ``solve_piper_airplane``.  The goal is to control the
Piper robot arm to pull the toy airplane out of the cabinet.  

Do not modify the environment or evaluator for submission; put your solution in
``solve_piper_airplane`` only.
"""

from __future__ import annotations

import torch

from airplane_environment import PiperAirplaneEnv


def solve_piper_airplane(env: PiperAirplaneEnv) -> None:
    """Complete this function to solve the task.

    Objective:
        Use the Piper robot arm to extract the toy airplane from the cabinet.

    Suggested strategy:
        1. Move the end effector close to the airplane.
        2. Open the gripper and approach a grasp/contact pose.
        3. Close the gripper or make stable contact with the airplane.
        4. Pull the airplane out of the cabinet.
        5. Stop when the airplane is clearly outside the cabinet.

    The code below is only a minimal baseline that keeps the robot still. Replace
    it with your own manipulation policy.
    """

    robot = env.robot
    arm_joint_pos = robot.data.joint_pos[:, env.unwrapped._arm_joint_idx]
    gripper_joint_pos = robot.data.joint_pos[:, env.unwrapped._gripper_idx]
    action = torch.cat((arm_joint_pos, gripper_joint_pos), dim=-1)

    for _ in range(120):
        env.step(action)
        print("This is an example!")
