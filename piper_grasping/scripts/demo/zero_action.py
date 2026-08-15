# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to run a keyboard teleoperation with Isaac Lab manipulation environments."""

import argparse
import traceback
from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Keyboard teleoperation for Isaac Lab environments.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument(
    "--task",
    type=str,
    default="Piper-Grasping-Direct-v0",
    help="Name of the task.",
)
parser.add_argument("--data_path", type=str, default=None, help="path of the data.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(headless=args_cli.headless  , enable_cameras=True)
simulation_app = app_launcher.app

"""Rest everything follows."""


import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg
import piper_grasping.tasks

def main():
    """Running keyboard teleoperation with Isaac Lab manipulation environment."""
    # parse configuration
    print(f"[zero_action] Loading task: {args_cli.task}", flush=True)
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )

    print("[zero_action] Creating environment...", flush=True)
    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        # reset environment
        print("[zero_action] Resetting environment...", flush=True)
        env.reset()

        num_envs = env.unwrapped.num_envs
        action_dim = env.unwrapped.single_action_space.shape[0]
        device = env.unwrapped.device
        zero_action = torch.zeros((num_envs, action_dim), device=device)
        print(f"[zero_action] Stepping zero action with shape {tuple(zero_action.shape)} on {device}.", flush=True)

        while simulation_app.is_running():
            env.step(zero_action)
    finally:
        env.close()


if __name__ == "__main__":
    # run the main function
    exit_code = 0
    try:
        main()
    except BaseException as exc:
        exit_code = 1
        print(f"[zero_action] ERROR: {exc!r}", flush=True)
        traceback.print_exc()
    finally:
        # close sim app
        simulation_app.close()
    raise SystemExit(exit_code)
