"""Keyboard teleoperation for Piper using Isaac Lab's Differential IK controller.

Controls:
    W/S: move target +X/-X in Piper base frame
    A/D: move target +Y/-Y in Piper base frame
    Q/E: move target +Z/-Z in Piper base frame
    Z/X: rotate target roll +/- (only with --command_type pose)
    T/G: rotate target pitch +/- (only with --command_type pose)
    C/V: rotate target yaw +/- (only with --command_type pose)
    K: toggle gripper open/close
    R: reset robot to zero joint state
    ESC: quit
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from dataclasses import dataclass

from isaaclab.app import AppLauncher


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Differential IK keyboard teleoperation for Piper.")
    parser.add_argument("--task", type=str, default="Piper-Grasping-Direct-v0", help="Isaac Lab task name.")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of environments. This script controls env 0.")
    parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O.")
    parser.add_argument("--ee_body_name", type=str, default="link6", help="Piper end-effector body used by IK.")
    parser.add_argument("--command_type", choices=["position", "pose"], default="position", help="IK command type.")
    parser.add_argument("--ik_method", choices=["pinv", "svd", "trans", "dls"], default="dls", help="IK inverse method.")
    parser.add_argument("--dls_lambda", type=float, default=0.05, help="Damping coefficient for DLS IK.")
    parser.add_argument("--ik_gain", type=float, default=0.6, help="Scaling for pinv/svd/trans IK methods.")
    parser.add_argument("--pos_speed", type=float, default=0.18, help="Target translation speed in m/s.")
    parser.add_argument("--rot_speed", type=float, default=0.8, help="Target rotation speed in rad/s.")
    parser.add_argument("--gripper_open", type=float, default=0.04, help="Open position for joint7 and joint8.")
    parser.add_argument("--gripper_closed", type=float, default=0.0, help="Closed position for joint7 and joint8.")
    parser.add_argument("--gripper_speed", type=float, default=0.08, help="Gripper open/close speed in m/s.")
    parser.add_argument("--start_gripper_open", action="store_true", default=False, help="Start with the gripper opened.")

    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


args_cli = _parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import carb
import gymnasium as gym
import numpy as np
import omni
import torch
from scipy.spatial.transform import Rotation

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import matrix_from_quat, quat_inv, subtract_frame_transforms
from isaaclab_tasks.utils import parse_env_cfg


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AIRPLANE_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))
EXTENSION_SOURCE_DIR = os.path.join(PROJECT_ROOT, "source", "piper_grasping")

for path_item in (AIRPLANE_ROOT, EXTENSION_SOURCE_DIR):
    if path_item not in sys.path:
        sys.path.append(path_item)

import piper_grasping.tasks  # noqa: F401, E402


ARM_JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINT_NAMES = ["joint7", "joint8"]


@dataclass
class TeleopCommand:
    reset_requested: bool = False
    gripper_toggle_requested: bool = False
    quit_requested: bool = False


@dataclass
class GripperState:
    open_position: float
    closed_position: float
    speed: float
    is_open: bool
    value: float
    target: float

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "GripperState":
        target = args.gripper_open if args.start_gripper_open else args.gripper_closed
        return cls(
            open_position=args.gripper_open,
            closed_position=args.gripper_closed,
            speed=args.gripper_speed,
            is_open=args.start_gripper_open,
            value=target,
            target=target,
        )

    def close(self) -> None:
        self.is_open = False
        self.target = self.closed_position
        self.value = self.closed_position

    def toggle(self) -> str:
        self.is_open = not self.is_open
        self.target = self.open_position if self.is_open else self.closed_position
        return "open" if self.is_open else "closed"

    def advance(self, dt: float) -> None:
        self.value = _advance_scalar(self.value, self.target, self.speed, dt)


class KeyboardIKTeleop:
    """Keyboard wrapper that exposes target-space deltas and edge-triggered commands."""

    POS_KEYS = {
        "W": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "S": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        "A": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "D": np.array([0.0, -1.0, 0.0], dtype=np.float32),
        "Q": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "E": np.array([0.0, 0.0, -1.0], dtype=np.float32),
    }
    ROT_KEYS = {
        "Z": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "X": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        "T": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "G": np.array([0.0, -1.0, 0.0], dtype=np.float32),
        "C": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "V": np.array([0.0, 0.0, -1.0], dtype=np.float32),
    }

    def __init__(self, pos_speed: float, rot_speed: float, pose_mode: bool):
        self.pos_speed = pos_speed
        self.rot_speed = rot_speed
        self.pose_mode = pose_mode
        self.command = TeleopCommand()
        self._pressed: set[str] = set()
        self._edge_keys_down: set[str] = set()
        self._rotation_warning_printed = False
        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._sub_keyboard = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_keyboard_event)

    def __del__(self):
        if hasattr(self, "_input") and hasattr(self, "_keyboard") and hasattr(self, "_sub_keyboard"):
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._sub_keyboard)

    @property
    def motion_keys(self) -> set[str]:
        return set(self.POS_KEYS) | set(self.ROT_KEYS)

    def advance(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        delta_pos = np.zeros(3, dtype=np.float32)
        delta_rpy = np.zeros(3, dtype=np.float32)

        for key in self._pressed:
            if key in self.POS_KEYS:
                delta_pos += self.POS_KEYS[key] * self.pos_speed * dt
            elif key in self.ROT_KEYS:
                delta_rpy += self.ROT_KEYS[key] * self._rotation_step(dt)

        return delta_pos, delta_rpy

    def consume_command(self) -> TeleopCommand:
        command = self.command
        self.command = TeleopCommand()
        return command

    def _rotation_step(self, dt: float) -> float:
        if self.pose_mode:
            return self.rot_speed * dt
        if not self._rotation_warning_printed:
            print("[keyboard_teleoperation] Rotation keys require --command_type pose.", flush=True)
            self._rotation_warning_printed = True
        return 0.0

    def _on_keyboard_event(self, event, *args, **kwargs):
        key = _event_key_name(event)
        if key is None:
            return True

        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self._handle_key_press(key)
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self._pressed.discard(key)
            self._edge_keys_down.discard(key)
        return True

    def _handle_key_press(self, key: str) -> None:
        if key in self.motion_keys:
            self._pressed.add(key)
        elif key == "R" and key not in self._edge_keys_down:
            self._edge_keys_down.add(key)
            self.command.reset_requested = True
        elif key == "K" and key not in self._edge_keys_down:
            self._edge_keys_down.add(key)
            self.command.gripper_toggle_requested = True
        elif key == "ESCAPE":
            self.command.quit_requested = True


def _event_key_name(event) -> str | None:
    event_input = getattr(event, "input", None)
    if event_input is None:
        return None
    if isinstance(event_input, str):
        return event_input.upper()
    key_name = getattr(event_input, "name", None)
    return str(key_name if key_name is not None else event_input).upper()


def _advance_scalar(current: float, target: float, speed: float, dt: float) -> float:
    max_delta = max(speed * dt, 0.0)
    if abs(target - current) <= max_delta:
        return target
    return current + max_delta if target > current else current - max_delta


def _build_ik_controller(args: argparse.Namespace, num_envs: int, device: str) -> DifferentialIKController:
    if args.ik_method == "dls":
        ik_params = {"lambda_val": args.dls_lambda}
    elif args.ik_method == "svd":
        ik_params = {"k_val": args.ik_gain, "min_singular_value": 1e-5}
    else:
        ik_params = {"k_val": args.ik_gain}

    cfg = DifferentialIKControllerCfg(
        command_type=args.command_type,
        use_relative_mode=False,
        ik_method=args.ik_method,
        ik_params=ik_params,
    )
    return DifferentialIKController(cfg=cfg, num_envs=num_envs, device=device)


def _compute_ee_pose_b(robot, ee_body_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
    root_pose_w = robot.data.root_pose_w
    return subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        ee_pose_w[:, 0:3],
        ee_pose_w[:, 3:7],
    )


def _compute_jacobian_b(robot, ee_jacobi_id: int, jacobian_joint_ids: list[int]) -> torch.Tensor:
    jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_id, :, jacobian_joint_ids].clone()
    base_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
    jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
    jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])
    return jacobian


def _apply_target_delta(
    command_type: str,
    target_pos_b: torch.Tensor,
    target_quat_b: torch.Tensor,
    delta_pos: np.ndarray,
    delta_rpy: np.ndarray,
) -> bool:
    changed = False
    if np.any(delta_pos):
        delta_pos_t = torch.as_tensor(delta_pos, dtype=target_pos_b.dtype, device=target_pos_b.device).unsqueeze(0)
        target_pos_b[:] = target_pos_b + delta_pos_t
        changed = True

    if command_type == "pose" and np.any(delta_rpy):
        quat_wxyz = target_quat_b[0].detach().cpu().numpy()
        current_rot = Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        next_quat_xyzw = (current_rot * Rotation.from_euler("XYZ", delta_rpy)).as_quat()
        target_quat_b[:] = torch.tensor(
            [next_quat_xyzw[3], next_quat_xyzw[0], next_quat_xyzw[1], next_quat_xyzw[2]],
            dtype=target_quat_b.dtype,
            device=target_quat_b.device,
        ).unsqueeze(0)
        changed = True
    return changed


def _set_gripper(robot, gripper_joint_ids: list[int], value: float) -> None:
    target = torch.full((1, len(gripper_joint_ids)), value, dtype=robot.data.joint_pos.dtype, device=robot.device)
    robot.set_joint_position_target(target, joint_ids=gripper_joint_ids)


def _set_ik_command(
    args: argparse.Namespace,
    ik_controller: DifferentialIKController,
    target_pos_b: torch.Tensor,
    target_quat_b: torch.Tensor,
) -> None:
    if args.command_type == "position":
        ik_controller.set_command(target_pos_b, ee_quat=target_quat_b)
    else:
        ik_controller.set_command(torch.cat((target_pos_b, target_quat_b), dim=-1))


def _clamp_joint_targets(robot, joint_targets: torch.Tensor, joint_ids: list[int]) -> torch.Tensor:
    limits = robot.data.soft_joint_pos_limits[:, joint_ids]
    return torch.max(torch.min(joint_targets, limits[..., 1]), limits[..., 0])


def _step_sim(env, render: bool = True) -> None:
    env.unwrapped.scene.write_data_to_sim()
    env.unwrapped.sim.step(render=render)
    env.unwrapped.scene.update(env.unwrapped.physics_dt)


def _hard_hold_arm_state(
    env,
    robot,
    arm_joint_ids: list[int],
    gripper_joint_ids: list[int],
    arm_hold_target: torch.Tensor,
    gripper_value: float,
    render: bool,
) -> None:
    # Only teleport arm joints. The gripper stays physics-driven to avoid tunneling through objects.
    joint_pos = robot.data.joint_pos.detach().clone()
    joint_vel = robot.data.joint_vel.detach().clone()
    joint_pos[:, arm_joint_ids] = arm_hold_target
    joint_vel[:, arm_joint_ids] = 0.0
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(arm_hold_target, joint_ids=arm_joint_ids)
    _set_gripper(robot, gripper_joint_ids, gripper_value)
    _step_sim(env, render=render)


def _print_help() -> None:
    print(
        "\n[keyboard_teleoperation] Controls\n"
        "  Hold W/S A/D Q/E : move target in Piper base frame\n"
        "  Hold Z/X T/G C/V : rotate target roll/pitch/yaw (only --command_type pose)\n"
        "  K : toggle gripper open/close\n"
        "  R : reset robot to zero joint state\n"
        "  ESC : quit\n",
        flush=True,
    )


class PiperTeleoperation:
    def __init__(self, args: argparse.Namespace, env):
        self.args = args
        self.env = env
        self.robot = env.unwrapped.robot
        self.ik_controller = _build_ik_controller(args, env.unwrapped.num_envs, env.unwrapped.device)
        self.gripper = GripperState.from_args(args)
        self.arm_hold_target: torch.Tensor | None = None
        self.target_pos_b: torch.Tensor | None = None
        self.target_quat_b: torch.Tensor | None = None
        self._resolve_robot_handles()

    def initialize(self) -> None:
        self.reset_to_zero(print_message=False)
        self._sync_target_to_current_ee()
        print(
            f"[keyboard_teleoperation] Initial joint_pos="
            f"{self.robot.data.joint_pos[0].detach().cpu().numpy().round(5).tolist()}",
            flush=True,
        )

    def run_interactive(self) -> None:
        teleop = KeyboardIKTeleop(
            self.args.pos_speed,
            self.args.rot_speed,
            pose_mode=self.args.command_type == "pose",
        )
        _print_help()
        print(
            f"[keyboard_teleoperation] Initial target pos="
            f"{self.target_pos_b[0].detach().cpu().numpy().round(4).tolist()} "
            f"quat(wxyz)={self.target_quat_b[0].detach().cpu().numpy().round(4).tolist()}",
            flush=True,
        )

        while simulation_app.is_running():
            command = teleop.consume_command()
            if command.quit_requested:
                break
            self._handle_command(command)

            self.gripper.advance(self.env.unwrapped.physics_dt)
            delta_pos, delta_rpy = teleop.advance(self.env.unwrapped.physics_dt)
            target_changed = _apply_target_delta(
                self.args.command_type,
                self.target_pos_b,
                self.target_quat_b,
                delta_pos,
                delta_rpy,
            )

            if target_changed:
                self._run_ik_step()
            else:
                self._hold_current_state()

    def reset_to_zero(self, print_message: bool = True) -> None:
        self.arm_hold_target = torch.zeros(
            (self.env.unwrapped.num_envs, len(self.arm_joint_ids)),
            device=self.robot.device,
        )
        self.gripper.close()
        _hard_hold_arm_state(
            self.env,
            self.robot,
            self.arm_joint_ids,
            self.gripper_joint_ids,
            self.arm_hold_target,
            self.gripper.value,
            render=not self.args.headless,
        )
        self._sync_target_to_current_ee()
        if print_message:
            print("[keyboard_teleoperation] Robot reset to zero joint state.", flush=True)

    def _resolve_robot_handles(self) -> None:
        print(f"[keyboard_teleoperation] Isaac Lab joints: {self.robot.data.joint_names}", flush=True)
        print(f"[keyboard_teleoperation] Isaac Lab bodies: {self.robot.data.body_names}", flush=True)

        self.arm_joint_ids, arm_joint_names = self.robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
        self.gripper_joint_ids, gripper_joint_names = self.robot.find_joints(GRIPPER_JOINT_NAMES, preserve_order=True)
        ee_body_ids, ee_body_names = self.robot.find_bodies(self.args.ee_body_name, preserve_order=True)

        if arm_joint_names != ARM_JOINT_NAMES:
            raise RuntimeError(f"Arm joint mismatch. Expected {ARM_JOINT_NAMES}, got {arm_joint_names}")
        if gripper_joint_names != GRIPPER_JOINT_NAMES:
            raise RuntimeError(f"Gripper joint mismatch. Expected {GRIPPER_JOINT_NAMES}, got {gripper_joint_names}")
        if len(ee_body_ids) != 1:
            raise RuntimeError(f"Expected exactly one EE body for {self.args.ee_body_name}, got {ee_body_names}")

        self.ee_body_id = ee_body_ids[0]
        if self.robot.is_fixed_base:
            self.ee_jacobi_id = self.ee_body_id - 1
            self.jacobian_joint_ids = self.arm_joint_ids
        else:
            self.ee_jacobi_id = self.ee_body_id
            self.jacobian_joint_ids = [joint_id + 6 for joint_id in self.arm_joint_ids]

        print(
            f"[keyboard_teleoperation] IK body={ee_body_names[0]} body_id={self.ee_body_id} "
            f"jacobian_id={self.ee_jacobi_id} command_type={self.args.command_type}",
            flush=True,
        )

    def _sync_target_to_current_ee(self) -> None:
        self.target_pos_b, self.target_quat_b = _compute_ee_pose_b(self.robot, self.ee_body_id)
        self.target_pos_b = self.target_pos_b.clone()
        self.target_quat_b = self.target_quat_b.clone()
        self.ik_controller.reset()
        _set_ik_command(self.args, self.ik_controller, self.target_pos_b, self.target_quat_b)

    def _handle_command(self, command: TeleopCommand) -> None:
        if command.reset_requested:
            self.reset_to_zero()
        if command.gripper_toggle_requested:
            state = self.gripper.toggle()
            print(f"[keyboard_teleoperation] Gripper target {state}: {self.gripper.target}", flush=True)

    def _run_ik_step(self) -> None:
        ee_pos_b, ee_quat_b = _compute_ee_pose_b(self.robot, self.ee_body_id)
        jacobian_b = _compute_jacobian_b(self.robot, self.ee_jacobi_id, self.jacobian_joint_ids)
        joint_pos = self.robot.data.joint_pos[:, self.arm_joint_ids]

        _set_ik_command(self.args, self.ik_controller, self.target_pos_b, self.target_quat_b)
        joint_pos_des = self.ik_controller.compute(ee_pos_b, ee_quat_b, jacobian_b, joint_pos)
        joint_pos_des = _clamp_joint_targets(self.robot, joint_pos_des, self.arm_joint_ids)

        self.robot.set_joint_position_target(joint_pos_des, joint_ids=self.arm_joint_ids)
        _set_gripper(self.robot, self.gripper_joint_ids, self.gripper.value)
        _step_sim(self.env, render=not self.args.headless)
        self.arm_hold_target = joint_pos_des.detach().clone()

    def _hold_current_state(self) -> None:
        _hard_hold_arm_state(
            self.env,
            self.robot,
            self.arm_joint_ids,
            self.gripper_joint_ids,
            self.arm_hold_target,
            self.gripper.value,
            render=not self.args.headless,
        )


def main() -> None:
    if args_cli.num_envs != 1:
        print("[keyboard_teleoperation] This script controls env 0; forcing num_envs=1.", flush=True)
        args_cli.num_envs = 1

    print(f"[keyboard_teleoperation] Loading task: {args_cli.task}", flush=True)
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    env = gym.make(args_cli.task, cfg=env_cfg)

    try:
        env.reset()
        controller = PiperTeleoperation(args_cli, env)
        controller.initialize()
        controller.run_interactive()
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException as exc:
        exit_code = 1
        print(f"[keyboard_teleoperation] ERROR: {exc!r}", flush=True)
        traceback.print_exc()
    finally:
        simulation_app.close()
    raise SystemExit(exit_code)
