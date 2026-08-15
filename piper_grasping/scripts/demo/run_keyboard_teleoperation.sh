#!/usr/bin/env bash
set -euo pipefail

ISAACLAB_ROOT="${ISAACLAB_ROOT:-/workspace/isaaclab}"
SCRIPT_PATH="${SCRIPT_PATH:-/workspace/airplane/piper_grasping/scripts/demo/keyboard_teleoperation.py}"
TASK="${TASK:-Piper-Grasping-Direct-v0}"
NUM_ENVS="${NUM_ENVS:-1}"
COMMAND_TYPE="${COMMAND_TYPE:-pose}"
GRIPPER_SPEED="${GRIPPER_SPEED:-0.07}"
export PYTHONPATH="/workspace/airplane:/workspace/airplane/piper_grasping/source/piper_grasping:${PYTHONPATH:-}"

exec "${ISAACLAB_ROOT}/isaaclab.sh" -p "${SCRIPT_PATH}" \
  --task "${TASK}" \
  --num_envs "${NUM_ENVS}" \
  --command_type "${COMMAND_TYPE}" \
  --gripper_speed "${GRIPPER_SPEED}" \
  "$@"
