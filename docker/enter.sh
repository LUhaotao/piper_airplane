#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

set -a
source ./.env.base
set +a

DISPLAY_TO_USE="${DISPLAY:-${DISPLAY_VALUE:-:1}}"
CONTAINER_NAME="isaac-lab-${USER_NAME}${DOCKER_NAME_SUFFIX:-}"

sudo docker exec --interactive --tty -e "DISPLAY=${DISPLAY_TO_USE}" "${CONTAINER_NAME}" bash
