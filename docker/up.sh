#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

if [[ $# -ne 0 ]]; then
  echo "Usage: $0" >&2
  exit 1
fi


set -a
source ./.env.base
set +a

IMAGE_NAME="isaac-lab-base${DOCKER_NAME_SUFFIX:-}"

if ! sudo docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
  echo "Required fixed Isaac Lab image not found: $IMAGE_NAME" >&2
  echo "Build or load the Isaac Lab 2.3.0 image first, then rerun $0." >&2
  exit 1
fi

sudo env \
  docker compose --file docker-compose.yaml --profile base --env-file .env.base -p airplane up --detach --no-build --force-recreate --remove-orphans
