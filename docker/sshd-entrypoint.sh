#!/usr/bin/env bash
set -euo pipefail

ENV_SCRIPT="/etc/profile.d/airplane-shell-env.sh"
BASHRC="/root/.bashrc"
PROFILE="/root/.profile"
SOURCE_LINE="source ${ENV_SCRIPT}"

if [[ -f "${ENV_SCRIPT}" ]] && ! grep -qxF "${SOURCE_LINE}" "${BASHRC}"; then
  printf '\n%s\n' "${SOURCE_LINE}" >> "${BASHRC}"
fi

if [[ -f "${ENV_SCRIPT}" ]] && ! grep -qxF "${SOURCE_LINE}" "${PROFILE}" 2>/dev/null; then
  printf '\n%s\n' "${SOURCE_LINE}" >> "${PROFILE}"
fi

shopt -s nullglob
host_keys=(/etc/ssh/ssh_host_*_key)
host_pub_keys=(/etc/ssh/ssh_host_*_key.pub)

if ((${#host_keys[@]} == 0)); then
  ssh-keygen -A
  host_keys=(/etc/ssh/ssh_host_*_key)
  host_pub_keys=(/etc/ssh/ssh_host_*_key.pub)
fi

if ((${#host_keys[@]} > 0)); then
  chmod 600 "${host_keys[@]}"
fi

if ((${#host_pub_keys[@]} > 0)); then
  chmod 644 "${host_pub_keys[@]}"
fi

exec /usr/sbin/sshd \
  -D \
  -p "${SSH_PORT}" \
  -o "SetEnv=OMNI_KIT_ALLOW_ROOT=1" \
  -o "SetEnv=DISPLAY=${DISPLAY_VALUE:-:1}" \
  -o "SetEnv=XAUTHORITY=/root/.Xauthority" \
  -o "SetEnv=QT_X11_NO_MITSHM=1" \
  -o "SetEnv=ISAACSIM_PATH=${DOCKER_ISAACSIM_ROOT_PATH}" \
  -o "SetEnv=BASH_ENV=${ENV_SCRIPT}"
