#!/usr/bin/env bash

export OMNI_KIT_ALLOW_ROOT="${OMNI_KIT_ALLOW_ROOT:-1}"
export DISPLAY="${DISPLAY:-:1}"
export XAUTHORITY="${XAUTHORITY:-/root/.Xauthority}"
export QT_X11_NO_MITSHM="${QT_X11_NO_MITSHM:-1}"
export ISAACSIM_PATH="${ISAACSIM_PATH:-/isaac-sim}"

append_env_path() {
  local var_name="$1"
  local path_value="$2"
  local current_value

  if [[ -z "${path_value}" || ! -e "${path_value}" ]]; then
    return
  fi

  current_value="${!var_name:-}"
  case ":${current_value}:" in
    *":${path_value}:"*) return ;;
  esac

  if [[ -n "${current_value}" ]]; then
    export "${var_name}=${path_value}:${current_value}"
  else
    export "${var_name}=${path_value}"
  fi
}

if [[ -d "${ISAACSIM_PATH}/extscache" ]]; then
  while IFS= read -r pxr_root; do
    append_env_path PYTHONPATH "${pxr_root}"
    append_env_path LD_LIBRARY_PATH "${pxr_root}"
    append_env_path LD_LIBRARY_PATH "${pxr_root}/lib"
    append_env_path LD_LIBRARY_PATH "${pxr_root}/bin"
  done < <(find "${ISAACSIM_PATH}/extscache" -mindepth 2 -maxdepth 2 -type d -name pxr -printf '%h\n' 2>/dev/null | sort -u)
fi
