# Docker Usage

This directory lets `airplane` start its Isaac Lab container
with the fixed Isaac Lab 2.3.0 image.

## Requirements

The local Docker image must exist before startup:

```bash
isaac-lab-base2.3.0
```

Only GUI and image defaults remain in [`.env.base`](./.env.base).

## Commands

Check the fixed image and start:

```bash
cd /home/luhaotao/data/airplane/docker
./build.sh
```

Start without rebuilding:

```bash
cd /home/luhaotao/data/airplane/docker
./up.sh
```

Enter the container:

```bash
cd /home/luhaotao/data/airplane/docker
./enter.sh
```

Stop the container:

```bash
cd /home/luhaotao/data/airplane/docker
./down.sh
```

## Notes

- This repository is mounted inside the container at `/workspace/airplane`.
- Isaac Lab stays inside the fixed local image `isaac-lab-base${DOCKER_NAME_SUFFIX}` at `/workspace/isaaclab`.
- No host `/data` directory is mounted by this compose setup.
- After changing SSH/container settings, recreate the container and reconnect VSCode Remote-SSH so the new session environment takes effect.
- VSCode integrated terminals get their Isaac Sim GUI variables from `ssh-shell-env.sh` through the container startup wrapper.
- If Isaac Sim still cannot open a GUI window, run `xhost +SI:localuser:root` on the host once.
