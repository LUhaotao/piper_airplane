# Piper Airplane Extraction

本项目是一个基于 Isaac Lab 的机械臂操作考核任务。学生需要基于Isaac Lab补全完整的项目工作流，实现核心功能代码，控制 Piper 机械臂，把柜子里的小飞机拖出来。

![Piper Airplane Extraction](pic/converted.gif)

## 项目运行环境
- Ubuntu 20.04/22.04
- Python 3.11
- Isaac Lab 2.3.0
- Isaac Sim 5.1.0
- NVIDIA RTX 3050 级别及以上显卡即可运行

## 任务目标

学生需根据项目当前实现的Isaac Lab工作流，补全下面这个文件中的函数， 完成机械臂操作任务：

```bash
~/airplane/piper_grasping/scripts/piper_airplane_solution.py
```

需要完成的函数是：

```python
def solve_piper_airplane(env: PiperAirplaneEnv) -> None:
    ...
```

目标是使用 `env` 提供的 API 或者 `Isaac Lab` 的API 控制 Piper 机械臂，将小飞机从柜子中拖出。提交时不要修改环境、评测脚本或资源文件。

## 项目结构

```text
~/airplane/piper_grasping
├── assets/                         # Piper、柜子、小飞机等 USD 资产
├── scripts/
│   ├── airplane_environment.py      # 任务环境 API 封装
│   ├── evaluate_piper_airplane.py   # 评测脚本
│   ├── piper_airplane_solution.py   # 学生需要补全的文件
│   └── demo/
│       ├── keyboard_teleoperation.py
│       └── zero_action.py
└── source/piper_grasping/           # Isaac Lab 任务扩展
```

## 安装方式一：Docker (Recommended)
克隆仓库：
```bash
git clone https://github.com/LUhaotao/piper_airplane.git
```

下载项目提供的 Docker 镜像 https://huggingface.co/datasets/luhaotaotao/isaaclab2.3.0：

```bash
hf download luhaotaotao/isaaclab2.3.0 --repo-type=dataset
```

导入容器镜像：

```bash
cd ~/isaaclab2.3.0
docker load -i isaac-lab-base2.3.0.tar
docker images #查看是否导入成功
```

启动容器:

```bash
cd ~/airplane/docker
./up.sh
```

进入容器:

```bash
cd ~/airplane/docker
./enter.sh  
#或者  
docker exec -it isaac-lab-airplane2.3.0 bash
```

安装本项目扩展:

```bash
cd /workspace/airplane/piper_grasping
python -m pip install -e source/piper_grasping
```


Docker 容器中的主要目录如下：

```text
/isaac-sim                    # Isaac Sim 5.1.0
/workspace/isaaclab           # Isaac Lab 2.3.0
/workspace/airplane           # 本项目 airplane，映射自宿主机 ~/airplane
```

进入容器后，建议在 `/workspace/airplane` 下运行本项目相关命令。

## 安装方式二：本地直接安装
克隆仓库：
```bash
git clone https://github.com/LUhaotao/piper_airplane.git
```

参考 Isaac Lab 官方流程，建议先安装 Isaac Sim 预编译二进制文件，再从源码安装 Isaac Lab。详细流程请参考官方文档：
https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/binaries_installation.html

1. 安装 Isaac Sim 5.1.0

从 Isaac Sim 官网下载 Linux 预编译包：
https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html

```bash
mkdir -p ${HOME}/isaacsim
unzip isaac-sim-standalone-5.1.0-linux-x86_64.zip -d ${HOME}/isaacsim
export ISAACSIM_PATH="${HOME}/isaacsim"
export ISAACSIM_PYTHON_EXE="${ISAACSIM_PATH}/python.sh"
```

验证 Isaac Sim：

```bash
${ISAACSIM_PATH}/isaac-sim.sh
${ISAACSIM_PYTHON_EXE} -c "print('Isaac Sim configuration is now complete.')"
```

2. 安装 Isaac Lab 2.3.0

```bash
git clone https://github.com/isaac-sim/IsaacLab.git  ~/isaaclab
cd ~/isaaclab
git checkout v2.3.0
ln -s ${ISAACSIM_PATH} _isaac_sim
./isaaclab.sh --conda env_isaaclab
conda activate env_isaaclab 
sudo apt install cmake build-essential
./isaaclab.sh --install
```

验证 Isaac Lab：

```bash
./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py
```

3. 安装本项目扩展

```bash
cd ~/airplane/piper_grasping
conda activate env_isaaclab 
python -m pip install -e source/piper_grasping
```

如果你的 Isaac Sim、Isaac Lab 或 airplane 项目不在上述路径，需要把命令中的路径替换成自己的实际路径。

## 可用示例

项目提供了两个主要示例，放在：

```bash
~/airplane/piper_grasping/scripts/demo
```
零动作示例用于检查环境能否正常启动：

```bash
cd ~/airplane/piper_grasping
python scripts/demo/zero_action.py --task Piper-Grasping-Direct-v0 --num_envs 1 
```

![zero_action](pic/zero_action.png)

键盘遥操作示例：

```bash
cd ~/airplane/piper_grasping
python scripts/demo/keyboard_teleoperation.py  --task Piper-Grasping-Direct-v0  --num_envs 1  --command_type pose  --gripper_speed 0.07
```

![keyboard teleop](pic/keyboard.png)

## 可用 API

在 `solve_piper_airplane(env)` 中，可以使用 `airplane_environment.py` 提供的接口完成任务。常用接口包括：

```python
self.step(action)
```

执行一帧环境仿真。`action` 是 8 维张量，格式为 `[joint1..joint6, gripper_joint7, gripper_joint8]`。

```python
self.move_ee_to(target_pos_w, target_quat_wxyz=None, seconds=100, gripper_open=None)
```

使用 IK 控制机械臂末端运动到目标世界坐标。`target_pos_w` 是 `[x, y, z]`机械臂末端位置，`target_quat_wxyz` 是 `[w, x, y, z]`四元数表示的机械臂末端旋转。`gripper_open=True` 表示移动过程中保持夹爪张开，`False` 表示保持闭合，`None` 表示保持当前夹爪状态。

```python
self.open_gripper(seconds=30)
self.close_gripper(seconds=30)
```

打开或闭合夹爪。这里的 `seconds` 表示持续发送夹爪命令的环境步数。

```python
airplane_pos = self.get_airplane_position()
ee_pos_w, ee_quat_w = self.get_ee_pose_w()
ee_pos_b, ee_quat_b = self.get_ee_pose_b()
```

分别获取小飞机世界坐标、机械臂末端世界位姿、机械臂末端在机械臂基座坐标系下的位姿。

## 运行评测

默认评测文件是：

```bash
~/airplane/piper_grasping/scripts/piper_airplane_solution.py
```

运行评测：

```bash
python scripts/evaluate_piper_airplane.py
```

无窗口运行：

```bash
python scripts/evaluate_piper_airplane.py --headless
```


当前评测逻辑会运行一次 `solve_piper_airplane(env)`，然后检查小飞机是否已经被拖出柜子。成功时会输出：

```text
The airplane has been taken out of the cabinet. Result: success!
```

失败时会输出：

```text
The airplane was not successfully pulled out of the cabinet. Result: fail!
```

## 注意事项

- 不要在解法中直接修改小飞机位置，也不要修改评测脚本或环境内部状态。
- 推荐通过 `env`中的API 控制机器人。
- 如果 IK 运动没有明显效果，优先检查目标位姿是否在机械臂可达范围内或者机械臂已经在当前位置了。
- 如果 Isaac Sim 启动很慢，属于正常现象，首次启动通常需要等待一段时间。
