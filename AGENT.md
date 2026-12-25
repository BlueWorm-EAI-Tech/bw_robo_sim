# bw_robo_sim Agent 说明

本文件帮助 Agent 快速掌握仓库的整体信息。开始改动前先读本文件，再按需要阅读 [README.md](README.md)、[COMMAND.md](COMMAND.md) 和 [VALIDATION.md](VALIDATION.md)。命令、参数和目录以仓库内实际文件为准。

## 仓库是什么

`bw_robo_sim` 是 BlueWorm 的仿真环境与资产库。当前产品是 `std_wholebody`，引擎是 MuJoCo，模型是仓库内的 `std_v1` 全身模型。

抓放仿真在仓库内的 Python 环境中运行。纯机器人场景可以用记录的数据集回放，也可以订阅驱动话题，把动作同步到仿真。话题同步只订阅，不向机器人发布命令。

仓库里有两个 MuJoCo 场景：

- `products/std_wholebody/mujoco/pick_and_place/`：桌面抓放环境。`bw_robo_sim.make()` 当前注册的任务是 `pick_and_place`。
- `products/std_wholebody/mujoco/robot_only/`：只有机器人和地面的场景，与抓放场景分开。它不是 `make()` 的任务入口。数据集回放使用 `scripts/replay_robot_only.py`，驱动话题同步使用 `scripts/sync_robot_only_topics.py`。关节一致性检查使用 `scripts/compare_robot_only_replay.py`。

## 目录职责

```text
bw_robo_sim/
├── products/std_wholebody/
│   ├── assets/robot/                 # std_v1 URDF、网格、凸分解、夹爪垫片
│   ├── assets/sensors/               # 腕部相机与头部环境相机配置
│   └── mujoco/
│       ├── pick_and_place/           # 抓放 scene.xml、task.json
│       ├── robot_only/               # 纯机器人 scene.xml、task.json
│       └── calibration/              # 动力学配置与辨识结果
├── src/bw_robo_sim/                  # 环境、控制、相机、演示和辨识
├── scripts/                          # 安装、演示、资产重建、预览、回放、话题同步和一致性检查
├── examples/robot_only/              # 纯机器人回放的示例 episode
├── tests/                            # API、控制、渲染和抓放测试
├── evidence/                         # 运行输出
├── README.md
├── COMMAND.md
├── VALIDATION.md
├── pyproject.toml
└── uv.lock
```

产品资产放在 `products/<产品>/`。共享实现放在 `src/bw_robo_sim/`。新增引擎或任务时，沿用 `products/<产品>/<引擎>/<任务>`，不要另建平行目录。

## 运行

在仓库根目录执行。安装使用 `./scripts/setup.sh`，辨识依赖使用 `./scripts/setup.sh --sysid`。项目环境是仓库内的 `.venv`。

```bash
./scripts/setup.sh
./scripts/demo.sh --output evidence/acceptance_realdata
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q
```

无头渲染使用 NVIDIA EGL。`./scripts/demo.sh --viewer` 需要可用的图形桌面。完整命令见 [COMMAND.md](COMMAND.md)。

纯机器人场景的一致性检查需要显式传入回放数据目录：

```bash
.venv/bin/python scripts/compare_robot_only_replay.py --episode <episode-directory>
```

## 抓放环境

```python
import bw_robo_sim

env = bw_robo_sim.make(
    product="std_wholebody",
    backend="mujoco",
    task="pick_and_place",
)
```

- 动作是 19 个位置执行器的绝对位置目标：升降 1、左右臂各 7、左右夹爪各 1 个主动指、头部 2。另一侧手指由等式约束跟随主动指。
- 抓放初始状态来自 `products/std_wholebody/mujoco/pick_and_place/task.json` 的 `home`。这是抓放场景的初始姿态，不是纯机器人场景的初始姿态。
- 默认动力学配置是 `realdata_v1`，`baseline` 是对照。`realdata_v1` 描述位置指令到位置反馈的有效闭环响应。
- 抓放依靠夹爪垫片的接触和摩擦，不使用吸附或物体瞬移。

## 纯机器人环境

`products/std_wholebody/mujoco/robot_only/scene.xml` 只有地面和 v1 机器人，没有桌子和操作物体。

`task.json` 的 `home` 是该场景的默认关节目标。升降 `C_joint` 为 `-0.100` m，头部目标为 0。

`scripts/replay_robot_only.py` 用记录的数据集驱动该场景。`--episode` 和 `--data` 指定数据集路径，`--source action|state` 选择数据列。

默认用全身视角离屏渲染，底座、立柱、头部和双臂在整段回放中完整可见，并写出 `replay.mp4` 和 `replay.gif`，不需要图形桌面。`--no-video` 关闭画面输出。`--camera overview` 或 `--camera front` 可改用场景相机。`--viewer` 只用于图形桌面上的交互窗口。数据集不含升降指令，回放时升降固定在 `C_joint = -0.100` m。

`scripts/sync_robot_only_topics.py` 订阅驱动话题并把动作同步到该场景。`--source command` 订阅 `Teleop/joint_angle_solution/smooth` 和 `Teleop/gripper_pos`，`--source feedback` 订阅 `joint_states_fdb_V3`。脚本只订阅，不向机器人发布命令。运行前加载 ROS 2 环境，并使用能同时导入 `rclpy` 和 `mujoco` 的 Python。`--self-test` 用示例数据在仅本机的 ROS 域上发布相同字段布局的消息，用于验证同步。

示例数据是 `examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001`，双臂都有动作，只包含关节 parquet 和 meta。

`scripts/compare_robot_only_replay.py` 用回放数据检查关节坐标约定，包括正方向、零点和连续轨迹。动力学跟踪误差单独报告，不作为坐标约定是否一致的判据。输出写到 `evidence/robot_only_compare/`。

```bash
.venv/bin/python scripts/replay_robot_only.py \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001

python3 scripts/sync_robot_only_topics.py --source command

python3 scripts/sync_robot_only_topics.py --self-test \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001
```

## 模型与相机

- 模型副本是 `products/std_wholebody/assets/robot/standard.urdf`。
- MuJoCo 场景从 `products/std_wholebody/assets/robot/meshes` 加载网格。
- 连杆碰撞使用凸分解。自碰撞保持启用，直接相连的父子连杆除外。
- 相机包括 `overview`、`front`、`left_wrist`、`right_wrist` 和头部环境相机 `env_cam`。腕部为 480×270，`env_cam` 为 640×360。

## 文档

- [README.md](README.md)：功能、目录、接口、初始状态、模型和相机。
- [COMMAND.md](COMMAND.md)：安装、演示、测试和相关命令。
- [VALIDATION.md](VALIDATION.md)：测试覆盖和成功条件。
- 产品文档在 `products/std_wholebody/` 下，分别说明抓放、纯机器人场景、相机、标定、夹爪垫片和 URDF 预览。

文档只介绍仓库本身的功能。路径使用仓库内相对路径，不写仓库外的目录。