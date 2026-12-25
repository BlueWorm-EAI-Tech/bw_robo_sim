# bw_robo_sim

BlueWorm 仿真环境与资产库。提供 `std_wholebody / mujoco / pick_and_place`：基于 `std_v1` 全身模型的 MuJoCo 桌面抓放环境与 `std_wholebody / mujoco / robot_only` ：真机对齐标定后的仿真文件。

默认动力学配置为 `realdata_v1`，另保留 `baseline` 对照。`realdata_v1` 描述位置指令到位置反馈的有效闭环响应。

## 运行环境

运行时依赖由 [pyproject.toml](pyproject.toml) 声明，[uv.lock](uv.lock) 固定版本。安装脚本使用 Python 3.11。项目安装到仓库内的 `.venv`。无头渲染使用 NVIDIA EGL。

先安装 `uv`，并保证可取得 Python 3.11，然后在仓库根目录执行：

```bash
uv --version
./scripts/setup.sh --sysid
./scripts/demo.sh --output evidence/acceptance_realdata
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q
```

`setup.sh` 使用 `uv sync --frozen --python 3.11`；`--sysid` 还安装数据辨识及报告依赖。仅运行仿真和测试可用 `./scripts/setup.sh`。演示脚本在非 `--viewer` 模式下默认设置 `MUJOCO_GL=egl`。输出保存在 `evidence/`。若环境中的 pytest 会自动加载不兼容插件，测试命令使用 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`。

`./scripts/demo.sh --viewer` 需要可用的 `DISPLAY`。它会打开 MuJoCo 交互窗口，并另外打开三路相机窗口，排列为 `env_cam | left_wrist | right_wrist`。重建视频复核图需要系统提供 `ffmpeg`；运行仿真和测试不依赖它。更多命令见 [COMMAND.md](COMMAND.md)，测试范围见 [VALIDATION.md](VALIDATION.md)。

### 资源配置建议

以下配置针对单实例运行抓放演示或完整测试、默认图像分辨率和 NVIDIA EGL 无头渲染。

| 资源 | 最低配置 | 推荐配置 |
| --- | --- | --- |
| 系统 | x86_64 Ubuntu 22.04，Python 3.11、`uv` | 同左；SSD 存储 |
| CPU | 2 个现代逻辑核心 | 4 个或更多逻辑核心 |
| 内存 | 12 GiB | 16 GiB 或更多 |
| 显卡 | 支持 NVIDIA EGL 的 GPU，4 GiB 显存 | 支持 NVIDIA EGL 的 GPU，8 GiB 或更多显存 |
| 可用磁盘空间 | 3 GiB | 10 GiB 或更多 |

更高分辨率、并行仿真、桌面查看器或其他 GPU 任务可能需要更多资源。

## 快速开始

在仓库根目录执行：

```bash
./scripts/demo.sh --output evidence/acceptance_realdata

# 初版控制对照
./scripts/demo.sh --dynamics-profile baseline

# 在图形桌面打开交互窗口和三路相机窗口
./scripts/demo.sh --viewer
```

默认无头运行采用 EGL。交互窗口可调整视角，演示结束自动关闭。抓放依靠夹爪垫片接触力和摩擦，没有 weld、吸附或物体瞬移。`reset()` 会把 `products/std_wholebody/mujoco/pick_and_place/task.json` 的 `home` 写入关节位置和位置目标，并初始化方块位置。

演示输出包括 `result.json`、`trace.json`、`final.png`、`demo.gif`，以及三路相机拼图 `cameras_home.png`、`cameras_final.png`；抬起阶段还会写出 `cameras_lift.png`。各阶段总览图保存为 `phase_<阶段>.png`。

## 目录职责

```text
bw_robo_sim/
├── products/std_wholebody/
│   ├── assets/robot/                 # std_v1 URDF/STL、OBJ、凸分解网格、夹爪垫片、来源校验值
│   ├── assets/sensors/               # 腕部 D405 与头部环境相机 D435i 的配置
│   └── mujoco/
│       ├── pick_and_place/          # scene.xml、task.json
│       ├── robot_only/              # 纯机器人 scene.xml、task.json
│       └── calibration/             # 运行配置、复核清单、辨识报告与图表
├── src/bw_robo_sim/
│   ├── __init__.py                   # 产品/引擎/任务选择及 Gymnasium 注册
│   ├── backends/mujoco_env.py        # 状态、步进、渲染和 IK
│   ├── control.py                   # 有效闭环响应控制
│   ├── sysid.py                     # 数据审计、拟合和回放
│   ├── sysid_report.py               # 图表及来源报告
│   ├── review_wrist.py              # 双腕视频复核图生成
│   ├── wrist_cameras.py             # 腕部与头部环境相机的 RGB 采样
│   ├── camera_panel.py              # 演示用三路相机窗口
│   └── demo.py                      # 物理抓放演示
├── scripts/                         # 安装、资产重建、辨识、纯机器人回放和话题同步入口
├── examples/robot_only/             # 纯机器人回放的示例 episode
├── tests/                           # API、控制、渲染和抓放测试
├── evidence/                        # 运行输出
├── pyproject.toml
└── uv.lock
```

资产与引擎实现分开管理。后续引擎增加到 `products/<产品>/<引擎>/<任务>`，共享机器人源资产，在 `backends` 增加适配并在 `make()` 注册。

## Python / Gymnasium 接口

```python
import bw_robo_sim

env = bw_robo_sim.make(
    product="std_wholebody", backend="mujoco", task="pick_and_place",
    dynamics_profile="realdata_v1", render_mode="rgb_array",
)
try:
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(env.home.copy())
    rgb = env.render()
finally:
    env.close()
```

`import bw_robo_sim` 后，也可用 `gymnasium.make("BW-StdWholebody-PickAndPlace-v0")`。

- 动作为 19 个位置执行器的绝对位置目标：升降 1、左右臂各 7、左右夹爪各 1 个主动指关节、头部 2。左右夹爪的另一指由关节等式约束跟随主动指，不单独作为动作。顺序通过 `env.model.actuator(i).name` 查询；旋转单位 rad，滑动单位 m，越界或非有限输入报错。
- 观测包含 `observation`（48 维：19 个位置、19 个速度、方块 xyz 与 wxyz 四元数、左 TCP xyz）、`achieved_goal`（方块中心）、`desired_goal`（目标中心）。
- 物理步长 0.002 秒，每动作执行 20 步，控制频率 25 Hz；默认回合上限 750 步。
- 稀疏奖励：成功为 1，否则为 0。成功要求平面距离 < 3.5 cm、高度误差 < 1.2 cm、方块线速度 < 0.05 m/s，且夹爪已打开；演示还要求曾抬升至 0.50 m 以上。
- `reset(seed=42, options={"randomize": True})` 对方块 xy 做 ±1.5 cm 随机化。
- 相机：`overview`、`front`、`left_wrist`、`right_wrist`、`env_cam`。通过 `env.render(camera="left_wrist")` 选择。腕部相机为 480×270，环境相机 `env_cam` 为头部 D435i，640×360。安装位姿按支架网格估计。

## 初始状态

抓放环境的初始状态由 `products/std_wholebody/mujoco/pick_and_place/task.json` 的 `home` 定义，是该抓放场景使用的初始姿态。`reset()` 把 `home` 写入 `qpos` 和 `ctrl`。`home` 未列出的执行器关节为 0，包括左右夹爪主动指和 `H_Degree1_joint`。

`home` 包括：

- `C_joint` = -0.42
- 左臂准备姿势
- 右臂为左臂的左右镜像，位于桌面上方
- `H_Degree3_joint` = +40°（0.6981317007977318）
- 方块 `cube_position` = [0.52, 0.18, 0.451]

## 模型

仓库内的模型副本是 `products/std_wholebody/assets/robot/standard.urdf`，对应 `std_v1` 全身模型。日常运行使用仓库内资产。`provenance.json` 记录来源和校验值。超过 MuJoCo STL 面数限制的文件转换为 OBJ。

底座和轮关节固定；保留升降、双臂夹爪及头部的坐标、限位和惯量。连杆碰撞使用凸分解，场景引用 `products/std_wholebody/assets/robot/meshes/convex/` 下的 6486 个凸块。

自碰撞保持启用。场景用 `<contact><exclude>` 排除 25 对直接相连的父子连杆；其余非相邻连杆之间的碰撞仍然启用。

左右夹爪的四个手指都有贴合 CAD 的约 4 mm 垫片。左夹爪等式约束为 `A_left_Degree9_joint = +A_left_Degree8_joint`，右夹爪为 `A_right_Degree9_joint = -A_right_Degree8_joint`。见 [夹爪垫片说明](products/std_wholebody/assets/robot/GRIPPER_PADDING.md)。

场景中的位置驱动为：`C_joint` 的 kp 4000、kv 40；夹爪主动指 `Degree8` 的 kp 800、kv 80；其余手臂和头部关节的 kp 350、kv 40。

`realdata_v1` 对选中的关节用有效闭环响应替换位置伺服；未选中的关节继续使用上述位置驱动。11 个关节采用拟合响应，3 个手臂关节以及升降和头部保留位置驱动。

## 相机

场景中有 `overview`、`front`、`left_wrist`、`right_wrist` 和 `env_cam`。

- 腕部相机为 480×270、30 Hz RGB，挂在各自的 `A_*_Degree7_link` 上，使用当前安装朝向。
- 环境相机 `env_cam` 是头部 D435i，挂在 `H_Degree3_link` 上，随头部俯仰运动，分辨率 640×360。
- 安装位姿按支架网格估计。

使用 `make(wrist_images=True)` 启用图像观测。默认配置同时给出左右腕部和 `env_cam` 的 RGB。相机的 K、分辨率、安装位置和姿态可配置，也可用 `camera_config` 传入 JSON 或 dict。

`--viewer` 的三路相机面板显示绿色盘子标记 `target`（site group 1），并隐藏 group 0 的左右 TCP 标记。传感器采集隐藏全部 site，因此传感器图像不含盘子标记。

配置、坐标约定、时序与导出命令见 [相机文档](products/std_wholebody/assets/sensors/README.md)。

## 纯机器人环境回放与话题同步

`products/std_wholebody/mujoco/robot_only/` 只有地面和 v1 机器人。数据集路径用 `--episode` 或 `--data` 指定，可以是 episode 目录、只含一条 episode 的数据集目录，或 parquet 文件。

示例数据：`examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001`，包含双臂动作的关节 parquet 和 meta，不含视频。回放读取关节数据，需要 `./scripts/setup.sh --sysid` 安装的 pyarrow。

```bash
# 用记录的数据集驱动 robot_only 场景
.venv/bin/python scripts/replay_robot_only.py \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001 \
  --output evidence/robot_only_replay

# 回放 observation.state
.venv/bin/python scripts/replay_robot_only.py \
  --data examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001 \
  --source state
```

`--source` 可选 `action`（默认）或 `state`。`--mode kinematic` 直接写入关节位置；默认 `dynamic` 由位置执行器跟踪每一帧。`--viewer` 打开查看窗口，`--realtime` 按 30 Hz 播放。输出写到 `evidence/robot_only_replay/`。

默认用全身视角离屏渲染，底座、立柱、头部和双臂在整段回放中完整可见，并写出 `replay.mp4` 和 `replay.gif`，不需要图形桌面。`--no-video` 关闭画面输出。`--camera overview` 或 `--camera front` 可改用场景相机。`--viewer` 只用于图形桌面上的交互窗口。数据集不含升降指令，回放时升降固定在 `C_joint = -0.100` m。 示例回放会生成 `evidence/robot_only_replay/replay.mp4` 和 `evidence/robot_only_replay/replay.gif`。

读取驱动话题并同步到 robot_only 场景：

```bash
# 先加载 ROS 2 环境，再用能同时导入 rclpy 和 mujoco 的 Python 运行
python3 scripts/sync_robot_only_topics.py --source command

# 同步驱动反馈
python3 scripts/sync_robot_only_topics.py --source feedback --namespace <robot-namespace>

# 没有驱动话题发布者时，用示例数据在本机发布相同字段布局的消息做验证
python3 scripts/sync_robot_only_topics.py --self-test \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001
```

`command` 订阅 `Teleop/joint_angle_solution/smooth` 和 `Teleop/gripper_pos`。`feedback` 订阅 `joint_states_fdb_V3`。脚本只订阅，不向机器人发布命令。`--namespace` 为话题加上命名空间前缀。`--duration` 限制运行秒数，默认直到中断。`--self-test` 在仅本机的 ROS 域上发布示例消息并检查同步结果。

关节一致性检查仍使用：

```bash
.venv/bin/python scripts/compare_robot_only_replay.py --episode <episode-directory>
```

说明见 [robot_only](products/std_wholebody/mujoco/robot_only/README.md)。

## 原始 URDF 预览

在图形桌面终端、仓库根目录执行：

```bash
BW_STD_DESCRIPTION_ROOT=<description-package> ./scripts/preview_urdf.sh
```

打开 `std_v1` 原始 URDF 的 RViz 和关节滑块。预览的是描述包中的原始 URDF，不是带垫片、相机和控制设置的 MuJoCo 场景。预览使用独立 DDS 域，不接入真机。用法见 [URDF 预览说明](products/std_wholebody/assets/robot/URDF_SOURCE_REVIEW.md)。
