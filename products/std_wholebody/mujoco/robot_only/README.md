# robot_only

`std_wholebody / mujoco / robot_only` 是只有机器人和地面的 MuJoCo 场景，与 `pick_and_place` 分开。它不是 `make()` 的任务入口。

## 内容

- `scene.xml`：地面和 v1 机器人，没有桌子和操作物体
- `task.json`：场景 reset 时使用的默认关节目标

## 模型与执行器

网格使用 `products/std_wholebody/assets/robot/meshes`。
执行器关节为升降 `C_joint`、左右臂 Degree1–8，以及头部 Degree1/Degree3。
夹爪从动指 Degree9 通过场景等式约束跟随主动指 Degree8。

## 默认姿态

`task.json` 的 `home` 是双臂中立姿态，升降 `C_joint` 为 `-0.100` m，头部目标为 0。该姿态与抓放任务的 `home` 相互独立。

## 数据集 replay

`scripts/replay_robot_only.py` 读取记录 episode 的 16 维 `action` 或 `observation.state`，按 30 Hz 驱动 robot_only 的位置执行器。

数据集路径用 `--episode` 或 `--data` 指定，可以是：

- episode 目录，内含 `data/chunk-000/file-000.parquet`
- 只含一条 episode 的数据集目录
- parquet 文件

示例数据在 `examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001`。这条数据双臂都有动作，包含关节 parquet 和 meta，不含视频。读取 parquet 需要 `./scripts/setup.sh --sysid` 安装的 pyarrow。

在仓库根目录执行：

```bash
.venv/bin/python scripts/replay_robot_only.py \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001 \
  --output evidence/robot_only_replay
```

常用参数：

- `--source action|state`：回放 `action`（默认）或 `observation.state`
- `--mode dynamic|kinematic`：`dynamic`（默认）由位置执行器跟踪每一帧；`kinematic` 直接写入关节位置
- `--start-frame`、`--stop-frame`：帧范围，`--stop-frame` 包含端点
- `--realtime`：按 30 Hz 播放
- `--viewer`：打开 MuJoCo 查看窗口
- `--output`：输出目录，默认 `evidence/robot_only_replay`

输出 `replay_summary.json` 和 `replay_trace.json`。摘要记录回放帧数、跟踪误差，以及左右臂是否运动。

## 可视化

默认用全身视角离屏渲染，底座、立柱、头部和双臂在整段回放中完整可见，并写出 `replay.mp4` 和 `replay.gif`，不需要图形桌面。`--no-video` 关闭画面输出。`--camera overview` 或 `--camera front` 可改用场景相机。`--viewer` 只用于图形桌面上的交互窗口。数据集不含升降指令，回放时升降固定在 `C_joint = -0.100` m。

`replay.mp4` 为 30 Hz、640×480。`replay.gif` 默认 10 Hz。`--video-stride` 每隔若干帧渲染一次，`--gif-fps` 设置 GIF 帧率，`--width` 和 `--height` 设置画面尺寸。摘要里的 `video` 记录帧数和相对首帧的画面变化。

示例：

```bash
.venv/bin/python scripts/replay_robot_only.py \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001 \
  --output evidence/robot_only_replay
```

生成 `evidence/robot_only_replay/replay.mp4` 和 `evidence/robot_only_replay/replay.gif`。

16 维数据的肩部顺序是 pitch/roll/yaw，映射到 Degree1=pitch、Degree2=yaw、Degree3=roll。手臂数值按 A_* 坐标使用。夹爪数值在 [0, 1]，乘以 0.046 m 得到 Degree8 目标。示例数据不含升降指令，回放时升降固定在 `C_joint = -0.100` m，头部保持 `home`。话题同步的 `command` 模式同样固定升降；`feedback` 模式在反馈包含升降时跟随反馈，不把升降锁死。

## 驱动话题同步

`scripts/sync_robot_only_topics.py` 订阅驱动话题，把动作同步到 robot_only 场景。脚本只订阅，不向机器人发布命令，也不启动机器人。

运行前加载 ROS 2 环境，并使用能同时导入 `rclpy` 和 `mujoco` 的 Python。

```bash
# 同步驱动收到的手臂和夹爪目标
python3 scripts/sync_robot_only_topics.py --source command

# 同步驱动反馈
python3 scripts/sync_robot_only_topics.py --source feedback

# 话题带命名空间时
python3 scripts/sync_robot_only_topics.py --source command --namespace <robot-namespace>

# 运行 30 秒后退出并写出报告
python3 scripts/sync_robot_only_topics.py --source command --duration 30
```

- `--source command`（默认）订阅 `Teleop/joint_angle_solution/smooth` 和 `Teleop/gripper_pos`
- `--source feedback` 订阅 `joint_states_fdb_V3`
- `--arm-topic`、`--gripper-topic`、`--feedback-topic` 可改话题名
- `--namespace` 添加命名空间前缀
- `--viewer` 打开查看窗口
- `--output` 默认 `evidence/robot_only_topic_sync`

手臂消息按关节名映射。支持 A_* 名称、snake_case 名称和 L_*/R_* 名称。消息没有名称时，按左臂 Degree1–7、右臂 Degree1–7 的顺序读取。夹爪 `position[0]` 为左、`position[1]` 为右，数值在 [0, 1]。反馈中的 `pelvis_joint` 按毫米换算为 `C_joint` 的米。

没有驱动话题发布者时，用示例数据做本机验证：

```bash
python3 scripts/sync_robot_only_topics.py --self-test \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001

python3 scripts/sync_robot_only_topics.py --self-test --source feedback \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001
```

`--video` 离屏渲染并写出 `sync.mp4` 和 `sync.gif`。`--self-test` 在仅本机的 ROS 域上，按驱动话题的字段布局发布示例 episode 的关节消息，再由同步脚本订阅并驱动场景。它不连接机器人。`--self-test-frames` 设置发布帧数，默认 600。报告写到输出目录的 `self_test_report.json`。

## 关节一致性检查

`scripts/compare_robot_only_replay.py` 用回放数据检查关节坐标约定。它不是动作回放脚本。

```bash
.venv/bin/python scripts/compare_robot_only_replay.py --episode <episode-directory>
```

输出写到 `evidence/robot_only_compare/`。
