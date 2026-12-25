# 命令手册

在仓库根目录执行。

## 安装

```bash
./scripts/setup.sh          # 仿真与测试
./scripts/setup.sh --sysid  # 同时安装辨识和报告依赖
```

使用项目 `.venv` 及冻结的 `uv.lock`。脚本要求 `uv` 和 Python 3.11。依赖版本为 MuJoCo 3.3.7、Gymnasium 1.2.2。无头渲染支持 NVIDIA EGL。视频复核图重建另外需要 `ffmpeg`。安装说明见 [README 运行环境](README.md#运行环境)。

## 演示

```bash
./scripts/demo.sh --output evidence/acceptance_realdata
./scripts/demo.sh --dynamics-profile baseline --output evidence/acceptance_baseline
./scripts/demo.sh --viewer
```

默认配置为 `realdata_v1`，默认 seed 为 0，也可用 `--seed 7`。演示不启用物体随机化。成功退出码为 0，失败非零。输出 `result.json`、`trace.json`、`final.png`、`demo.gif`，以及三路相机拼图 `cameras_home.png`、`cameras_final.png`；抬起阶段还会写 `cameras_lift.png`。各阶段总览图为 `phase_<阶段>.png`。

`--viewer` 需要可用图形桌面，或可访问的 `DISPLAY`。它会打开 MuJoCo 交互窗口，并打开三路相机窗口，排列为 `env_cam | left_wrist | right_wrist`。

默认无头模式设定 `MUJOCO_GL=egl`，可用环境变量指定支持的其它渲染后端。演示从 `task.json` 的抓放 `home` 开始。

## 测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q
```

覆盖 Gymnasium 接口、任务分组、复核清单、延迟、力矩截断、状态不被控制器直接改写、确定性 reset、相机渲染和物理抓放。场景相机包括 `overview`、`front`、`left_wrist`、`right_wrist` 和 `env_cam`。Gymnasium 关于未归一化动作和无限观测边界的提示来自当前 API 设计。

## 数据辨识

```bash
./scripts/setup.sh --sysid
./scripts/calibrate.sh all \
  --data <dataset-directory> \
  --review-manifest products/std_wholebody/mujoco/calibration/review_manifest.json \
  --output evidence/sysid_reproduced
```

辨识读取记录的关节数据，默认不覆盖运行配置。`--data` 必须指定数据目录。阶段还可选 `audit`、`fit`、`evaluate`；单独 `evaluate` 需要对应输出目录中已有 `candidate.json`。运行时传入复核清单 `review_manifest.json`。

只有显式加入 `--publish` 才会在门槛通过后更新运行配置，且必须提供复核清单。发布门槛是验证集逐关节改善，以及所选配置在测试集总体改善超过 5%。这个门槛不等于物理参数唯一可辨识或全任务泛化保证。

```bash
.venv/bin/python -m bw_robo_sim.review_wrist --data <dataset-directory> --accepted-only
.venv/bin/python -m bw_robo_sim.sysid_report --data <dataset-directory> --output evidence/sysid_strict
```

复核工具读取左右腕部视频。报告工具读取已有回放结果并生成图表、来源和摘要文件。方法与限制见 [标定说明](products/std_wholebody/mujoco/calibration/README.md)。

## 从 URDF 重建场景

```bash
.venv/bin/python scripts/build_assets.py --source <description-package>
```

`<description-package>` 是包含 `urdf/std_v1.urdf` 和 `meshes/` 的描述包根目录。日常运行不需要重建。工具更新本项目源资产、来源清单及场景。`task.json` 设置 reset 方块位置和抓放场景的初始关节姿态；桌面、目标区、相机和凸分解碰撞由构建脚本生成。

## 夹爪垫片

左右四个手指都使用贴合 CAD 的约 4 mm 垫片。见 [垫片构造与限制](products/std_wholebody/assets/robot/GRIPPER_PADDING.md)。

## 腕部与头部环境相机 RGB 导出

```bash
MUJOCO_GL=egl .venv/bin/python -m bw_robo_sim.capture_wrist \
  --steps 25 --output evidence/wrist_d405/capture

# 自定义相机内外参
MUJOCO_GL=egl .venv/bin/python -m bw_robo_sim.capture_wrist \
  --camera-config products/std_wholebody/assets/sensors/wrist_d405.json --output evidence/wrist_custom
```

默认相机配置在 `products/std_wholebody/assets/sensors/wrist_d405.json`，包含左右腕部 D405 和头部环境相机 `env_cam`。默认导出在 1 秒仿真内从 t=0 开始，共 31 组同步 RGB；每组包含左右腕部各一张 480×270 图像，以及一张 640×360 的 `env_cam` 图像，并写出时间戳、内外参与本次配置。若自定义配置只保留两路腕部相机，则每组只有这两张图。自动图像观测通过 `make(wrist_images=True)` 开启；`env.wrist_frames()` 获取最近一次控制步产生的全部 30 Hz 帧，须每步读取。单次当前时刻快照用 `env.capture_wrist_cameras()`。默认状态观测继续保留。传感器图像隐藏全部 site，因此不含绿色盘子标记。完整参数与内外参约定见 [相机文档](products/std_wholebody/assets/sensors/README.md)。

## 纯机器人场景回放与话题同步

数据集路径用 `--episode` 或 `--data` 指定。示例数据：

```bash
.venv/bin/python scripts/replay_robot_only.py \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001 \
  --output evidence/robot_only_replay

.venv/bin/python scripts/replay_robot_only.py \
  --data examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001 \
  --source state --mode kinematic
```

回放读取关节 parquet，需要 `./scripts/setup.sh --sysid` 安装的 pyarrow。`--source` 默认 `action`。`--mode` 默认 `dynamic`，由位置执行器跟踪每一帧；`kinematic` 直接写入关节位置。

默认用全身视角离屏渲染，底座、立柱、头部和双臂在整段回放中完整可见，并写出 `replay.mp4` 和 `replay.gif`，不需要图形桌面。`--no-video` 关闭画面输出。`--camera overview` 或 `--camera front` 可改用场景相机。`--viewer` 只用于图形桌面上的交互窗口。数据集不含升降指令，回放时升降固定在 `C_joint = -0.100` m。 输出目录默认 `evidence/robot_only_replay`。

驱动话题同步只订阅，不向机器人发布命令。先加载 ROS 2 环境，再用能同时导入 `rclpy` 和 `mujoco` 的 Python 运行：

```bash
python3 scripts/sync_robot_only_topics.py --source command
python3 scripts/sync_robot_only_topics.py --source feedback --namespace <robot-namespace>

python3 scripts/sync_robot_only_topics.py --self-test \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001
```

`command` 订阅 `Teleop/joint_angle_solution/smooth` 和 `Teleop/gripper_pos`。`feedback` 订阅 `joint_states_fdb_V3`。`--self-test` 在仅本机的 ROS 域上发布示例消息并检查同步。

关节坐标一致性检查：

```bash
.venv/bin/python scripts/compare_robot_only_replay.py --episode <episode-directory>
```

详见 [robot_only 说明](products/std_wholebody/mujoco/robot_only/README.md)。

## 原始 URDF 预览

在图形桌面终端、仓库根目录执行：

```bash
BW_STD_DESCRIPTION_ROOT=<description-package> ./scripts/preview_urdf.sh
```

打开 `std_v1` 原始 URDF、RViz 和关节滑块。预览使用独立 DDS 域，不接入真机。说明见 [URDF 预览说明](products/std_wholebody/assets/robot/URDF_SOURCE_REVIEW.md)。
