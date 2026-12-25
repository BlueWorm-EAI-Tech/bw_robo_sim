# 测试与验证

测试位于 `tests/`，在仓库根目录运行：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q
```

## 测试覆盖

- Gymnasium 接口、确定性 reset，以及动作和观测约定。
- 控制配置：任务分组、复核清单、延迟和力矩截断，以及控制器不直接改写仿真状态。
- 夹爪垫片几何、闭合限位和左右夹爪联动。
- 抓放布局、初始姿态、物体稳定，以及只通过接触完成的抓取。
- 相机渲染，包括 `overview`、`front`、`left_wrist`、`right_wrist` 和 `env_cam`。
- 腕部与头部环境相机的 RGB 采样、内外参配置和物理状态隔离。

## 演示

```bash
./scripts/demo.sh --output evidence/acceptance_realdata
./scripts/demo.sh --dynamics-profile baseline --output evidence/acceptance_baseline
```

演示执行接近、下降、抓取、抬起、搬运、放置、保持、松开、撤回和稳定。成功时退出码为 0，并在 `result.json` 中给出 `success`。

抓放成功要求方块到目标的平面距离小于 3.5 cm、高度误差小于 1.2 cm、方块线速度足够低、夹爪已打开，并且曾经抬升至 0.50 m 以上。

## 动力学配置

`realdata_v1` 是默认配置，`baseline` 是对照配置。`realdata_v1` 是位置指令到位置反馈的有效闭环响应。说明见 [标定说明](products/std_wholebody/mujoco/calibration/README.md)。

## 纯机器人回放与话题同步

用仓库内示例数据回放：

```bash
.venv/bin/python scripts/replay_robot_only.py \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001 \
  --output evidence/robot_only_replay
```

完整 episode 为 2276 帧。摘要应显示左右臂都有运动。

同一次回放默认写出 `evidence/robot_only_replay/replay.mp4` 和 `evidence/robot_only_replay/replay.gif`。视频应为 2276 帧、640×480、30 Hz，画面中能看到底座、立柱、头部和双臂，不能是空画面或静止画面。回放期间升降保持 `C_joint = -0.100` m。

话题同步在没有驱动话题发布者时，用本机发布验证，不启动机器人：

```bash
python3 scripts/sync_robot_only_topics.py --self-test \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001

python3 scripts/sync_robot_only_topics.py --self-test --source feedback \
  --episode examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001
```

自检在仅本机的 ROS 域上发布与驱动话题相同字段布局的消息。通过时报告中的 `passed` 为 true，收到的消息数与发布帧数一致，最后一帧目标与发布值一致。

