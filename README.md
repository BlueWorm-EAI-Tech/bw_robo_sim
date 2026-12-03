# bw_robo_sim

BlueWorm 仿真环境与资产库。当前提供 `std_wholebody / mujoco / pick_and_place`，使用独立 Python 环境，不连接 ROS、真机或真实相机。

默认采用真机数据约束的 `realdata_v1` 有效运动响应配置；保留初版 `baseline` 对照。默认切换已通过物理抓放验证。辨识方法、实际结果及适用边界见 [标定报告](products/std_wholebody/mujoco/calibration/README.md)。

## 运行环境配置（已在本机验证）

验证主机为 Ubuntu 22.04.5 LTS，NVIDIA GeForce RTX 5080、驱动 595.99.02；使用 `uv 0.9.9`、Python 3.11.14、MuJoCo 3.3.7、Gymnasium 1.2.2。运行时依赖由 [pyproject.toml](pyproject.toml) 声明，[uv.lock](uv.lock) 固定版本。项目安装到仓库内的 `.venv`，不需要 ROS、机器人或相机；无头渲染在此主机使用 NVIDIA EGL。其他操作系统、GPU 和驱动组合尚未验证。

先安装 `uv`，并保证可取得 Python 3.11，然后在仓库根目录执行以下已验证命令：

```bash
cd /home/szw-bot1/bw_robo_sim
uv --version
./scripts/setup.sh --sysid
./scripts/demo.sh --output evidence/acceptance_realdata
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q
```

`setup.sh` 使用 `uv sync --frozen --python 3.11`；`--sysid` 还安装数据辨识及报告依赖。仅运行仿真和测试可用 `./scripts/setup.sh`。演示脚本默认设置 `MUJOCO_GL=egl`，输出保存在被 Git 忽略的 `evidence/`。本机带 ROS 环境变量，pytest 自动加载的 ROS 插件会使测试启动失败，因此测试命令显式设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`。2026-12-03 在本机复测：两种安装模式均成功；无头物理抓放演示退出码为 0、`result.json` 的 `success` 为 `true`；上述测试为 17 passed、6 条 Gymnasium API 提示。

`./scripts/demo.sh --viewer` 需在有可用 `DISPLAY` 的图形桌面运行。重建视频复核图还需系统提供 `ffmpeg`；运行仿真和上述测试不依赖它。更多命令见 [COMMAND.md](COMMAND.md)，验证范围见 [VALIDATION.md](VALIDATION.md)。

### 资源配置建议

以下配置针对单实例运行当前抓放演示或完整测试、默认图像分辨率和 NVIDIA EGL 无头渲染。两档均根据本机峰值及余量估算；只有上文所列 RTX 5080 主机经过实测。推荐配置为桌面、依赖安装和其他常规进程留出更多余量。

| 资源 | 最低配置（估算） | 推荐配置 |
| --- | --- | --- |
| 系统 | x86_64 Ubuntu 22.04，Python 3.11、`uv` | 同左；SSD 存储 |
| CPU | 2 个现代逻辑核心 | 4 个或更多逻辑核心 |
| 内存 | 12 GiB | 16 GiB 或更多 |
| 显卡 | 支持 NVIDIA EGL 的 GPU，4 GiB 显存 | 支持 NVIDIA EGL 的 GPU，8 GiB 或更多显存 |
| 可用磁盘空间 | 3 GiB | 10 GiB 或更多 |

2026-12-03 在上述 RTX 5080 主机测量：演示约 14 秒，进程峰值 RSS 4.1 GiB；17 项测试约 49 秒，峰值 RSS 6.2 GiB。整卡显存相对运行前基线分别最多增加约 330 MiB、644 MiB；这是共享显卡的采样差值，不等于进程独占显存。当前 `.venv` 约 459 MiB，机器人资产约 258 MiB，Git 历史约 104 MiB；磁盘建议还预留依赖下载缓存和运行输出。更高分辨率、并行仿真、桌面查看器或其他 GPU 任务可能需要更多资源。CPU 软件渲染路径未在此环境验证。

## 快速开始

```bash
cd /home/szw-bot1/bw_robo_sim
./scripts/demo.sh --output evidence/acceptance_realdata

# 初版控制对照
./scripts/demo.sh --dynamics-profile baseline

# 在 208 图形桌面的终端打开交互窗口
./scripts/demo.sh --viewer
```

默认无头运行采用 EGL。交互窗口可调整视角，演示结束自动关闭；纯无头 SSH 会话请使用默认模式。抓放依靠夹爪垫片接触力和摩擦，没有 weld、吸附或物体瞬移。`reset()` 会初始化物体位置。

## 目录职责

```text
bw_robo_sim/
├── products/std_wholebody/
│   ├── assets/robot/                 # 原始 URDF/STL、必要的 OBJ、来源校验值
│   └── mujoco/
│       ├── pick_and_place/          # scene.xml、task.json
│       └── calibration/             # 运行配置、复核清单、辨识报告与图表
├── src/bw_robo_sim/
│   ├── __init__.py                   # 产品/引擎/任务选择及 Gymnasium 注册
│   ├── backends/mujoco_env.py        # 状态、步进、渲染和 IK
│   ├── control.py                   # 数据拟合后的有效闭环响应控制
│   ├── sysid.py                     # 只读数据审计、拟合和回放验证
│   ├── sysid_report.py               # 图表及来源报告
│   ├── review_wrist.py              # 双腕视频复核图生成
│   └── demo.py                      # 物理抓放演示
├── scripts/                         # 安装、资产重建、辨识和运行入口
├── tests/                           # API、控制、渲染和抓放验收
├── evidence/                        # 本机验收证据，Git 忽略
├── pyproject.toml
└── uv.lock
```

沿用 `bw_robo_brain` 的产品目录边界，资产与引擎实现独立管理。后续引擎增加到 `products/<产品>/<引擎>/<任务>`，共享机器人源资产，在 `backends` 增加适配并在 `make()` 注册。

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

- 动作为 22 个关节的绝对位置目标：升降 1、左右臂及双指各 9、头部 3。顺序通过 `env.model.actuator(i).name` 查询；旋转单位 rad，滑动单位 m，越界或非有限输入报错。
- 观测包含 `observation`（54 维：22 个位置、22 个速度、方块 xyz 与 wxyz 四元数、左 TCP xyz）、`achieved_goal`（方块中心）、`desired_goal`（目标中心）。
- 物理步长 0.002 秒，每动作执行 20 步，控制频率 25 Hz；默认回合上限 750 步。辨识使用原始 30 Hz 数据，并按时间推进物理步数。
- 稀疏奖励：成功为 1，否则为 0。成功要求平面距离 < 3.5 cm、高度误差 < 1.2 cm、方块线速度 < 0.05 m/s，且夹爪已打开；演示还要求曾抬升至 0.50 m 以上。
- `reset(seed=42, options={"randomize": True})` 对方块 xy 做 ±1.5 cm 随机化；当前未评估随机化抓放成功率。
- 相机：`overview`、`front`、`left_wrist`、`right_wrist`。通过 `env.render(camera="left_wrist")` 选择；腕部相机为未标定的名义位姿。与原始腕部视频匹配长宽比时，创建环境传入 `width=480, height=270`。

## 模型及验证边界

源模型为 `/home/szw-bot1/standard_0930/src/mantis_description/urdf/standard.urdf`，用户已确认历史数据对应硬件一致。源资产已复制，日常运行不依赖源目录；`provenance.json` 记录来源和校验值。超过 MuJoCo STL 面数限制的文件无损转换为 OBJ。

底座和轮关节固定；保留升降、双臂夹爪及头部的原始坐标、限位和惯量。连杆碰撞使用凸包，左夹爪接触采用盒状垫片，关闭机器人自碰撞；右夹爪仅保留视觉和关节。

`realdata_v1` 拟合的是位置指令到位置反馈的有效二阶闭环响应。11 个关节采用拟合响应，3 个手臂关节及未记录的升降/头部保留初版控制。仍使用模型动力学补偿；真实电机增益、惯量、接触摩擦和夹持力没有被独立标定。部分参数触及搜索边界，存在不可唯一辨识性。

腕部视频用于方向确认及片段筛选；环境相机视频不参与辨识。完整抓放通过与短片段轨迹误差改善，不等于全姿态、全负载或实机迁移验收通过。

命令见 [COMMAND.md](COMMAND.md)，实际执行记录见 [VALIDATION.md](VALIDATION.md)。

## Conformal pad geometry amendment / 2026-12-02

Current geometry uses four CAD-conformal 4 mm pads. Materials remain uncalibrated; arm-response parameters are unchanged. Earlier identification metrics refer to the historical scene. See [pad construction and limitations](products/std_wholebody/assets/robot/GRIPPER_PADDING.md) and `evidence/gripper_padding/` for current geometry validation.

## 双腕 D405 RGB

已按真机数采加入两路 480×270、30 Hz RGB。使用 `make(wrist_images=True)` 启用图像观测；左右相机的 K、分辨率、安装位置和姿态均可配置，也可用 `camera_config` 传入独立 JSON 或 dict。内参为用户确认的名义近似，安装外参未标定。配置、坐标约定、时序与导出命令见 [双腕相机文档](products/std_wholebody/assets/sensors/README.md)。

## 仓库原始 URDF 预览

在 208 图形桌面终端执行：

```bash
cd /home/szw-bot1/bw_robo_sim
./scripts/preview_urdf.sh
```

打开 `bw_std_description` 的 std_v1 原始 URDF、RViz 和关节滑块。预览使用独立 DDS 域，不接入真机。仓库位置、来源对比、SSH 桌面显示方式与验证结果见 [URDF 来源核对](products/std_wholebody/assets/robot/URDF_SOURCE_REVIEW.md)。
