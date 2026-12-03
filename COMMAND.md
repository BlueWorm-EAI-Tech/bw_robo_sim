# 命令手册

在 208 的 `/home/szw-bot1/bw_robo_sim` 内执行。

## 安装

```bash
./scripts/setup.sh          # 仿真与测试
./scripts/setup.sh --sysid  # 同时安装辨识和报告依赖
```

使用项目 `.venv` 及冻结的 `uv.lock`，不修改共享 Python 环境。脚本要求 `uv` 和 Python 3.11；本机验证版本为 Python 3.11.14、MuJoCo 3.3.7、Gymnasium 1.2.2，支持 NVIDIA EGL。视频复核图重建另外需要 `ffmpeg`。安装步骤及环境边界见 [README 环境配置](README.md#运行环境配置已在本机验证)。

## 演示

```bash
./scripts/demo.sh --output evidence/acceptance_realdata
./scripts/demo.sh --dynamics-profile baseline --output evidence/acceptance_baseline
./scripts/demo.sh --viewer
```

默认配置为 `realdata_v1`，默认 seed 为 0，也可用 `--seed 7`。演示没有启用物体随机化。成功退出码为 0，失败非零；输出 `result.json`、`trace.json`、`final.png`、`demo.gif`。

`--viewer` 需在可用图形桌面中运行，或明确设置可访问的 `DISPLAY`。默认无头模式设定 `MUJOCO_GL=egl`，可用环境变量指定本机支持的其它渲染后端。

## 测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q
git diff --check
```

覆盖 Gymnasium、任务分组、复核清单、延迟、力矩截断、状态不被控制器直接改写、确定性 reset、四相机渲染和物理抓放。Gymnasium 关于未归一化动作和无限观测边界的提示是当前 API 设计带来的警告。

## 复现数据辨识

```bash
./scripts/setup.sh --sysid
./scripts/calibrate.sh all \
  --review-manifest products/std_wholebody/mujoco/calibration/review_manifest.json \
  --output evidence/sysid_reproduced
```

只读原始数据，默认不覆盖运行配置。阶段还可选 `audit`、`fit`、`evaluate`；单独 `evaluate` 需要对应输出目录中已有 `candidate.json`。固定复核清单每次都需传入，否则会使用未经过人工图像复核的宽松候选集。

只有显式加入 `--publish` 才会在门槛通过后更新运行配置，且必须提供复核清单。发布门槛是验证集逐关节改善，以及所选配置在测试集总体改善超过 5%。这个工程门槛不等于物理参数唯一可辨识或全任务泛化保证。

```bash
.venv/bin/python -m bw_robo_sim.review_wrist --accepted-only
.venv/bin/python -m bw_robo_sim.sysid_report --output evidence/sysid_strict
```

复核工具只读取左右腕部视频。报告工具读取已有回放结果并生成图表、来源和摘要文件。完整方法与限制见 [标定报告](products/std_wholebody/mujoco/calibration/README.md)。

## 从 URDF 重建场景

```bash
.venv/bin/python scripts/build_assets.py \
  --source /home/szw-bot1/standard_0930/src/mantis_description
```

日常运行不需要重建。工具更新本项目源资产、来源清单及场景，不修改源模型。`task.json` 设置 reset 方块位置和初始关节姿态；桌面、目标区、相机和碰撞由构建脚本生成。改动模型或工作空间后，需要重新检查辨识配置的适用性和物理抓放。

## Conformal pad geometry amendment / 2026-12-02

Current geometry uses four CAD-conformal 4 mm pads. Materials remain uncalibrated; arm-response parameters are unchanged. Earlier identification metrics refer to the historical scene. See [pad construction and limitations](products/std_wholebody/assets/robot/GRIPPER_PADDING.md) and `evidence/gripper_padding/` for current geometry validation.

## 双腕 D405 RGB 导出

```bash
MUJOCO_GL=egl .venv/bin/python -m bw_robo_sim.capture_wrist \
  --steps 25 --output evidence/wrist_d405/capture

# 自定义左右相机内外参
MUJOCO_GL=egl .venv/bin/python -m bw_robo_sim.capture_wrist \
  --camera-config /path/to/wrist_d405.json --output evidence/wrist_custom
```

输出 1 秒仿真内从 t=0 开始的 31 对 RGB PNG，以及时间戳、内外参与本次配置。默认相机配置在 `products/std_wholebody/assets/sensors/wrist_d405.json`。自动图像观测通过 `make(wrist_images=True)` 开启；`env.wrist_frames()` 获取最近一次控制步产生的全部 30 Hz 帧，须每步读取。单次当前时刻快照用 `env.capture_wrist_cameras()`。默认状态观测继续保留，环境相机未调整。完整参数与内外参约定见 [相机文档](products/std_wholebody/assets/sensors/README.md)。

## 仓库原始 URDF 预览

在 208 图形桌面终端执行：

```bash
cd /home/szw-bot1/bw_robo_sim
./scripts/preview_urdf.sh
```

打开 `bw_std_description` 的 std_v1 原始 URDF、RViz 和关节滑块。预览使用独立 DDS 域，不接入真机。仓库位置、来源对比、SSH 桌面显示方式与验证结果见 [URDF 来源核对](products/std_wholebody/assets/robot/URDF_SOURCE_REVIEW.md)。
