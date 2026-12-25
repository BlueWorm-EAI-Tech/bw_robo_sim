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

`realdata_v1` 是默认配置，`baseline` 是对照配置。`realdata_v1` 是位置指令到位置反馈的有效闭环响应，不是真实电机增益。说明见 [标定说明](products/std_wholebody/mujoco/calibration/README.md)。
