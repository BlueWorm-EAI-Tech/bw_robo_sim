# std_wholebody 真机数据约束的运动响应配置

`realdata_v1` 为默认配置，`baseline` 保留初版控制。两者使用相同机器人几何、质量、惯量和接触参数。

```python
from bw_robo_sim import make
env = make(dynamics_profile="realdata_v1")
# 对照：make(dynamics_profile="baseline")
```

## 本次实际辨识了什么

输入为记录的关节位置指令，输出为关节位置反馈。为每个手臂关节拟合带有效延迟和偏差的二阶闭环响应：

```text
q'' = wn² × (u(t-delay) + bias - q) - 2 × damping_ratio × wn × q'
```

在 MuJoCo 中通过模型计算力矩实现这一响应，并按原有仿真关节力矩上限截断。未被选择的关节继续使用初版位置伺服。模型驱动的动力学补偿仍然存在；拟合参数是有效运动响应参数，不能解释为真实电机 PID、实测力矩、实际惯量或独立测得的传感器延迟。

默认启用验证集上改善的 11 个关节；左腕 pitch、右腕 roll/pitch 保留 baseline。未更新升降、头部或底盘响应。部分参数达到搜索边界，说明短时位置数据不能唯一辨识它们；具体关节见 `realdata_v1.json` 的 `limited_identifiability_joints`。

## 数据、筛选与验证

- 数据源：`/home/szw-bot1/mantis_data/wholebody`，175 份数据集、138,688 帧，30 Hz。
- 16 维数据顺序中的肩部为 pitch/roll/yaw，URDF 为 pitch/yaw/roll；重排映射见辨识代码及审计文件，手臂方向采用现有 standard 定义。
- 腕部图像确认归一化夹爪 0 为张开、1 为闭合；到米制手指位移的比例仍采用 URDF 行程，没有进行实际指间距测量。
- 先筛选双夹爪持续张开、存在运动、指令与状态均在原有限位内的 2 秒候选片段；不放宽限位，也不悄悄截断输入数据。
- 对 87 个候选片段的前 1 秒做双腕图像复核，采用第 0、7、14、21、29 帧。保留 34 段，其余因接触风险、遮挡或间隙不清而排除。取舍记录见 `review_manifest.json`。
- 最终为 21 段拟合、6 段验证、7 段测试，每段 30 帧。以任务名称做确定性分组，同一任务的不同 episode 不跨集合。
- 每段仅在起点设置真机位置、用前一帧估计初始速度。随后输入历史 action，让仿真自行运动，过程中不重写关节状态。前 0.2 秒为初始化期，不计入误差。
- 响应回放关闭接触以隔离运动控制；完整物理抓放验证重新启用接触。
- 参数及关节是否采用只依据拟合/验证集；测试误差不用于逐关节挑选参数。

最终 7 段测试的总体 RMSE 为 **0.006808 → 0.003164 rad，改善约 53.5%**。其中部分任务在首轮探索中已经评估过，不能把这 7 段全部称为首次接触的测试数据。首轮未评估过的两个任务各保留一段，其 RMSE 为 **0.001857 → 0.001388 rad，改善约 25.2%**。

逐关节结果并非全部改善：右腕 yaw 的测试 RMSE 为 **0.000930 → 0.002952 rad**（约 0.053° → 0.169°）。该关节因验证集改善而被选中，未根据测试集结果再次挑选参数；保留此退化以如实反映泛化差异。

这是小样本、短时、视频可见无接触片段的验证。视频抽帧无法排除不可见或短暂接触，没有力传感器真值；不代表所有姿态、负载、长时任务和随机抓取均已验证。首轮 32.7% 的结果仅保存在探索记录中，已由本次收紧后的结果替代。

## 腕部相机与接触参数

左右腕部相机都挂在对应第 7 关节 link 下，采用名义安装位姿。`wrist_cameras.json` 明确记录其外参和内参均未标定；仅参考腕部画面中的观察方向和夹爪可见关系，不宣称像素级配准。可用 `make(width=480, height=270)` 保持原视频长宽比。

环境相机视频不参与筛选、辨识或几何标定。仿真 `overview/front` 只是查看场景的虚拟相机。

摩擦、接触柔顺性、物体质量、夹持力，以及连杆质量/惯量均未从这批数据中辨识，沿用 baseline 参数。完整抓放通过只能说明该固定任务仍能运行，不能证明这些物理参数已被实机标定。

## 文件与复现

- `realdata_v1.json`：运行时参数及回退关节。
- `review_manifest.json`：逐片段纳入/排除记录。
- `realdata_v1.provenance.json`：原始 Parquet、使用的腕部视频、场景及辨识代码校验值。
- `identification_summary.json`：逐关节误差、划分、样本量和不确定性记录。
- `figures/joint_rmse.png`、`figures/example_trajectory.png`：误差和轨迹图。
- 项目 `evidence/sysid_strict/`：本次审计、拟合日志、回放轨迹、物理抓放动图和测试日志。`evidence/sysid/` 保留首轮探索记录。

```bash
cd /home/szw-bot1/bw_robo_sim
./scripts/setup.sh --sysid

# 复现到独立输出目录；默认不覆盖运行时配置
./scripts/calibrate.sh all \
  --review-manifest products/std_wholebody/mujoco/calibration/review_manifest.json \
  --output evidence/sysid_reproduced

# 重新生成双腕审查图，只读取两路腕部视频，需要 ffmpeg
.venv/bin/python -m bw_robo_sim.review_wrist --accepted-only
```

`--publish` 才会在验证门槛通过后写入运行时 `realdata_v1.json`，且必须提供复核清单。复现不等于获得新的独立测试结果；后续调参应另留测试数据。

## Conformal pad geometry amendment / 2026-12-02

Current geometry uses four CAD-conformal 4 mm pads. Materials remain uncalibrated; arm-response parameters are unchanged. Earlier identification metrics refer to the historical scene. See [pad construction and limitations](../../assets/robot/GRIPPER_PADDING.md) and `evidence/gripper_padding/` for current geometry validation.

## 后续双腕 RGB 配置

双腕视图现已按数采接口配置为 480×270、30 Hz，并支持分别替换 K 与安装位姿。内参仍为名义针孔近似、外参仍未标定；这不是手眼或相机标定结果，也不改变历史动力学辨识指标。详见 [双腕相机说明](../../assets/sensors/README.md)。
