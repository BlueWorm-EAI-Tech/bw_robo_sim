# std_wholebody 真机数据约束的运动响应配置

`realdata_v1` 为默认配置，`baseline` 保留初版控制。两者使用相同机器人几何、质量、惯量和接触参数。

```python
from bw_robo_sim import make
env = make(dynamics_profile="realdata_v1")
# 对照：make(dynamics_profile="baseline")
```

## 配置内容

输入为记录的关节位置指令，输出为关节位置反馈。手臂关节使用带有效延迟和偏差的二阶闭环响应：

```text
q'' = wn² × (u(t-delay) + bias - q) - 2 × damping_ratio × wn × q'
```

在 MuJoCo 中通过模型计算力矩实现这一响应，并按仿真关节力矩上限截断。未被选择的关节继续使用位置伺服。拟合参数是有效运动响应参数，不能解释为真实电机 PID、实测力矩、实际惯量或独立测得的传感器延迟。

默认配置对 11 个关节使用拟合响应；左腕 pitch、右腕 roll/pitch 保留 baseline。升降、头部和底盘不使用这组拟合响应。部分参数的可辨识性有限，具体关节见 `realdata_v1.json` 的 `limited_identifiability_joints`。

## 数据与回放

- 辨识使用 30 Hz 的关节位置指令和位置反馈。数据目录必须用 `--data` 指定。
- 16 维数据中的肩部顺序为 pitch/roll/yaw，URDF 顺序为 pitch/yaw/roll；映射见辨识代码。
- 归一化夹爪 0 为张开、1 为闭合；到米制手指位移的比例采用 URDF 行程。
- 候选片段要求双夹爪持续张开、存在运动，并且指令与状态在限位内。
- 复核清单 `review_manifest.json` 记录片段取舍。
- 数据按任务名称分组，同一任务的不同 episode 不跨拟合、验证和测试集合。
- 每段仅在起点设置记录位置，并用前一帧估计初始速度。随后输入已记录的 action，让仿真自行运动。前 0.2 秒为初始化期，不计入误差。
- 响应回放关闭接触以隔离运动控制；物理抓放使用启用接触的场景。
- 参数及关节是否采用依据拟合集和验证集。

这些响应结果来自短时、视频中可见无接触的片段，不代表所有姿态、负载、长时任务和随机抓取。

## 相机与接触参数

左右腕部相机挂在对应第 7 关节 link 下，采用名义安装位姿和当前安装朝向。`wrist_cameras.json` 记录其外参和内参均未标定。可用 `make(width=480, height=270)` 使用腕部图像的长宽比。

仿真 `overview` 和 `front` 是查看场景的虚拟相机。头部环境相机 `env_cam` 是 D435i，挂在 `H_Degree3_link`，分辨率 640×360，位姿按支架网格估计，属于名义外参。

摩擦、接触柔顺性、物体质量、夹持力，以及连杆质量与惯量不由这组运动响应辨识给出，沿用场景中的参数。

## 文件与复现

- `realdata_v1.json`：运行时参数及回退关节。
- `review_manifest.json`：逐片段纳入或排除记录。
- `realdata_v1.provenance.json`：数据、场景及辨识代码校验值。
- `identification_summary.json`：逐关节误差、划分、样本量和不确定性记录。
- `figures/joint_rmse.png`、`figures/example_trajectory.png`：误差和轨迹图。

```bash
./scripts/setup.sh --sysid

# 复现到独立输出目录；默认不覆盖运行时配置
./scripts/calibrate.sh all \
  --data <dataset-directory> \
  --review-manifest products/std_wholebody/mujoco/calibration/review_manifest.json \
  --output evidence/sysid_reproduced

# 生成双腕审查图，读取两路腕部视频，需要 ffmpeg
.venv/bin/python -m bw_robo_sim.review_wrist --data <dataset-directory> --accepted-only
```

`--publish` 才会在门槛通过后写入运行时 `realdata_v1.json`，且必须提供复核清单。

## 夹爪垫片

左右四个手指都使用贴合 CAD 的约 4 mm 垫片。材料参数未标定。见 [垫片构造与限制](../../assets/robot/GRIPPER_PADDING.md)。

## 相机配置

双腕视图为 480×270、30 Hz，并支持分别替换 K 与安装位姿。默认配置还包含头部环境相机 `env_cam`。内参为名义针孔近似，外参未标定。详见 [相机说明](../../assets/sensors/README.md)。
