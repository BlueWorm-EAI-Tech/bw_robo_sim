# 腕部 D405 与头部环境相机 RGB 仿真

默认配置为 [wrist_d405.json](wrist_d405.json)，包含两路腕部相机和头部环境相机 `env_cam`。腕部图像为 **480×270 RGB、30 fps**。来源记录在 [wrist_d405.provenance.json](wrist_d405.provenance.json)。仿真读取配置，不连接真实相机。

## 内外参

左右相机分别拥有可配置的 `K`、`resolution` 和 `mount`。腕部内参为水平 87°、方形像素、中心主点的**名义针孔近似**，不是实测标定。默认主点按零起点像素中心约定为 `(239.5, 134.5)`。支持不同的 `fx/fy/cx/cy`；焦距必须为正，仅支持零 skew、无畸变的针孔图像。若原始图像带畸变，应使用矫正后的 K。

`mount.position_m` 和 `mount.quaternion_wxyz` 是相机相对于 `parent_body` 的位置及旋转，单位米、四元数顺序 wxyz。旋转把 MuJoCo 相机坐标转换到父坐标：相机 +X 向右、+Y 向上、−Z 朝前。两侧腕部相机固定在各自 `A_*_Degree7_link` 上，随腕部运动，使用当前安装朝向。外参是名义安装位姿，未做手眼标定。运行配置可设置安装位置与姿态；更换父 body 需要更新默认配置并重建场景。

每个输出包中的 `world_from_optical` 使用常见 CV 光学坐标：+X 向右、+Y 向下、+Z 朝前。它是 `T_world_optical`，即把光学坐标点转换到世界坐标。两套坐标约定不要混用。

## 头部环境相机

`env_cam` 是头部 D435i，挂在 `H_Degree3_link` 上，随头部俯仰 `H_Degree3_joint` 运动，分辨率 640×360。安装位姿按头部相机支架网格估计，是名义外参。内参是名义 D435i RGB 视场近似。

## 使用

在仓库根目录执行：

```bash
MUJOCO_GL=egl .venv/bin/python -m bw_robo_sim.capture_wrist \
  --steps 25 --output evidence/wrist_d405/capture

# 自定义内外参
MUJOCO_GL=egl .venv/bin/python -m bw_robo_sim.capture_wrist \
  --camera-config products/std_wholebody/assets/sensors/wrist_d405.json --output evidence/wrist_custom
```

默认配置下，每个采样时刻输出左右腕部和 `env_cam` 三张 PNG，以及 `frames.json`（时间戳、帧号、内外参）和本次 `camera_config.json`。25 个控制步等于 1 秒仿真时间，包含 t=0 时共 31 组同步图像。若配置只保留两路腕部相机，则每个时刻只有两张 PNG。该命令保持初始关节目标。采集随动作变化的图像可用下述接口。

```python
from bw_robo_sim import make

env = make(wrist_images=True, camera_config=None)  # 也可传 JSON 路径或配置 dict
try:
    obs, info = env.reset()
    initial_frames = env.wrist_frames()
    obs, reward, terminated, truncated, info = env.step(env.home)
    left = obs['observation.images.left_wrist_cam']
    right = obs['observation.images.right_wrist_cam']
    env_rgb = obs['observation.images.env_cam']  # 默认配置包含头部环境相机
    frames = env.wrist_frames()  # 本次 step 产生的全部帧，须在下一步之前读取
    metadata = info['wrist_cameras']  # 最新帧时间戳、帧号、K、世界光学位姿
finally:
    env.close()
```

默认 `wrist_images=False`，保留状态观测。可随时调用 `env.capture_wrist_cameras()` 获取当前仿真时刻已配置相机的原尺寸快照；快照不推进仿真，也不改变 30 Hz 自动采样的帧号和缓存。`render(camera='left_wrist')` / `right_wrist` 是预览接口，预览尺寸由 env 的 width/height 决定；采样尺寸以各相机自己的分辨率为准。

## 时序与限制

物理频率 500 Hz，控制频率 25 Hz。自动图像采样按 n/30 秒调度，在达到目标时间的第一个物理步同步渲染已配置的相机视图；实际采样比理想时刻晚不到 2 ms。`scheduled_timestamp_s` 记录理想时刻，`timestamp_s` 记录实际仿真时刻，不是墙钟或硬件时间戳。控制步观测只带最新一组图像，`wrist_frames()` 保留上次 reset/step 产生的全部帧，因此每步可能有 1 或 2 组。缓存在下一次 step/reset 时替换。

相机渲染使用状态副本，不改变仿真动力学。传感器图像隐藏全部 site，包括 group 0 的 TCP 标记和 group 1 的绿色盘子标记 `target`。演示 `--viewer` 的三路相机面板显示绿色盘子，只隐藏 group 0 的 TCP 标记。

目前只提供 RGB，无深度、镜头畸变、噪声、运动模糊、曝光/增益响应、编码失真和传输延迟仿真。曝光、增益等只作为参考记录，不表示视觉响应一致。未加入相机外壳质量与碰撞。腕部图像尺寸和采样频率按数采配置设置。头部环境相机的位姿是按支架网格估计的名义值。
