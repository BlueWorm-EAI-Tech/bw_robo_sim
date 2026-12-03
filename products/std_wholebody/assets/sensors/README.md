# 双腕 D405 RGB 仿真

默认配置为 [wrist_d405.json](wrist_d405.json)，对应真机 `std_wholebody` 数采两路腕部相机。175 份数据的两路图像均为 **480×270 RGB、30 fps**；序列号、图像字段、参考光学 frame 和曝光设置来自真机配置。来源及 SHA256 记录在 [wrist_d405.provenance.json](wrist_d405.provenance.json)。读取的是配置和已有数据，没有连接或启动真实相机。

## 内外参

左右相机分别拥有可配置的 `K`、`resolution` 和 `mount`。当前内参为用户确认的水平 87°、方形像素、中心主点的**名义针孔近似**，不是两台设备的实测标定。默认主点按零起点像素中心约定为 `(239.5, 134.5)`。支持不同的 `fx/fy/cx/cy`；焦距必须为正，仅支持零 skew、无畸变的针孔图像。实测原始图像若带畸变，应先确定矫正后的 K，不能直接把带畸变原图内参当成已匹配结果。

`mount.position_m` 和 `mount.quaternion_wxyz` 是相机相对于 `parent_body` 的位置及旋转，单位米、四元数顺序 wxyz。旋转把 MuJoCo 相机坐标转换到腕部父坐标：相机 +X 向右、+Y 向上、−Z 朝前。默认两侧均沿用此前确认的近似安装位姿，固定在各自 `A_*_Degree7_link` 上，随腕部运动。**外参未做手眼标定**。运行配置可修改安装位置与姿态；更换父 body 需要修改默认配置并重建场景。

每个输出包中的 `world_from_optical` 则使用常见 CV 光学坐标：+X 向右、+Y 向下、+Z 朝前。它是 `T_world_optical`，即把光学坐标点转换到世界坐标。两套坐标约定不要混用。

## 使用

在 208 的 `/home/szw-bot1/bw_robo_sim` 中执行：

```bash
MUJOCO_GL=egl .venv/bin/python -m bw_robo_sim.capture_wrist \
  --steps 25 --output evidence/wrist_d405/capture

# 自定义内外参，不修改默认资产
MUJOCO_GL=egl .venv/bin/python -m bw_robo_sim.capture_wrist \
  --camera-config /path/to/wrist_d405.json --output evidence/wrist_custom
```

输出每帧两张 PNG、`frames.json`（时间戳、帧号、内外参）、本次 `camera_config.json`。25 个控制步等于 1 秒仿真时间，包含 t=0 时共 31 对图像。该命令保持初始关节目标，适合检查图像和配置；采集随动作变化的图像可用下述接口。

```python
from bw_robo_sim import make

env = make(wrist_images=True, camera_config=None)  # 也可传 JSON 路径或配置 dict
try:
    obs, info = env.reset()
    initial_frames = env.wrist_frames()
    obs, reward, terminated, truncated, info = env.step(env.home)
    left = obs['observation.images.left_wrist_cam']
    right = obs['observation.images.right_wrist_cam']
    frames = env.wrist_frames()  # 本次 step 产生的全部帧，须在下一步之前读取
    metadata = info['wrist_cameras']  # 最新帧时间戳、帧号、K、世界光学位姿
finally:
    env.close()
```

默认 `wrist_images=False`，保留已有状态观测，避免无需要时渲染。可随时调用 `env.capture_wrist_cameras()` 获取当前仿真时刻的双路原尺寸快照；快照不推进仿真，也不改变 30 Hz 自动采样的帧号和缓存。`render(camera='left_wrist')` / `right_wrist` 继续作为预览接口，预览尺寸由 env 的 width/height 决定；数采尺寸以双腕采样接口为准。

## 时序与限制

物理频率 500 Hz，控制频率 25 Hz。自动图像采样按 n/30 秒调度，在达到目标时间的第一个物理步同步渲染左右视图；实际采样比理想时刻晚不到 2 ms。`scheduled_timestamp_s` 记录理想时刻，`timestamp_s` 记录实际仿真时刻，不是墙钟或硬件时间戳。控制步观测只带最新一对图像，`wrist_frames()` 保留上次 reset/step 产生的全部帧，因此每步可能有 1 或 2 对，不能仅靠每步保存一次 obs 来声称录到了全部 30 fps。缓存在下一次 step/reset 时替换，不无限积累。

相机渲染使用状态副本，不向真机运动接口发指令，不修改仿真动力学。图像隐藏 TCP/目标区域等调试 site，保留真实场景和夹爪视觉资产。

目前只提供 RGB，无深度、镜头畸变、噪声、运动模糊、曝光/增益响应、编码失真和传输延迟仿真。曝光 8000 µs、增益 16 等仅记录为真机参考，不声称视觉响应一致。未加入相机外壳质量与碰撞。环境相机位置不参与本次参考或调整。只有图像尺寸、字段和采样频率与已核对的数采配置一致；视觉精确对齐仍需实测 K 与手眼外参。
