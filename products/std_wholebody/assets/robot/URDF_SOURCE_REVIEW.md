# URDF 来源核对 / 2026-12-02

用户指定的仓库已克隆到 `/home/szw-bot1/bw_std_description`：

- 仓库：https://github.com/BlueWorm-EAI-Tech/bw_std_description.git
- 核对提交：`c1a853488c6c66cfd6156802e331cab455b2acf7`
- 本次完整检出整体形态 `std_v1` 的资源；使用浅克隆、按需下载和稀疏检出，未完整下载其他形态的网格。
- 复用已有网格时先核对 Git blob ID，检出后再次逐文件计算 SHA256；检出工作区干净，没有修改上游源码。

## 与当前仿真源模型的对比

比较对象为仓库 `urdf/std_v1.urdf` 与本项目 `assets/robot/standard.urdf`。两者均有 27 个 link、26 个 joint。递归比较全部 XML 元素属性，数值采用 atol=1e-9、rtol=1e-7；忽略显示名称、数值格式，以及内容哈希相同但路径前缀不同的 mesh URI。

- 关节关系、origin、axis、限位、惯性及视觉/碰撞变换没有发现数值差异。
- 全部 26 个 STL 的 SHA256 一致。
- 唯一剩余属性差异：`D_left_Link` 的视觉颜色 alpha，旧模型为 0.25，新仓库为 1，即左轮从半透明改为不透明。
- 这说明仅替换成该仓库的 std_v1 不能解释或修复其他结构/姿态差异；仍需定位用户观察到的问题是否来自模型选型、初始姿态或 MuJoCo 转换。
- 本次没有修改运行场景、垫片、腕部相机或历史辨识配置。

详细逐网格哈希及差异位于项目 `evidence/urdf_review/report.json`。

## URDF 可视化

在 **208 的图形桌面终端** 执行：

```bash
cd /home/szw-bot1/bw_robo_sim
./scripts/preview_urdf.sh
```

该命令打开上游 std_v1 的 RViz 与关节滑块窗口；预览的是仓库原始 URDF，不是添加过垫片、相机和控制设置的 MuJoCo 场景。默认使用 localhost DDS domain 181，不接入真机控制或相机。首用会在 `evidence/urdf_review/ros/` 独立构建描述包，不更改共享 ROS 安装或上游源码。`BW_STD_DESCRIPTION_ROOT` 可覆盖源码路径，`BW_SIM_PREVIEW_DOMAIN_ID` 可覆盖预览域。

经 SSH 操作但要在 208 桌面显示时：

```bash
DISPLAY=:0 /home/szw-bot1/bw_robo_sim/scripts/preview_urdf.sh
```

需要桌面会话的显示访问权限；这不是在本地电脑打开远程图形窗口。

仅检查启动参数：

```bash
./scripts/preview_urdf.sh --show-args
```

验证：描述包 colcon 构建成功、启动参数检查通过；在 DISPLAY=:0 启动 RViz、关节 GUI 和 robot_state_publisher，确认 OpenGL 4.6、全部 link 成功载入，未出现网格加载错误。验证后以 SIGINT 关闭全部预览进程；GUI 的退出日志为中断退出，不作为运行时故障。日志保留于 `evidence/urdf_review/rviz_preview.log`。未执行真机运动。
