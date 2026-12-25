# URDF 预览

仿真使用的模型副本是 `products/std_wholebody/assets/robot/standard.urdf`，对应 `std_v1` 全身模型。

## 可视化

在图形桌面终端、仓库根目录执行：

```bash
BW_STD_DESCRIPTION_ROOT=<description-package> ./scripts/preview_urdf.sh
```

该命令打开 `std_v1` 的 RViz 与关节滑块窗口。预览的是描述包中的原始 URDF，不是添加了垫片、相机和控制设置的 MuJoCo 场景。默认使用 localhost DDS domain 181，不接入真机控制或相机。预览构建输出位于 `evidence/urdf_review/ros/`。`BW_STD_DESCRIPTION_ROOT` 必须指定描述包路径，`BW_SIM_PREVIEW_DOMAIN_ID` 可指定预览域。预览需要 ROS 2。

在已有图形桌面会话中显示时，先设置该会话的 `DISPLAY`，再运行：

```bash
BW_STD_DESCRIPTION_ROOT=<description-package> ./scripts/preview_urdf.sh
```

仅检查启动参数：

```bash
BW_STD_DESCRIPTION_ROOT=<description-package> ./scripts/preview_urdf.sh --show-args
```
