# std_wholebody / MuJoCo / pick_and_place

固定底盘的 standard 整机桌面抓放环境，左臂执行任务，升降、右臂和头部保持初始位置。

- `scene.xml`：可独立用 MuJoCo 加载的完整场景，网格使用相对路径。
- `task.json`：22 关节初始位置（未列出的为 0）、reset 方块位置。
- `../../assets/robot/`：源 URDF、原始 STL、必要的 OBJ 转换及来源清单。

详细接口、物理简化及后端扩展约定见项目根目录 [README.md](../../../../README.md)，运行命令见 [COMMAND.md](../../../../COMMAND.md)。
