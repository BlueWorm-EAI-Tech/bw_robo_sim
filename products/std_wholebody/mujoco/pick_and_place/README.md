# std_wholebody / MuJoCo / pick_and_place

固定底盘的 std_v1 整机桌面抓放环境。左臂执行任务，升降、右臂和头部保持 `task.json` 中的抓放初始位置。

- `scene.xml`：可独立用 MuJoCo 加载的完整场景，网格使用相对路径。连杆碰撞是凸分解，引用 `../../assets/robot/meshes/convex/` 下的 6486 个凸块。自碰撞排除 25 对直接相连的父子连杆。
- `task.json`：抓放场景的初始状态 `home`。未列出的执行器关节为 0。`reset()` 把 `home` 写入 `qpos` 和 `ctrl`。`home` 含 `C_joint` -0.42、左臂准备姿势、作为左臂左右镜像并位于桌面上方的右臂，以及 `H_Degree3_joint` +40°。reset 方块位置 `cube_position` 为 [0.52, 0.18, 0.451]。
- `../../assets/robot/`：`std_v1` 源 URDF、原始 STL、OBJ 转换、凸分解网格、左右夹爪垫片及来源清单。
- 场景相机为 `overview`、`front`、`left_wrist`、`right_wrist` 和头部环境相机 `env_cam`。

详细接口、碰撞和相机说明见项目根目录 [README.md](../../../../README.md)，运行命令见 [COMMAND.md](../../../../COMMAND.md)。
