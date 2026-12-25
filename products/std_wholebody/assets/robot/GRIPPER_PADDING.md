# Conformal gripper pads

左右夹爪的四个手指都带有贴合原始 CAD 的约 4 mm 垫片，覆盖各自最大的连通内侧接触面。金属 CAD 外观和原始连杆惯量保持不变。垫片保留收窄轮廓和弯曲接触面。每个垫片由 166 个按源三角面生成的闭合凸块组成。黑色网格可见，碰撞块隐藏。

左右夹爪通过关节等式约束联动：`A_left_Degree9_joint = +A_left_Degree8_joint`，`A_right_Degree9_joint = -A_right_Degree8_joint`。

## Geometry and closure

- 法向厚度：四个垫片为 3.999532 到 4.000776 mm。
- 接触面面积：每个手指约 2366 平方毫米。
- 带垫片后的闭合行程上限：左夹爪两指行程之和 83.980 mm，右夹爪 83.961 mm。对应的单指位置目标上限约为 41.990 mm 和 41.980 mm。
- 原始 URDF 的手指关节范围仍保留，执行器范围按垫片后的行程设置。
- 空载闭合用固定腱限制两指滑移行程之和。夹爪位置伺服的速度阻尼为 kv 80。腱限位没有额外激活余量。这些是数值控制和限位设置，不是垫片刚度或阻尼的实测值。
- 相对的垫片之间关闭碰撞。垫片与物体、垫片与场景的碰撞仍然启用。这是近似的空载闭合限位，不是可变形橡胶模型。
- 手指金属背面没有单独的碰撞模型。垫片区域以外的接触不在模型范围内。

## Material

垫片摩擦为 `2 .02 .002`，接触默认 `solref 0.008 1`、`solimp 0.95 0.99 0.001`，这些参数未标定。密度、垫片质量、硬度和可压缩性未知，模型没有单独加入垫片质量。这组几何不表示真实抓取力、抗滑能力或负载能力。

`realdata_v1` 和 `baseline` 是有效闭环响应配置，不是真实电机增益。

## Reproduction

在仓库根目录执行：

```bash
.venv/bin/python scripts/build_assets.py --source <description-package>
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q
./scripts/demo.sh --output evidence/gripper_padding/realdata_final
./scripts/demo.sh --dynamics-profile baseline --output evidence/gripper_padding/baseline_final
```

`<description-package>` 是包含 `urdf/std_v1.urdf` 的描述包根目录。

`gripper_padding.json` 记录源变换、接触面、哈希、厚度和闭合限位。`meshes/padding/*_construction.npz` 保存源接触面和法向偏移构造记录。测试检查资产哈希、与源面重合、法向厚度、封闭性，以及两侧夹爪在每个物理步的最大闭合。
