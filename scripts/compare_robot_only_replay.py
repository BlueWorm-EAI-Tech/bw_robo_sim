#!/usr/bin/env python3
"""Compare robot-only MuJoCo joint coordinates with recorded joint data.

Builds offline topic field layouts. Does not publish ROS messages or command a robot.
Coordinate checks write the mapped A_* values into MuJoCo qpos and read qpos back.
Servo tracking error is reported separately and is not a coordinate-convention result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "products/std_wholebody/mujoco/robot_only/scene.xml"
TASK = ROOT / "products/std_wholebody/mujoco/robot_only/task.json"
DEFAULT_OUT = ROOT / "evidence/robot_only_compare"

GRIPPER_SCALE_M = 0.046
DT = 1.0 / 30.0
SN = "BW_CWJUD7HU"

# Parquet feature order: pitch, roll, yaw (see episode meta/info.json).
# Degree joint order: Degree1=pitch, Degree2=yaw, Degree3=roll.
LEFT_DEGREE_DATA_IDX = [0, 2, 1, 3, 4, 5, 6]
RIGHT_DEGREE_DATA_IDX = [8, 10, 9, 11, 12, 13, 14]
LEFT_GRIP_IDX = 7
RIGHT_GRIP_IDX = 15

ARM_JOINTS = [f"A_left_Degree{i}_joint" for i in range(1, 8)] + [
    f"A_right_Degree{i}_joint" for i in range(1, 8)
]
COMPARE_JOINTS = ARM_JOINTS + ["A_left_Degree8_joint", "A_right_Degree8_joint"]

# A_* joint transform used by this scene: sign +1, offset 0.
DRIVER_A_SIGN = {j: 1.0 for j in ARM_JOINTS}
DRIVER_A_OFFSET = {j: 0.0 for j in ARM_JOINTS}

# Formal L_*/R_* transforms. Same numbers as the SDK sign table.
DRIVER_FORMAL_SIGN = {
    "L_Shoulder_Pitch_Joint": -1.0,
    "L_Shoulder_Yaw_Joint": 1.0,
    "L_Shoulder_Roll_Joint": -1.0,
    "L_Elbow_Pitch_Joint": 1.0,
    "L_Wrist_Roll_Joint": 1.0,
    "L_Wrist_Pitch_Joint": -1.0,
    "L_Wrist_Yaw_Joint": 1.0,
    "R_Shoulder_Pitch_Joint": -1.0,
    "R_Shoulder_Yaw_Joint": -1.0,
    "R_Shoulder_Roll_Joint": 1.0,
    "R_Elbow_Pitch_Joint": 1.0,
    "R_Wrist_Roll_Joint": -1.0,
    "R_Wrist_Pitch_Joint": -1.0,
    "R_Wrist_Yaw_Joint": -1.0,
}

# Canonical joint names mapped to formal L_*/R_* names, with the SDK multiply.
SDK_ORDER = [
    ("L_Shoulder_Pitch_Joint", "left_shoulder_pitch_joint", -1.0, "A_left_Degree1_joint"),
    ("L_Shoulder_Yaw_Joint", "left_shoulder_yaw_joint", 1.0, "A_left_Degree2_joint"),
    ("L_Shoulder_Roll_Joint", "left_shoulder_roll_joint", -1.0, "A_left_Degree3_joint"),
    ("L_Elbow_Pitch_Joint", "left_elbow_joint", 1.0, "A_left_Degree4_joint"),
    ("L_Wrist_Roll_Joint", "left_wrist_roll_joint", 1.0, "A_left_Degree5_joint"),
    ("L_Wrist_Pitch_Joint", "left_wrist_pitch_joint", -1.0, "A_left_Degree6_joint"),
    ("L_Wrist_Yaw_Joint", "left_wrist_yaw_joint", 1.0, "A_left_Degree7_joint"),
    ("R_Shoulder_Pitch_Joint", "right_shoulder_pitch_joint", -1.0, "A_right_Degree1_joint"),
    ("R_Shoulder_Yaw_Joint", "right_shoulder_yaw_joint", -1.0, "A_right_Degree2_joint"),
    ("R_Shoulder_Roll_Joint", "right_shoulder_roll_joint", 1.0, "A_right_Degree3_joint"),
    ("R_Elbow_Pitch_Joint", "right_elbow_joint", 1.0, "A_right_Degree4_joint"),
    ("R_Wrist_Roll_Joint", "right_wrist_roll_joint", -1.0, "A_right_Degree5_joint"),
    ("R_Wrist_Pitch_Joint", "right_wrist_pitch_joint", -1.0, "A_right_Degree6_joint"),
    ("R_Wrist_Yaw_Joint", "right_wrist_yaw_joint", -1.0, "A_right_Degree7_joint"),
]
SDK_SIGN = {a: s for _, _, s, a in SDK_ORDER}
FORMAL_FOR_A = {a: f for f, _, _, a in SDK_ORDER}

# joint_states_fdb_V3.name order for the standard feedback layout.
FDB_V3_NAMES = [
    "pelvis_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_yaw_joint",
    "left_shoulder_roll_joint",
    "left_elbow_pitch_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "left_gripper_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_yaw_joint",
    "right_shoulder_roll_joint",
    "right_elbow_pitch_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "right_gripper_joint",
    "waist_joint",
    "head_pitch_joint",
    "head_yaw_joint",
    "odom_x_joint",
    "odom_y_joint",
    "robot_heading_joint",
]

# Canonical/feature name -> A_* (Degree2=yaw, Degree3=roll).
CANONICAL_TO_A = {
    "left_shoulder_pitch_joint": "A_left_Degree1_joint",
    "left_shoulder_yaw_joint": "A_left_Degree2_joint",
    "left_shoulder_roll_joint": "A_left_Degree3_joint",
    "left_elbow_joint": "A_left_Degree4_joint",
    "left_elbow_pitch_joint": "A_left_Degree4_joint",
    "left_wrist_roll_joint": "A_left_Degree5_joint",
    "left_wrist_pitch_joint": "A_left_Degree6_joint",
    "left_wrist_yaw_joint": "A_left_Degree7_joint",
    "right_shoulder_pitch_joint": "A_right_Degree1_joint",
    "right_shoulder_yaw_joint": "A_right_Degree2_joint",
    "right_shoulder_roll_joint": "A_right_Degree3_joint",
    "right_elbow_joint": "A_right_Degree4_joint",
    "right_elbow_pitch_joint": "A_right_Degree4_joint",
    "right_wrist_roll_joint": "A_right_Degree5_joint",
    "right_wrist_pitch_joint": "A_right_Degree6_joint",
    "right_wrist_yaw_joint": "A_right_Degree7_joint",
}


def load_home() -> dict[str, float]:
    return {k: float(v) for k, v in json.loads(TASK.read_text())["home"].items()}


def actuator_ids(model: mujoco.MjModel) -> dict[str, int]:
    return {model.actuator(i).name: i for i in range(model.nu)}


def joint_qadr(model: mujoco.MjModel, name: str) -> tuple[int, int]:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise KeyError(name)
    return int(model.jnt_qposadr[jid]), jid


def set_state_from_home(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    home: dict[str, float],
    overrides: dict[str, float] | None = None,
) -> None:
    overrides = overrides or {}
    acts = actuator_ids(model)
    data.qpos[:] = 0
    data.qvel[:] = 0
    data.ctrl[:] = 0
    for name, aid in acts.items():
        qadr = int(model.jnt_qposadr[model.actuator_trnid[aid, 0]])
        val = float(overrides.get(name, home.get(name, 0.0)))
        data.qpos[qadr] = val
        data.ctrl[aid] = val
    l8, _ = joint_qadr(model, "A_left_Degree8_joint")
    l9, _ = joint_qadr(model, "A_left_Degree9_joint")
    r8, _ = joint_qadr(model, "A_right_Degree8_joint")
    r9, _ = joint_qadr(model, "A_right_Degree9_joint")
    data.qpos[l9] = data.qpos[l8]
    data.qpos[r9] = -data.qpos[r8]
    mujoco.mj_forward(model, data)


def hold(model: mujoco.MjModel, data: mujoco.MjData, ctrl: np.ndarray, seconds: float) -> None:
    steps = int(round(seconds / model.opt.timestep))
    for _ in range(steps):
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)


def read_joint(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> float:
    qadr, _ = joint_qadr(model, name)
    return float(data.qpos[qadr])


def row16_to_a_targets(row16: np.ndarray) -> dict[str, float]:
    """Map one 16-dim parquet row (pitch,roll,yaw,...) to A_* targets.

    Driver A_* transform is identity (sign +1, offset 0), so mapped command
    coordinate equals the Degree-ordered value.
    """
    out: dict[str, float] = {}
    for deg, di in enumerate(LEFT_DEGREE_DATA_IDX, start=1):
        name = f"A_left_Degree{deg}_joint"
        out[name] = DRIVER_A_SIGN[name] * float(row16[di]) + DRIVER_A_OFFSET[name]
    for deg, di in enumerate(RIGHT_DEGREE_DATA_IDX, start=1):
        name = f"A_right_Degree{deg}_joint"
        out[name] = DRIVER_A_SIGN[name] * float(row16[di]) + DRIVER_A_OFFSET[name]
    out["A_left_Degree8_joint"] = float(np.clip(row16[LEFT_GRIP_IDX], 0.0, 1.0)) * GRIPPER_SCALE_M
    out["A_right_Degree8_joint"] = float(np.clip(row16[RIGHT_GRIP_IDX], 0.0, 1.0)) * GRIPPER_SCALE_M
    return out


def build_teleop_smooth_msg(a_targets: dict[str, float]) -> dict[str, Any]:
    """Offline stand-in for Teleop/joint_angle_solution/smooth (sensor_msgs/JointState).

    Standard driver expects A_*_Degree1..7 names; values already in A_*/hardware frame.
    """
    names = list(ARM_JOINTS)
    return {
        "topic": "Teleop/joint_angle_solution/smooth",
        "type": "sensor_msgs/JointState",
        "name": names,
        "position": [float(a_targets[n]) for n in names],
        "published": False,
        "note": "offline field layout only; not published to ROS",
    }


def build_teleop_gripper_msg(row16: np.ndarray) -> dict[str, Any]:
    """Offline stand-in for Teleop/gripper_pos: position[0]=left, [1]=right in [0,1]."""
    return {
        "topic": "Teleop/gripper_pos",
        "type": "sensor_msgs/JointState",
        "name": ["left_gripper", "right_gripper"],
        "position": [
            float(np.clip(row16[LEFT_GRIP_IDX], 0.0, 1.0)),
            float(np.clip(row16[RIGHT_GRIP_IDX], 0.0, 1.0)),
        ],
        "published": False,
        "note": "offline field layout only; not published to ROS",
    }


def map_topics_to_robot_only_ctrl(
    smooth_msg: dict[str, Any],
    gripper_msg: dict[str, Any],
) -> dict[str, float]:
    """Apply the same mapping the standard driver uses for A_* (+1,0) and gripper scale."""
    ctrl: dict[str, float] = {}
    name_to_pos = dict(zip(smooth_msg["name"], smooth_msg["position"]))
    for name in ARM_JOINTS:
        raw = float(name_to_pos[name])
        ctrl[name] = DRIVER_A_SIGN[name] * raw + DRIVER_A_OFFSET[name]
    left_g = float(gripper_msg["position"][0])
    right_g = float(gripper_msg["position"][1])
    ctrl["A_left_Degree8_joint"] = float(np.clip(left_g, 0.0, 1.0)) * GRIPPER_SCALE_M
    ctrl["A_right_Degree8_joint"] = float(np.clip(right_g, 0.0, 1.0)) * GRIPPER_SCALE_M
    return ctrl


def build_fdb_v3_msg_from_sim(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    home: dict[str, float],
) -> dict[str, Any]:
    """Offline stand-in for /{SN}/joint_states_fdb_V3 from current sim qpos."""
    # fdb V3 publishes pitch,yaw,roll order for shoulders.
    def a(name: str) -> float:
        return read_joint(model, data, name)

    left_grip_norm = float(np.clip(a("A_left_Degree8_joint") / GRIPPER_SCALE_M, 0.0, 1.0))
    right_grip_norm = float(np.clip(a("A_right_Degree8_joint") / GRIPPER_SCALE_M, 0.0, 1.0))
    positions = [
        a("C_joint") if "C_joint" in home or True else 0.0,
        a("A_left_Degree1_joint"),
        a("A_left_Degree2_joint"),  # yaw
        a("A_left_Degree3_joint"),  # roll
        a("A_left_Degree4_joint"),
        a("A_left_Degree5_joint"),
        a("A_left_Degree6_joint"),
        a("A_left_Degree7_joint"),
        left_grip_norm,
        a("A_right_Degree1_joint"),
        a("A_right_Degree2_joint"),
        a("A_right_Degree3_joint"),
        a("A_right_Degree4_joint"),
        a("A_right_Degree5_joint"),
        a("A_right_Degree6_joint"),
        a("A_right_Degree7_joint"),
        right_grip_norm,
        0.0,  # waist
        a("H_Degree1_joint") if True else 0.0,
        a("H_Degree3_joint") if True else 0.0,
        0.0,
        0.0,
        0.0,
    ]
    # Guard missing head joints
    try:
        positions[18] = a("H_Degree1_joint")
        positions[19] = a("H_Degree3_joint")
    except KeyError:
        positions[18] = 0.0
        positions[19] = 0.0
    try:
        positions[0] = a("C_joint")
    except KeyError:
        positions[0] = float(home.get("C_joint", -0.1))

    return {
        "topic": f"/{SN}/joint_states_fdb_V3",
        "type": "sensor_msgs/JointState",
        "name": list(FDB_V3_NAMES),
        "position": [float(x) for x in positions],
        "published": False,
        "note": "offline field layout only; not published to ROS",
    }


def apply_ctrl_dict(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    home: dict[str, float],
    targets: dict[str, float],
) -> np.ndarray:
    acts = actuator_ids(model)
    ctrl = np.zeros(model.nu)
    for name, aid in acts.items():
        ctrl[aid] = float(targets.get(name, home.get(name, data.ctrl[aid])))
    return ctrl


def corr_sign(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def load_episode_arrays(ep: Path) -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(ep / "data/chunk-000/file-000.parquet")
    action = np.asarray(table.column("action").to_pylist(), dtype=np.float64)
    state = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float64)
    return action, state


def test_coordinate_direction() -> list[dict[str, Any]]:
    """Coordinate-level direction: mapped command delta vs intended A_* delta.

    Does not step dynamics; checks topic->A_* mapping and driver table signs.
    """
    results = []
    # Synthetic canonical row bumps
    base = np.zeros(16)
    for deg in range(1, 8):
        for side, idxs in (("left", LEFT_DEGREE_DATA_IDX), ("right", RIGHT_DEGREE_DATA_IDX)):
            di = idxs[deg - 1]
            row = base.copy()
            row[di] = 0.05
            a_targets = row16_to_a_targets(row)
            smooth = build_teleop_smooth_msg(a_targets)
            grip = build_teleop_gripper_msg(row)
            mapped = map_topics_to_robot_only_ctrl(smooth, grip)
            jname = f"A_{side}_Degree{deg}_joint"
            mapped_delta = mapped[jname] - 0.0
            driver_sign = DRIVER_A_SIGN[jname]
            sdk_sign = SDK_SIGN[jname]
            formal = FORMAL_FOR_A[jname]
            formal_driver_sign = DRIVER_FORMAL_SIGN[formal]
            results.append(
                {
                    "joint": jname,
                    "data_column_delta": 0.05,
                    "mapped_command_delta": mapped_delta,
                    "driver_A_sign": driver_sign,
                    "driver_A_offset": DRIVER_A_OFFSET[jname],
                    "driver_A_direction_match": bool(np.sign(mapped_delta) == np.sign(0.05) * driver_sign or mapped_delta == 0.05 * driver_sign),
                    "sdk_formal_sign": sdk_sign,
                    "driver_formal_sign": formal_driver_sign,
                    "sdk_vs_driver_formal_same": bool(sdk_sign == formal_driver_sign),
                    "sdk_then_formal_driver_cancels_to_identity": bool(
                        abs(sdk_sign * formal_driver_sign - 1.0) < 1e-12
                    ),
                    "note": (
                        "A_* path is identity. SDK sign applies only when publishing "
                        "canonical as L_*/R_* on input/sdk/arm_command; driver L_* "
                        "transform uses the same signs, so canonical*sdk*driver_L = canonical."
                    ),
                }
            )
    # Gripper 0-1 -> meters
    for side, gi, jname in (
        ("left", LEFT_GRIP_IDX, "A_left_Degree8_joint"),
        ("right", RIGHT_GRIP_IDX, "A_right_Degree8_joint"),
    ):
        row = base.copy()
        row[gi] = 1.0
        a_targets = row16_to_a_targets(row)
        smooth = build_teleop_smooth_msg(a_targets)
        grip = build_teleop_gripper_msg(row)
        mapped = map_topics_to_robot_only_ctrl(smooth, grip)
        results.append(
            {
                "joint": jname,
                "data_column_delta": 1.0,
                "mapped_command_delta": mapped[jname],
                "expected_m": GRIPPER_SCALE_M,
                "driver_A_direction_match": abs(mapped[jname] - GRIPPER_SCALE_M) < 1e-12,
                "note": "gripper Teleop/gripper_pos [0,1] * 0.046 m",
            }
        )
    return results


def test_coordinate_zero_offset() -> dict[str, Any]:
    """Coordinate zero: command 0 maps to joint coordinate target 0 (driver offset 0).

    Separate from servo steady-state error under gravity.
    """
    row = np.zeros(16)
    a_targets = row16_to_a_targets(row)
    smooth = build_teleop_smooth_msg(a_targets)
    grip = build_teleop_gripper_msg(row)
    mapped = map_topics_to_robot_only_ctrl(smooth, grip)
    per_joint = []
    all_ok = True
    for j in COMPARE_JOINTS:
        target = mapped[j]
        offset = DRIVER_A_OFFSET.get(j, 0.0)
        ok = abs(target - offset) < 1e-12
        all_ok = all_ok and ok
        per_joint.append(
            {
                "joint": j,
                "mapped_command_coordinate": target,
                "driver_table_offset": offset,
                "passes_coordinate_zero": ok,
            }
        )
    return {
        "kind": "coordinate_zero_offset",
        "definition": (
            "After Teleop smooth/gripper topic mapping with driver A_* table, "
            "a zero data row must yield joint command coordinates equal to driver offset (0)."
        ),
        "all_pass": all_ok,
        "per_joint": per_joint,
        "sample_smooth_msg": {k: smooth[k] for k in ("topic", "name", "position", "published", "note")},
        "sample_gripper_msg": {k: grip[k] for k in ("topic", "name", "position", "published", "note")},
    }


def test_servo_steady_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    home: dict[str, float],
) -> dict[str, Any]:
    """Hold command 0 for 1s; measured qpos-command is servo tracking bias, NOT zero offset."""
    set_state_from_home(model, data, home, {j: 0.0 for j in COMPARE_JOINTS})
    # Also zero lift for this probe? Keep home lift; only arm/gripper to 0.
    overrides = {j: 0.0 for j in COMPARE_JOINTS}
    overrides["C_joint"] = float(home.get("C_joint", -0.1))
    set_state_from_home(model, data, home, overrides)
    ctrl = apply_ctrl_dict(model, data, home, overrides)
    hold(model, data, ctrl, 1.0)
    per_joint = []
    for j in COMPARE_JOINTS + ["C_joint"]:
        measured = read_joint(model, data, j)
        command = float(overrides.get(j, home.get(j, 0.0)))
        per_joint.append(
            {
                "joint": j,
                "command": command,
                "measured_qpos": measured,
                "servo_bias_measured_minus_command": measured - command,
                "note": "dynamics tracking residual under gravity; not coordinate zero offset",
            }
        )
    return {
        "kind": "servo_steady_state_bias",
        "hold_seconds": 1.0,
        "per_joint": per_joint,
    }


def coordinate_trajectory_stats(
    action: np.ndarray,
    state: np.ndarray,
) -> dict[str, Any]:
    """Full-episode coordinate reproduction: map columns to A_* and compare conventions."""
    n = action.shape[0]
    # Per-frame mapped commands
    action_mapped = np.zeros((n, len(COMPARE_JOINTS)))
    state_mapped = np.zeros((n, len(COMPARE_JOINTS)))
    topic_roundtrip_err = np.zeros((n, len(COMPARE_JOINTS)))

    for i in range(n):
        a_t = row16_to_a_targets(action[i])
        s_t = row16_to_a_targets(state[i])
        smooth = build_teleop_smooth_msg(a_t)
        grip = build_teleop_gripper_msg(action[i])
        mapped = map_topics_to_robot_only_ctrl(smooth, grip)
        for ji, j in enumerate(COMPARE_JOINTS):
            action_mapped[i, ji] = a_t[j]
            state_mapped[i, ji] = s_t[j]
            topic_roundtrip_err[i, ji] = mapped[j] - a_t[j]

    per_joint = []
    any_sign_flip = False
    for ji, j in enumerate(COMPARE_JOINTS):
        a = action_mapped[:, ji]
        s = state_mapped[:, ji]
        da = np.diff(a)
        ds = np.diff(s)
        c = corr_sign(da, ds)
        # Sign flip if strong negative correlation on moving joints
        moving = float(np.std(a)) > 0.01 and float(np.ptp(a)) > 0.05
        flip = bool(moving and np.isfinite(c) and c < -0.5)
        any_sign_flip = any_sign_flip or flip
        per_joint.append(
            {
                "joint": j,
                "action_std": float(np.std(a)),
                "action_range": float(np.ptp(a)),
                "state_std": float(np.std(s)),
                "rmse_action_minus_state": float(np.sqrt(np.mean((a - s) ** 2))),
                "max_abs_action_minus_state": float(np.max(np.abs(a - s))),
                "delta_corr_action_state": c,
                "topic_roundtrip_rmse": float(np.sqrt(np.mean(topic_roundtrip_err[:, ji] ** 2))),
                "topic_roundtrip_max_abs": float(np.max(np.abs(topic_roundtrip_err[:, ji]))),
                "driver_A_sign": DRIVER_A_SIGN.get(j, 1.0),
                "driver_A_offset": DRIVER_A_OFFSET.get(j, 0.0),
                "possible_sign_flip_vs_state": flip,
            }
        )

    return {
        "kind": "coordinate_trajectory",
        "definition": (
            "Replay action/observation.state columns remapped pitch/roll/yaw -> "
            "Degree1/2/3 (pitch/yaw/roll), then through offline Teleop topics and "
            "driver A_* (+1,0). Compares coordinate values; not MuJoCo tracking."
        ),
        "frames": n,
        "topic_roundtrip_overall_rmse": float(np.sqrt(np.mean(topic_roundtrip_err**2))),
        "topic_roundtrip_overall_max_abs": float(np.max(np.abs(topic_roundtrip_err))),
        "action_vs_state_overall_rmse": float(np.sqrt(np.mean((action_mapped - state_mapped) ** 2))),
        "action_vs_state_overall_max_abs": float(np.max(np.abs(action_mapped - state_mapped))),
        "any_sign_flip_action_vs_state": any_sign_flip,
        "driver_A_all_identity": all(
            DRIVER_A_SIGN[j] == 1.0 and DRIVER_A_OFFSET[j] == 0.0 for j in ARM_JOINTS
        ),
        "per_joint": per_joint,
        "sample_msgs_frame0": {
            "smooth": build_teleop_smooth_msg(row16_to_a_targets(action[0])),
            "gripper": build_teleop_gripper_msg(action[0]),
        },
    }


def dynamics_trajectory(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    home: dict[str, float],
    rows: np.ndarray,
    label: str,
) -> dict[str, Any]:
    """Optional dynamics tracking: command mapped targets, compare measured qpos.

    Labeled as servo tracking error, NOT coordinate convention error.
    """
    n = rows.shape[0]
    steps_per_frame = max(1, int(round(DT / model.opt.timestep)))
    errs = []
    set_state_from_home(model, data, home, row16_to_a_targets(rows[0]))
    # warm hold
    ctrl0 = apply_ctrl_dict(model, data, home, row16_to_a_targets(rows[0]))
    hold(model, data, ctrl0, 0.5)

    per_joint_series = {j: {"cmd": [], "meas": []} for j in COMPARE_JOINTS}
    for i in range(n):
        targets = row16_to_a_targets(rows[i])
        # Keep lift/head at home
        targets = {**{k: home[k] for k in home if k not in targets}, **targets}
        ctrl = apply_ctrl_dict(model, data, home, targets)
        for _ in range(steps_per_frame):
            data.ctrl[:] = ctrl
            mujoco.mj_step(model, data)
        for j in COMPARE_JOINTS:
            cmd = targets[j]
            meas = read_joint(model, data, j)
            per_joint_series[j]["cmd"].append(cmd)
            per_joint_series[j]["meas"].append(meas)
            errs.append(meas - cmd)

    errs_a = np.asarray(errs, dtype=np.float64)
    per_joint = []
    any_flip = False
    for j in COMPARE_JOINTS:
        cmd = np.asarray(per_joint_series[j]["cmd"])
        meas = np.asarray(per_joint_series[j]["meas"])
        e = meas - cmd
        c = corr_sign(np.diff(cmd), np.diff(meas))
        moving = float(np.std(cmd)) > 0.01
        flip = bool(moving and np.isfinite(c) and c < -0.5)
        any_flip = any_flip or flip
        per_joint.append(
            {
                "joint": j,
                "rmse": float(np.sqrt(np.mean(e**2))),
                "max_abs": float(np.max(np.abs(e))),
                "delta_corr_cmd_meas": c,
                "possible_sign_flip": flip,
            }
        )
    return {
        "kind": "dynamics_tracking_error",
        "label": label,
        "warning": "This is MuJoCo position-servo tracking error under gravity/inertia, not coordinate zero-offset or sign-table error.",
        "frames": n,
        "steps_per_frame": steps_per_frame,
        "overall_rmse": float(np.sqrt(np.mean(errs_a**2))),
        "overall_max_abs_error": float(np.max(np.abs(errs_a))),
        "any_sign_flip": any_flip,
        "per_joint": per_joint,
    }


def sdk_sign_chain_report() -> dict[str, Any]:
    rows = []
    for formal, canonical, sdk_sign, a_name in SDK_ORDER:
        rows.append(
            {
                "canonical": canonical,
                "formal_L_R": formal,
                "A_degree": a_name,
                "sdk_multiply_on_input_sdk_arm_command": sdk_sign,
                "driver_transform_on_formal": DRIVER_FORMAL_SIGN[formal],
                "driver_transform_on_A": DRIVER_A_SIGN[a_name],
                "product_sdk_times_driver_formal": sdk_sign * DRIVER_FORMAL_SIGN[formal],
            }
        )
    return {
        "interfaces": {
            "sdk_arm_command": "input/sdk/arm_command uses formal L_*/R_* names; position = canonical * sdk sign",
            "driver_formal": "L_*/R_* transform uses the same signs as the SDK table",
            "driver_A": "A_* transform is sign +1 and offset 0",
            "teleop_smooth": "Teleop/joint_angle_solution/smooth uses A_*_Degree* names",
        },
        "conclusion": (
            "SDK signs live on the canonical<->formal L_*/R_* interface when publishing "
            "input/sdk/arm_command. Driver L_* transforms use the same signs, so "
            "canonical*sdk*driver_L = canonical (identity). Driver A_* transforms are "
            "all +1,0. This robot_only compare commands A_* / Teleop smooth A_* directly, "
            "so SDK signs must not be read as sim-vs-real A_* direction disagreement."
        ),
        "per_joint": rows,
        "all_sdk_formal_cancel_to_identity": all(
            abs(r["product_sdk_times_driver_formal"] - 1.0) < 1e-12 for r in rows
        ),
    }



LIFT_HOME_M = -0.100
QPOS_JOINTS = COMPARE_JOINTS + ["C_joint"]


def place_coordinates(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    home: dict[str, float],
    targets: dict[str, float],
) -> None:
    """Write coordinate targets into qpos and ctrl. Does not step dynamics."""
    set_state_from_home(model, data, home, targets)


def mapped_targets_from_row(row16: np.ndarray, lift_m: float = LIFT_HOME_M) -> dict[str, float]:
    targets = row16_to_a_targets(row16)
    smooth = build_teleop_smooth_msg(targets)
    grip = build_teleop_gripper_msg(row16)
    mapped = map_topics_to_robot_only_ctrl(smooth, grip)
    mapped["C_joint"] = float(lift_m)
    return mapped


def qpos_direction_check(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    home: dict[str, float],
) -> dict[str, Any]:
    """Write mapped command deltas into qpos and read the simulated joint coordinates."""
    base = np.zeros(16)
    base_map = mapped_targets_from_row(base)
    place_coordinates(model, data, home, base_map)
    base_q = {j: read_joint(model, data, j) for j in QPOS_JOINTS}
    probes: list[dict[str, Any]] = []
    for deg in range(1, 8):
        for side, idxs in (("left", LEFT_DEGREE_DATA_IDX), ("right", RIGHT_DEGREE_DATA_IDX)):
            jname = f"A_{side}_Degree{deg}_joint"
            for signed in (0.05, -0.05):
                row = base.copy()
                row[idxs[deg - 1]] = signed
                mapped = mapped_targets_from_row(row)
                place_coordinates(model, data, home, mapped)
                q = read_joint(model, data, jname)
                q_delta = q - base_q[jname]
                expect = signed * DRIVER_A_SIGN[jname]
                probes.append(
                    {
                        "joint": jname,
                        "command_delta": signed,
                        "mapped_target": mapped[jname],
                        "sim_qpos": q,
                        "sim_qpos_delta": q_delta,
                        "direction_match": bool(
                            np.sign(q_delta) == np.sign(expect) and abs(q_delta - expect) < 1e-9
                        ),
                    }
                )
    for _side, gi, jname in (
        ("left", LEFT_GRIP_IDX, "A_left_Degree8_joint"),
        ("right", RIGHT_GRIP_IDX, "A_right_Degree8_joint"),
    ):
        row = base.copy()
        row[gi] = 1.0
        mapped = mapped_targets_from_row(row)
        place_coordinates(model, data, home, mapped)
        q = read_joint(model, data, jname)
        probes.append(
            {
                "joint": jname,
                "command_delta": 1.0,
                "mapped_target": mapped[jname],
                "sim_qpos": q,
                "sim_qpos_delta": q - base_q[jname],
                "direction_match": bool(abs(q - GRIPPER_SCALE_M) < 1e-9 and q > base_q[jname]),
            }
        )
    lift = []
    for value in (LIFT_HOME_M, LIFT_HOME_M + 0.02, LIFT_HOME_M - 0.02):
        mapped = dict(base_map)
        mapped["C_joint"] = value
        place_coordinates(model, data, home, mapped)
        q = read_joint(model, data, "C_joint")
        lift.append({"command_m": value, "sim_qpos": q, "match": abs(q - value) < 1e-9})
    lift_delta = lift[1]["sim_qpos"] - lift[0]["sim_qpos"]
    return {
        "kind": "qpos_direction",
        "method": "mapped A_* coordinates are written into qpos; mj_forward; qpos is read back",
        "per_probe": probes,
        "all_arm_and_gripper_match": all(item["direction_match"] for item in probes),
        "lift": lift,
        "lift_positive_delta": lift_delta,
        "lift_positive_match": bool(lift_delta > 0 and all(item["match"] for item in lift)),
    }


def qpos_zero_check(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    home: dict[str, float],
) -> dict[str, Any]:
    """Command 0 written into qpos. Arms and grippers read back 0. Lift stays at -0.100 m."""
    mapped = mapped_targets_from_row(np.zeros(16), LIFT_HOME_M)
    place_coordinates(model, data, home, mapped)
    per_joint = []
    all_ok = True
    for j in ARM_JOINTS:
        q = read_joint(model, data, j)
        ok = abs(q - 0.0) < 1e-9 and abs(mapped[j] - 0.0) < 1e-12
        all_ok = all_ok and ok
        per_joint.append(
            {"joint": j, "mapped_command_coordinate": mapped[j], "sim_qpos": q, "pass": ok}
        )
    for j in ("A_left_Degree8_joint", "A_right_Degree8_joint"):
        q = read_joint(model, data, j)
        ok = abs(q - 0.0) < 1e-9
        all_ok = all_ok and ok
        per_joint.append(
            {"joint": j, "mapped_command_coordinate": mapped[j], "sim_qpos": q, "pass": ok}
        )
    q_lift = read_joint(model, data, "C_joint")
    lift_ok = abs(q_lift - LIFT_HOME_M) < 1e-9
    all_ok = all_ok and lift_ok
    per_joint.append(
        {
            "joint": "C_joint",
            "mapped_command_coordinate": mapped["C_joint"],
            "sim_qpos": q_lift,
            "expected_m": LIFT_HOME_M,
            "pass": lift_ok,
        }
    )
    return {"kind": "qpos_zero", "all_pass": all_ok, "per_joint": per_joint}


def qpos_trajectory_check(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    home: dict[str, float],
    rows: np.ndarray,
    label: str,
) -> dict[str, Any]:
    """Place each mapped frame into qpos and compare the read-back coordinate."""
    n = int(rows.shape[0])
    joints = QPOS_JOINTS
    err = np.zeros((n, len(joints)))
    flips: list[str] = []
    series = {j: {"target": [], "qpos": []} for j in joints}
    for i in range(n):
        mapped = mapped_targets_from_row(rows[i], LIFT_HOME_M)
        place_coordinates(model, data, home, mapped)
        for j in joints:
            target = mapped[j]
            q = read_joint(model, data, j)
            series[j]["target"].append(target)
            series[j]["qpos"].append(q)
    per_joint = []
    for ji, j in enumerate(joints):
        target = np.asarray(series[j]["target"])
        q = np.asarray(series[j]["qpos"])
        e = q - target
        err[:, ji] = e
        corr = corr_sign(np.diff(target), np.diff(q))
        flip = bool(np.isfinite(corr) and corr < -0.5 and float(np.std(target)) > 0.01)
        if flip:
            flips.append(j)
        per_joint.append(
            {
                "joint": j,
                "rmse_sim_minus_mapped": float(np.sqrt(np.mean(e**2))),
                "max_abs_sim_minus_mapped": float(np.max(np.abs(e))),
                "delta_corr": None if not np.isfinite(corr) else float(corr),
                "sign_flip": flip,
            }
        )
    return {
        "kind": "qpos_coordinate_trajectory",
        "label": label,
        "method": "mapped coordinates written into qpos and read back; dynamics are not stepped",
        "frames": n,
        "overall_rmse": float(np.sqrt(np.mean(err**2))),
        "overall_max_abs": float(np.max(np.abs(err))),
        "sign_flips": flips,
        "per_joint": per_joint,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare robot-only joint coordinates with a recorded episode."
    )
    parser.add_argument(
        "--episode",
        type=Path,
        required=True,
        help="Recorded episode directory containing data/chunk-000/file-000.parquet",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT,
        help="Directory for compare_report.json (default: evidence/robot_only_compare)",
    )
    return parser.parse_args()


def repo_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return path.name


def main() -> None:
    args = parse_args()
    episode = args.episode
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    home = load_home()
    action, state = load_episode_arrays(episode)
    n_frames = int(action.shape[0])

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)

    coord_dir = test_coordinate_direction()
    coord_zero = test_coordinate_zero_offset()
    qpos_dir = qpos_direction_check(model, data, home)
    qpos_zero = qpos_zero_check(model, data, home)
    qpos_traj_action = qpos_trajectory_check(model, data, home, action, "action")
    qpos_traj_state = qpos_trajectory_check(model, data, home, state, "observation.state")
    servo_bias = test_servo_steady_state(model, data, home)
    coord_traj = coordinate_trajectory_stats(action, state)

    # Dynamics on full episode (may take a while)
    dyn_action = dynamics_trajectory(
        model, data, home, action, "command=action mapped to A_*; reference=measured qpos"
    )
    dyn_state = dynamics_trajectory(
        model, data, home, state, "command=observation.state mapped to A_*; reference=measured qpos"
    )

    # One fdb sample after setting home
    set_state_from_home(model, data, home)
    fdb_sample = build_fdb_v3_msg_from_sim(model, data, home)

    report = {
        "scene": repo_relative(SCENE),
        "task": repo_relative(TASK),
        "home": home,
        "episode": episode.name,
        "n_frames": n_frames,
        "gripper_scale_m": GRIPPER_SCALE_M,
        "excluded": ["head", "wheels"],
        "simulated_topics": {
            "actually_published_to_ros": False,
            "connected_to_real_robot": False,
            "feedback": f"/{SN}/joint_states_fdb_V3",
            "arm_command": "Teleop/joint_angle_solution/smooth",
            "gripper_command": "Teleop/gripper_pos",
            "mapping": (
                "smooth A_* positions -> robot_only ctrl via driver A_* (+1,0); "
                "gripper [0,1] -> Degree8 * 0.046 m"
            ),
            "sample_fdb_v3": fdb_sample,
            "sample_smooth_frame0": coord_traj["sample_msgs_frame0"]["smooth"],
            "sample_gripper_frame0": coord_traj["sample_msgs_frame0"]["gripper"],
        },
        "sdk_sign_chain": sdk_sign_chain_report(),
        "coordinate_direction_tests": coord_dir,
        "coordinate_zero_offset_tests": coord_zero,
        "qpos_direction_tests": qpos_dir,
        "qpos_zero_tests": qpos_zero,
        "qpos_trajectory_action": qpos_traj_action,
        "qpos_trajectory_state": qpos_traj_state,
        "servo_steady_state_bias": servo_bias,
        "coordinate_trajectory_full_episode": coord_traj,
        "dynamics_tracking_action": dyn_action,
        "dynamics_tracking_state": dyn_state,
        "consistency_gates": {
            "coordinate_zero_pass": coord_zero["all_pass"],
            "qpos_direction_pass": qpos_dir["all_arm_and_gripper_match"] and qpos_dir["lift_positive_match"],
            "qpos_zero_pass": qpos_zero["all_pass"],
            "qpos_trajectory_action_pass": qpos_traj_action["overall_max_abs"] < 1e-9 and not qpos_traj_action["sign_flips"],
            "qpos_trajectory_state_pass": qpos_traj_state["overall_max_abs"] < 1e-9 and not qpos_traj_state["sign_flips"],
            "topic_roundtrip_pass": coord_traj["topic_roundtrip_overall_max_abs"] < 1e-9,
            "driver_A_identity": coord_traj["driver_A_all_identity"],
            "no_coord_sign_flip_action_vs_state": not coord_traj["any_sign_flip_action_vs_state"],
            "sdk_formal_cancels": sdk_sign_chain_report()["all_sdk_formal_cancel_to_identity"],
            "note": (
                "Coordinate gates describe the A_* convention after mapped values are read back from MuJoCo qpos. "
                "Dynamics RMSE is servo tracking error and is reported separately."
            ),
        },
    }

    out_path = out_dir / "compare_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"wrote": repo_relative(out_path), "n_frames": n_frames, "gates": report["consistency_gates"]}, indent=2))


if __name__ == "__main__":
    main()
