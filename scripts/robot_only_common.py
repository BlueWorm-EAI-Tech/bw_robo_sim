#!/usr/bin/env python3
"""Shared helpers for robot_only dataset replay and driver-topic synchronization.

Joint mapping follows scripts/compare_robot_only_replay.py:
- dataset rows are 16-dim, shoulder order pitch/roll/yaw
- A_* Degree order is Degree1=pitch, Degree2=yaw, Degree3=roll
- arm values map to A_* with sign +1 and offset 0
- gripper values in [0, 1] map to Degree8 = value * 0.046 m
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "products/std_wholebody/mujoco/robot_only/scene.xml"
TASK = ROOT / "products/std_wholebody/mujoco/robot_only/task.json"

GRIPPER_SCALE_M = 0.046
DATA_FPS = 30.0

LEFT_DEGREE_DATA_IDX = [0, 2, 1, 3, 4, 5, 6]
RIGHT_DEGREE_DATA_IDX = [8, 10, 9, 11, 12, 13, 14]
LEFT_GRIP_IDX = 7
RIGHT_GRIP_IDX = 15

ARM_JOINTS = [f"A_left_Degree{i}_joint" for i in range(1, 8)] + [
    f"A_right_Degree{i}_joint" for i in range(1, 8)
]
GRIPPER_JOINTS = ["A_left_Degree8_joint", "A_right_Degree8_joint"]
SYNC_JOINTS = ARM_JOINTS + GRIPPER_JOINTS

# Canonical names in Degree order, per side.
CANONICAL_DEGREE_ORDER = {
    "left": [
        "left_shoulder_pitch_joint",
        "left_shoulder_yaw_joint",
        "left_shoulder_roll_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ],
    "right": [
        "right_shoulder_pitch_joint",
        "right_shoulder_yaw_joint",
        "right_shoulder_roll_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
}

# Accepted topic joint names -> A_* joint. Values for these names are used as-is.
TOPIC_NAME_TO_A: dict[str, str] = {}
for _side in ("left", "right"):
    for _deg, _canon in enumerate(CANONICAL_DEGREE_ORDER[_side], start=1):
        _a = f"A_{_side}_Degree{_deg}_joint"
        TOPIC_NAME_TO_A[_canon] = _a
        TOPIC_NAME_TO_A[_canon.replace("_elbow_joint", "_elbow_pitch_joint")] = _a
        TOPIC_NAME_TO_A[_a] = _a

# Formal L_*/R_* names carry the driver sign table; multiplying restores the A_* value.
FORMAL_TO_A_SIGN: dict[str, tuple[str, float]] = {
    "L_Shoulder_Pitch_Joint": ("A_left_Degree1_joint", -1.0),
    "L_Shoulder_Yaw_Joint": ("A_left_Degree2_joint", 1.0),
    "L_Shoulder_Roll_Joint": ("A_left_Degree3_joint", -1.0),
    "L_Elbow_Pitch_Joint": ("A_left_Degree4_joint", 1.0),
    "L_Wrist_Roll_Joint": ("A_left_Degree5_joint", 1.0),
    "L_Wrist_Pitch_Joint": ("A_left_Degree6_joint", -1.0),
    "L_Wrist_Yaw_Joint": ("A_left_Degree7_joint", 1.0),
    "R_Shoulder_Pitch_Joint": ("A_right_Degree1_joint", -1.0),
    "R_Shoulder_Yaw_Joint": ("A_right_Degree2_joint", -1.0),
    "R_Shoulder_Roll_Joint": ("A_right_Degree3_joint", 1.0),
    "R_Elbow_Pitch_Joint": ("A_right_Degree4_joint", 1.0),
    "R_Wrist_Roll_Joint": ("A_right_Degree5_joint", -1.0),
    "R_Wrist_Pitch_Joint": ("A_right_Degree6_joint", -1.0),
    "R_Wrist_Yaw_Joint": ("A_right_Degree7_joint", -1.0),
}

# joint_states_fdb_V3 position order, used when the message carries no names.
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

LEFT_GRIPPER_NAMES = {"left_gripper", "left_gripper_joint", "L_Hand_L_Joint"}
RIGHT_GRIPPER_NAMES = {"right_gripper", "right_gripper_joint", "R_Hand_L_Joint"}


def repo_relative(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return resolved.name


def load_home() -> dict[str, float]:
    return {k: float(v) for k, v in json.loads(TASK.read_text())["home"].items()}


def actuator_ids(model: mujoco.MjModel) -> dict[str, int]:
    return {model.actuator(i).name: i for i in range(model.nu)}


def joint_qadr(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise KeyError(name)
    return int(model.jnt_qposadr[jid])


class RobotOnlySim:
    """robot_only scene driven by position targets."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.home = load_home()
        self.acts = actuator_ids(self.model)
        self.steps_per_frame = max(1, int(round((1.0 / DATA_FPS) / self.model.opt.timestep)))
        self.reset_home()

    def reset_home(self) -> None:
        d = self.data
        d.qpos[:] = 0
        d.qvel[:] = 0
        d.ctrl[:] = 0
        for name, aid in self.acts.items():
            qadr = int(self.model.jnt_qposadr[self.model.actuator_trnid[aid, 0]])
            val = float(self.home.get(name, 0.0))
            d.qpos[qadr] = val
            d.ctrl[aid] = val
        self._couple_fingers()
        mujoco.mj_forward(self.model, d)

    def _couple_fingers(self) -> None:
        d = self.data
        d.qpos[joint_qadr(self.model, "A_left_Degree9_joint")] = d.qpos[joint_qadr(self.model, "A_left_Degree8_joint")]
        d.qpos[joint_qadr(self.model, "A_right_Degree9_joint")] = -d.qpos[joint_qadr(self.model, "A_right_Degree8_joint")]

    def set_targets(self, targets: dict[str, float]) -> None:
        for name, value in targets.items():
            aid = self.acts.get(name)
            if aid is not None and np.isfinite(value):
                self.data.ctrl[aid] = float(value)

    def place(self, targets: dict[str, float]) -> None:
        """Write targets into qpos and ctrl without stepping dynamics."""
        for name, value in targets.items():
            if name in self.acts and np.isfinite(value):
                self.data.qpos[joint_qadr(self.model, name)] = float(value)
        self.set_targets(targets)
        self.data.qvel[:] = 0
        self._couple_fingers()
        mujoco.mj_forward(self.model, self.data)

    def hold_lift(self, height: float = -0.100) -> None:
        """Keep the lift at a fixed height. Used when the source has no lift command."""
        qadr = joint_qadr(self.model, "C_joint")
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "C_joint")
        self.data.qpos[qadr] = float(height)
        self.data.qvel[int(self.model.jnt_dofadr[jid])] = 0.0
        aid = self.acts.get("C_joint")
        if aid is not None:
            self.data.ctrl[aid] = float(height)

    def step_frame(self, steps: int | None = None, lock_lift: float | None = None) -> None:
        for _ in range(self.steps_per_frame if steps is None else steps):
            mujoco.mj_step(self.model, self.data)
            if lock_lift is not None:
                self.hold_lift(lock_lift)

    def step_once(self, lock_lift: float | None = None) -> None:
        mujoco.mj_step(self.model, self.data)
        if lock_lift is not None:
            self.hold_lift(lock_lift)

    def qpos_of(self, name: str) -> float:
        return float(self.data.qpos[joint_qadr(self.model, name)])

    def snapshot(self, names: list[str]) -> dict[str, float]:
        return {n: self.qpos_of(n) for n in names}


def row16_to_targets(row16: np.ndarray) -> dict[str, float]:
    row16 = np.asarray(row16, dtype=np.float64).reshape(-1)
    if row16.size < 16:
        raise ValueError(f"expected 16 values, got {row16.size}")
    out: dict[str, float] = {}
    for deg, di in enumerate(LEFT_DEGREE_DATA_IDX, start=1):
        out[f"A_left_Degree{deg}_joint"] = float(row16[di])
    for deg, di in enumerate(RIGHT_DEGREE_DATA_IDX, start=1):
        out[f"A_right_Degree{deg}_joint"] = float(row16[di])
    out["A_left_Degree8_joint"] = float(np.clip(row16[LEFT_GRIP_IDX], 0.0, 1.0)) * GRIPPER_SCALE_M
    out["A_right_Degree8_joint"] = float(np.clip(row16[RIGHT_GRIP_IDX], 0.0, 1.0)) * GRIPPER_SCALE_M
    return out


PARQUET_REL = Path("data/chunk-000/file-000.parquet")


def resolve_episode_parquet(path: Path) -> Path:
    """Accept an episode directory, a dataset directory holding episodes, or a parquet file."""
    path = Path(path)
    if path.is_file() and path.suffix == ".parquet":
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"dataset path not found: {path.name}")
    direct = path / PARQUET_REL
    if direct.is_file():
        return direct
    candidates = sorted(p for p in path.glob("*/" + str(PARQUET_REL)) if p.is_file())
    if not candidates:
        candidates = sorted(path.glob("**/data/chunk-*/file-*.parquet"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"no data/chunk-000/file-000.parquet under {path.name}")
    names = ", ".join(sorted({c.parents[2].name for c in candidates})[:10])
    raise ValueError(f"{path.name} contains several episodes; point to one of: {names}")


def load_episode(path: Path, source: str = "action") -> tuple[np.ndarray, np.ndarray | None, Path]:
    import pyarrow.parquet as pq

    parquet = resolve_episode_parquet(path)
    table = pq.read_table(parquet)
    if source not in table.column_names:
        raise KeyError(f"{source} not in {parquet.name}; columns: {table.column_names}")
    rows = np.asarray(table.column(source).to_pylist(), dtype=np.float64)
    stamps = None
    if "timestamp" in table.column_names:
        stamps = np.asarray(table.column("timestamp").to_pylist(), dtype=np.float64).reshape(-1)
    return rows, stamps, parquet


def episode_name(parquet: Path) -> str:
    parts = parquet.resolve().parts
    if len(parts) >= 4 and parts[-3] == "data":
        return parts[-4]
    return parquet.stem


def arm_targets_from_joint_state(names: list[str], positions: list[float]) -> dict[str, float]:
    """Map a JointState arm message to A_* targets by joint name.

    Without names, positions are read as left Degree1..7 then right Degree1..7.
    """
    out: dict[str, float] = {}
    names = list(names or [])
    positions = [float(p) for p in positions]
    if names:
        for name, value in zip(names, positions):
            if name in TOPIC_NAME_TO_A:
                out[TOPIC_NAME_TO_A[name]] = value
            elif name in FORMAL_TO_A_SIGN:
                a, sign = FORMAL_TO_A_SIGN[name]
                out[a] = sign * value
        return out
    order = ARM_JOINTS
    for a, value in zip(order, positions):
        out[a] = value
    return out


def gripper_targets_from_joint_state(names: list[str], positions: list[float]) -> dict[str, float]:
    names = list(names or [])
    positions = [float(p) for p in positions]
    left = right = None
    if names:
        for name, value in zip(names, positions):
            if name in LEFT_GRIPPER_NAMES:
                left = value
            elif name in RIGHT_GRIPPER_NAMES:
                right = value
    if left is None and right is None:
        if len(positions) > 0:
            left = positions[0]
        if len(positions) > 1:
            right = positions[1]
    out: dict[str, float] = {}
    if left is not None:
        out["A_left_Degree8_joint"] = float(np.clip(left, 0.0, 1.0)) * GRIPPER_SCALE_M
    if right is not None:
        out["A_right_Degree8_joint"] = float(np.clip(right, 0.0, 1.0)) * GRIPPER_SCALE_M
    return out


def feedback_targets_from_joint_state(names: list[str], positions: list[float]) -> dict[str, float]:
    """Map joint_states_fdb_V3 to robot_only targets.

    Arm values follow the A_* convention. Gripper feedback is in [0, 1].
    pelvis_joint is the lift height in millimetres and becomes C_joint in metres.
    Head feedback maps head_yaw_joint to H_Degree1_joint and head_pitch_joint to H_Degree3_joint.
    """
    names = list(names or []) or list(FDB_V3_NAMES)
    values = dict(zip(names, [float(p) for p in positions]))
    out = arm_targets_from_joint_state(list(values.keys()), list(values.values()))
    out.update(gripper_targets_from_joint_state(list(values.keys()), list(values.values())))
    if "pelvis_joint" in values:
        out["C_joint"] = values["pelvis_joint"] / 1000.0
    if "head_yaw_joint" in values:
        out["H_Degree1_joint"] = values["head_yaw_joint"]
    if "head_pitch_joint" in values:
        out["H_Degree3_joint"] = values["head_pitch_joint"]
    return out
