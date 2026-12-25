"""robot_only dataset replay and driver-topic mapping."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
EXAMPLE = ROOT / "examples/robot_only/uncoil_the_cable_and_pull_it_taut_with_both_hands_20261002_181304_ep001"
sys.path.insert(0, str(SCRIPTS))

import robot_only_common as common  # noqa: E402


def test_example_episode_is_in_repo_and_moves_both_arms():
    rows, stamps, parquet = common.load_episode(EXAMPLE, "action")
    assert parquet.is_file()
    assert rows.shape == (2276, 16)
    assert stamps is not None and len(stamps) == 2276
    left = rows[:, 0:7].max(0) - rows[:, 0:7].min(0)
    right = rows[:, 8:15].max(0) - rows[:, 8:15].min(0)
    assert float(left.max()) > 0.1
    assert float(right.max()) > 0.1
    assert common.episode_name(parquet) == EXAMPLE.name


def test_dataset_path_can_be_the_parent_or_the_parquet():
    parent = EXAMPLE.parent
    assert common.resolve_episode_parquet(parent) == common.resolve_episode_parquet(EXAMPLE)
    parquet = EXAMPLE / "data/chunk-000/file-000.parquet"
    assert common.resolve_episode_parquet(parquet) == parquet


def test_row_mapping_matches_degree_order_and_gripper_scale():
    row = np.zeros(16)
    row[0] = 0.1  # left pitch
    row[1] = 0.2  # left roll
    row[2] = 0.3  # left yaw
    row[7] = 1.0
    row[15] = 0.5
    targets = common.row16_to_targets(row)
    assert targets["A_left_Degree1_joint"] == pytest.approx(0.1)
    assert targets["A_left_Degree2_joint"] == pytest.approx(0.3)
    assert targets["A_left_Degree3_joint"] == pytest.approx(0.2)
    assert targets["A_left_Degree8_joint"] == pytest.approx(0.046)
    assert targets["A_right_Degree8_joint"] == pytest.approx(0.023)


def test_topic_names_map_to_robot_only_joints():
    names = list(common.ARM_JOINTS)
    positions = [0.01 * (i + 1) for i in range(14)]
    mapped = common.arm_targets_from_joint_state(names, positions)
    assert mapped["A_left_Degree1_joint"] == pytest.approx(0.01)
    assert mapped["A_right_Degree7_joint"] == pytest.approx(0.14)

    formal = ["L_Shoulder_Pitch_Joint", "R_Shoulder_Yaw_Joint"]
    mapped = common.arm_targets_from_joint_state(formal, [0.4, 0.5])
    assert mapped["A_left_Degree1_joint"] == pytest.approx(-0.4)
    assert mapped["A_right_Degree2_joint"] == pytest.approx(-0.5)

    grip = common.gripper_targets_from_joint_state(["left_gripper", "right_gripper"], [1.0, 0.0])
    assert grip["A_left_Degree8_joint"] == pytest.approx(0.046)
    assert grip["A_right_Degree8_joint"] == pytest.approx(0.0)

    feedback_names = list(common.FDB_V3_NAMES)
    feedback = [0.0] * len(feedback_names)
    feedback[0] = -100.0
    feedback[1] = 0.25
    feedback[8] = 1.0
    mapped = common.feedback_targets_from_joint_state(feedback_names, feedback)
    assert mapped["C_joint"] == pytest.approx(-0.1)
    assert mapped["A_left_Degree1_joint"] == pytest.approx(0.25)
    assert mapped["A_left_Degree8_joint"] == pytest.approx(0.046)


def test_replay_script_runs_on_example(tmp_path):
    out = tmp_path / "replay"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "replay_robot_only.py"),
            "--data",
            str(EXAMPLE.relative_to(ROOT)),
            "--stop-frame",
            "599",
            "--output",
            str(out),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "replay_summary.json").read_text())
    assert summary["frames_replayed"] == 600
    assert summary["left_arm_moved"] is True
    assert summary["right_arm_moved"] is True
    assert summary["published_to_ros"] is False


def test_replay_writes_moving_video(tmp_path):
    import os

    out = tmp_path / "replay_video"
    env = dict(os.environ)
    env["MUJOCO_GL"] = "egl"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "replay_robot_only.py"),
            "--episode",
            str(EXAMPLE.relative_to(ROOT)),
            "--stop-frame",
            "599",
            "--output",
            str(out),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "replay_summary.json").read_text())
    video = summary["video"]
    assert video["frames"] == 600
    assert video["max_pixel_std"] > 1.0
    assert video["max_mean_abs_pixel_change_from_first_frame"] > 0.5
    gif = out / "replay.gif"
    assert gif.is_file() and gif.stat().st_size > 1000
    if video.get("mp4"):
        mp4 = out / "replay.mp4"
        assert mp4.is_file() and mp4.stat().st_size > 1000
