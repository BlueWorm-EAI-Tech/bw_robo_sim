#!/usr/bin/env python3
"""Synchronize the robot_only MuJoCo scene with driver topics.

Subscribes only. The script never publishes commands and does not start a robot.

Sources:
- command (default): Teleop/joint_angle_solution/smooth and Teleop/gripper_pos
- feedback: joint_states_fdb_V3

Run it with a Python that can import both rclpy and mujoco, after sourcing ROS 2.
`--self-test` publishes messages with the same field layout from a recorded episode
on a localhost-only ROS domain and checks that the simulation follows them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_robot_only import OffscreenRecorder  # noqa: E402
from robot_only_common import (  # noqa: E402
    ARM_JOINTS,
    ROOT,
    SYNC_JOINTS,
    RobotOnlySim,
    arm_targets_from_joint_state,
    episode_name,
    feedback_targets_from_joint_state,
    gripper_targets_from_joint_state,
    load_episode,
    repo_relative,
    row16_to_targets,
)

DEFAULT_OUT = ROOT / "evidence/robot_only_topic_sync"
SELF_TEST_DOMAIN = "87"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Subscribe to driver topics and synchronize the robot_only scene.")
    p.add_argument("--source", choices=["command", "feedback"], default="command",
                   help="command: smooth arm targets and gripper targets. feedback: joint_states_fdb_V3.")
    p.add_argument("--namespace", default="", help="Topic namespace prefix, for example a robot namespace. Default: none.")
    p.add_argument("--arm-topic", default="Teleop/joint_angle_solution/smooth")
    p.add_argument("--gripper-topic", default="Teleop/gripper_pos")
    p.add_argument("--feedback-topic", default="joint_states_fdb_V3")
    p.add_argument("--duration", type=float, default=0.0, help="Seconds to run. 0 means until interrupted.")
    p.add_argument("--viewer", action="store_true", help="Show the MuJoCo viewer.")
    p.add_argument("--video", action="store_true", help="Render offscreen and write sync.mp4 and sync.gif.")
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--self-test", action="store_true",
                   help="Publish local sample messages from --episode and verify synchronization.")
    p.add_argument("--episode", "--data", dest="episode", type=Path, default=None,
                   help="Episode used by --self-test.")
    p.add_argument("--self-test-frames", type=int, default=600, help="Frames published by --self-test.")
    p.add_argument("--start-frame", type=int, default=0, help="First episode frame published by --self-test.")
    return p.parse_args()


def join_topic(namespace: str, topic: str) -> str:
    topic = topic.strip()
    if topic.startswith("/"):
        return topic
    ns = namespace.strip().strip("/")
    return f"/{ns}/{topic}" if ns else topic


class SyncState:
    def __init__(self, source: str) -> None:
        self.source = source
        self.targets: dict[str, float] = {}
        self.counts = {"arm": 0, "gripper": 0, "feedback": 0}
        self.applied: list[dict[str, float]] = []

    def on_arm(self, msg) -> None:
        self.targets.update(arm_targets_from_joint_state(list(msg.name), list(msg.position)))
        self.counts["arm"] += 1

    def on_gripper(self, msg) -> None:
        self.targets.update(gripper_targets_from_joint_state(list(msg.name), list(msg.position)))
        self.counts["gripper"] += 1

    def on_feedback(self, msg) -> None:
        self.targets.update(feedback_targets_from_joint_state(list(msg.name), list(msg.position)))
        self.counts["feedback"] += 1


def make_subscriptions(node, state: SyncState, args, qos) -> list[str]:
    from sensor_msgs.msg import JointState

    topics = []
    if args.source == "feedback":
        t = join_topic(args.namespace, args.feedback_topic)
        node.create_subscription(JointState, t, state.on_feedback, qos)
        topics.append(t)
    else:
        t1 = join_topic(args.namespace, args.arm_topic)
        t2 = join_topic(args.namespace, args.gripper_topic)
        node.create_subscription(JointState, t1, state.on_arm, qos)
        node.create_subscription(JointState, t2, state.on_gripper, qos)
        topics.extend([t1, t2])
    return topics


def run_loop(args, rclpy, node, state: SyncState, sim: RobotOnlySim, duration: float, publisher=None) -> dict:
    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
    recorder = None
    if args.video:
        recorder = OffscreenRecorder(sim.model, args.output, "full", 640, 480, 1, 10.0)
    timestep = float(sim.model.opt.timestep)
    captured = 0
    start = time.monotonic()
    next_tick = start
    next_publish = start
    steps = 0
    samples = []
    draining_until = None
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.0)
        now = time.monotonic()
        if publisher is not None and draining_until is None and now >= next_publish:
            if not publisher.tick():
                draining_until = now + 0.3
            next_publish += 1.0 / 30.0
        if draining_until is not None:
            rclpy.spin_once(node, timeout_sec=0.005)
            if time.monotonic() >= draining_until:
                break
        if state.targets:
            sim.set_targets(state.targets)
        lock_lift = None
        if args.source == "command" or "C_joint" not in state.targets:
            lock_lift = float(sim.home.get("C_joint", -0.100))
        sim.step_once(lock_lift=lock_lift)
        steps += 1
        if steps % sim.steps_per_frame == 0 and state.targets:
            samples.append({
                "t": steps * timestep,
                "target": dict(state.targets),
                "qpos": sim.snapshot([j for j in state.targets if j in sim.acts or True]),
            })
        if recorder is not None and steps % sim.steps_per_frame == 0:
            recorder.capture(sim.data, captured)
            captured += 1
        if viewer is not None:
            viewer.sync()
        if duration > 0 and time.monotonic() - start >= duration:
            break
        next_tick += timestep
        delay = next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        elif delay < -0.5:
            next_tick = time.monotonic()
    if viewer is not None:
        viewer.close()
    video_info = recorder.finish() if recorder is not None else None
    if video_info is not None:
        for key in ("mp4", "gif"):
            name = video_info.get(key)
            if name:
                src = args.output / name
                dst = args.output / name.replace("replay.", "sync.")
                if src.exists():
                    src.replace(dst)
                    video_info[key] = dst.name
    return {"steps": steps, "samples": samples, "elapsed_s": time.monotonic() - start, "video": video_info}


class EpisodePublisher:
    """Publishes episode frames as driver-topic messages for --self-test."""

    def __init__(self, node, rows: np.ndarray, source: str, topics: list[str], frames: int) -> None:
        from sensor_msgs.msg import JointState
        from robot_only_common import FDB_V3_NAMES

        self.JointState = JointState
        self.rows = rows[: max(1, frames)]
        self.source = source
        self.index = 0
        self.period_steps = None
        self.sent = []
        if source == "feedback":
            self.fdb_pub = node.create_publisher(JointState, topics[0], 10)
            self.fdb_names = list(FDB_V3_NAMES)
        else:
            self.arm_pub = node.create_publisher(JointState, topics[0], 10)
            self.grip_pub = node.create_publisher(JointState, topics[1], 10)

    def tick(self) -> bool:
        if self.index >= len(self.rows):
            return False
        row = self.rows[self.index]
        targets = row16_to_targets(row)
        if self.source == "feedback":
            msg = self.JointState()
            msg.name = list(self.fdb_names)
            pos = [0.0] * len(self.fdb_names)
            pos[0] = -100.0  # pelvis height in millimetres
            left = ["left_shoulder_pitch_joint", "left_shoulder_yaw_joint", "left_shoulder_roll_joint",
                    "left_elbow_pitch_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]
            right = ["right_shoulder_pitch_joint", "right_shoulder_yaw_joint", "right_shoulder_roll_joint",
                     "right_elbow_pitch_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
            for k in range(7):
                pos[1 + k] = targets[f"A_left_Degree{k + 1}_joint"]
                pos[9 + k] = targets[f"A_right_Degree{k + 1}_joint"]
            pos[8] = float(np.clip(row[7], 0.0, 1.0))
            pos[16] = float(np.clip(row[15], 0.0, 1.0))
            msg.position = pos
            self.fdb_pub.publish(msg)
            expect = dict(targets)
            expect["C_joint"] = -0.1
        else:
            arm = self.JointState()
            arm.name = list(ARM_JOINTS)
            arm.position = [targets[n] for n in ARM_JOINTS]
            grip = self.JointState()
            grip.name = ["left_gripper", "right_gripper"]
            grip.position = [float(np.clip(row[7], 0.0, 1.0)), float(np.clip(row[15], 0.0, 1.0))]
            self.arm_pub.publish(arm)
            self.grip_pub.publish(grip)
            expect = dict(targets)
        self.sent.append(expect)
        self.index += 1
        return True


def summarize(samples, sent=None) -> dict:
    if not samples:
        return {"samples": 0}
    joints = sorted({j for s in samples for j in s["qpos"]})
    ranges = {j: float(max(s["qpos"][j] for s in samples) - min(s["qpos"][j] for s in samples)) for j in joints}
    errs = [max(abs(s["qpos"][j] - s["target"][j]) for j in s["target"] if j in s["qpos"]) for s in samples]
    return {
        "samples": len(samples),
        "max_abs_tracking_error": float(max(errs)),
        "mean_abs_tracking_error": float(np.mean(errs)),
        "qpos_range_per_joint": ranges,
    }


def main() -> int:
    args = parse_args()
    if args.self_test:
        os.environ.setdefault("ROS_DOMAIN_ID", SELF_TEST_DOMAIN)
        os.environ["ROS_LOCALHOST_ONLY"] = "1"
    try:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    except ImportError:
        print("rclpy is not available. Source the ROS 2 environment and run this script with a Python that provides rclpy.", file=sys.stderr)
        return 2

    rclpy.init(args=None)
    node = rclpy.create_node("robot_only_topic_sync")
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
    state = SyncState(args.source)
    sim = RobotOnlySim()
    publisher = None
    episode = None
    try:
        if args.self_test:
            if args.episode is None:
                raise SystemExit("--self-test requires --episode")
            column = "action"
            rows, _, parquet = load_episode(args.episode, column)
            rows = rows[max(0, args.start_frame):]
            episode = episode_name(parquet)
            from rclpy.qos import QoSProfile as PubQoS
            topics = make_subscriptions(node, state, args, 10)
            publisher = EpisodePublisher(node, rows, args.source, topics, args.self_test_frames)
            # wait for discovery
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
                pubs = node.count_publishers(topics[0])
                if pubs >= 1:
                    break
            duration = 0.0
        else:
            topics = make_subscriptions(node, state, args, qos)
            duration = args.duration
        node.get_logger().info("subscribing: " + ", ".join(topics))
        result = run_loop(args, rclpy, node, state, sim, duration, publisher)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    report = {
        "scene": "products/std_wholebody/mujoco/robot_only/scene.xml",
        "source": args.source,
        "topics": topics,
        "subscribe_only": True,
        "published_commands_to_robot": False,
        "messages_received": state.counts,
        "simulation_steps": result["steps"],
        "elapsed_s": result["elapsed_s"],
        **summarize(result["samples"]),
        "video": result.get("video"),
    }
    if args.self_test:
        sent = publisher.sent
        received = state.counts["feedback"] if args.source == "feedback" else min(state.counts["arm"], state.counts["gripper"])
        # Compare the final received target with the last published frame.
        last = sent[-1] if sent else {}
        final_err = None
        if last and state.targets:
            keys = [k for k in last if k in state.targets]
            final_err = max(abs(state.targets[k] - last[k]) for k in keys) if keys else None
        report.update({
            "self_test": True,
            "episode": episode,
            "frames_published": len(sent),
            "messages_accounted": received,
            "final_target_error_vs_last_published": final_err,
            "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
            "ros_localhost_only": os.environ.get("ROS_LOCALHOST_ONLY"),
            "verification": "local publisher with the driver field layout on a localhost-only ROS domain",
        })
        moved_left = any(report.get("qpos_range_per_joint", {}).get(f"A_left_Degree{k}_joint", 0) > 1e-3 for k in range(1, 8))
        moved_right = any(report.get("qpos_range_per_joint", {}).get(f"A_right_Degree{k}_joint", 0) > 1e-3 for k in range(1, 8))
        report["left_arm_moved"] = moved_left
        report["right_arm_moved"] = moved_right
        report["passed"] = bool(received > 0 and final_err is not None and final_err < 1e-9 and moved_left and moved_right)
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / ("self_test_report.json" if args.self_test else "sync_report.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    report["wrote"] = repo_relative(out)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.self_test and not report.get("passed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
