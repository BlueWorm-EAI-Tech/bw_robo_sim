#!/usr/bin/env python3
"""Replay a recorded episode in the robot_only MuJoCo scene.

Reads the 16-dim `action` or `observation.state` column of a LeRobot episode and
drives the robot_only position actuators frame by frame at 30 Hz. The dataset path
is given on the command line. Nothing is published to ROS and no robot is commanded.

By default the replay is rendered offscreen and saved as replay.mp4 and replay.gif
in the output directory, so the motion can be viewed without a graphical desktop.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot_only_common import (  # noqa: E402
    ROOT,
    SYNC_JOINTS,
    RobotOnlySim,
    episode_name,
    load_episode,
    repo_relative,
    row16_to_targets,
)

DEFAULT_OUT = ROOT / "evidence/robot_only_replay"


class OffscreenRecorder:
    """Render the robot_only scene offscreen and write replay.mp4 and replay.gif."""

    def __init__(self, model, out_dir: Path, camera: str, width: int, height: int, stride: int, gif_fps: float) -> None:
        import mujoco

        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.camera = camera
        self.width = width
        self.height = height
        self.stride = max(1, stride)
        self.fps = 30.0 / self.stride
        self.gif_step = max(1, int(round(self.fps / gif_fps))) if gif_fps > 0 else 1
        self.out_dir = out_dir
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self.full_camera = mujoco.MjvCamera()
        self.full_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.full_camera.lookat[:] = [0.16, 0.0, 0.68]
        self.full_camera.distance = 1.8
        self.full_camera.azimuth = 180.0
        self.full_camera.elevation = -6.0
        self.count = 0
        self.gif_frames = []
        self.first: np.ndarray | None = None
        self.max_change = 0.0
        self.pixel_std_max = 0.0
        out_dir.mkdir(parents=True, exist_ok=True)
        self.mp4 = out_dir / "replay.mp4"
        self.proc = None
        self.mp4_error = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            self.mp4_error = "ffmpeg not found"
        else:
            self.proc = subprocess.Popen(
                [
                    ffmpeg, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{width}x{height}", "-r", f"{self.fps:g}",
                    "-i", "-",
                    "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(self.mp4),
                ],
                stdin=subprocess.PIPE,
            )

    def capture(self, data, index: int) -> None:
        from PIL import Image

        if index % self.stride:
            return
        if self.camera == "full":
            self.renderer.update_scene(data, camera=self.full_camera, scene_option=self.option)
        else:
            self.renderer.update_scene(data, camera=self.camera, scene_option=self.option)
        frame = np.ascontiguousarray(self.renderer.render(), dtype=np.uint8)
        if self.proc is not None and self.proc.stdin is not None:
            self.proc.stdin.write(frame.tobytes())
        if self.first is None:
            self.first = frame.astype(np.int16)
        else:
            change = float(np.mean(np.abs(frame.astype(np.int16) - self.first)))
            self.max_change = max(self.max_change, change)
        self.pixel_std_max = max(self.pixel_std_max, float(frame.std()))
        if self.count % self.gif_step == 0:
            self.gif_frames.append(Image.fromarray(frame.copy()))
        self.count += 1

    def finish(self) -> dict:
        try:
            self.renderer.close()
        except Exception:
            pass
        info: dict = {
            "camera": self.camera,
            "frames": self.count,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
        }
        if self.proc is not None:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            code = self.proc.wait()
            if code != 0 or not self.mp4.is_file() or self.mp4.stat().st_size == 0:
                info["mp4"] = None
                info["mp4_error"] = f"ffmpeg exit {code}"
            else:
                info["mp4"] = self.mp4.name
                info["mp4_bytes"] = self.mp4.stat().st_size
        else:
            info["mp4"] = None
            info["mp4_error"] = self.mp4_error
        gif = self.out_dir / "replay.gif"
        if self.gif_frames:
            self.gif_frames[0].save(
                gif,
                save_all=True,
                append_images=self.gif_frames[1:],
                duration=int(round(1000.0 * self.gif_step / self.fps)),
                loop=0,
            )
            info["gif"] = gif.name
            info["gif_frames"] = len(self.gif_frames)
            info["gif_bytes"] = gif.stat().st_size
        info["max_mean_abs_pixel_change_from_first_frame"] = self.max_change
        info["max_pixel_std"] = self.pixel_std_max
        return info


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Replay a recorded episode in the robot_only scene.")
    p.add_argument(
        "--episode",
        "--data",
        dest="episode",
        type=Path,
        required=True,
        help="Episode directory, dataset directory containing one episode, or parquet file.",
    )
    p.add_argument("--source", choices=["action", "state"], default="action",
                   help="Column to replay: action (default) or observation.state.")
    p.add_argument("--mode", choices=["dynamic", "kinematic"], default="dynamic",
                   help="dynamic: position actuators track each frame (default). kinematic: write joint positions directly.")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--stop-frame", type=int, default=None, help="Last frame, inclusive. Default: end of episode.")
    p.add_argument("--realtime", action="store_true", help="Pace playback at the recorded 30 Hz.")
    p.add_argument("--viewer", action="store_true", help="Show the MuJoCo viewer while replaying. Needs a graphical desktop.")
    p.add_argument("--no-video", action="store_true", help="Skip the offscreen video and GIF output.")
    p.add_argument("--camera", default="full", help="Camera used for the offscreen video. Default full shows the whole robot. Named scene cameras such as overview and front are also accepted.")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--video-stride", type=int, default=1, help="Render every Nth replayed frame (default: 1).")
    p.add_argument("--gif-fps", type=float, default=10.0, help="Frame rate of replay.gif (default: 10).")
    p.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Output directory (default: evidence/robot_only_replay).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    column = "observation.state" if args.source == "state" else "action"
    rows, stamps, parquet = load_episode(args.episode, column)
    n = rows.shape[0]
    start = max(0, args.start_frame)
    stop = n - 1 if args.stop_frame is None else min(args.stop_frame, n - 1)
    if start > stop:
        raise SystemExit(f"empty frame range {start}..{stop} for {n} frames")

    sim = RobotOnlySim()
    lift_hold = float(sim.home.get("C_joint", -0.100))
    first = row16_to_targets(rows[start])
    first["C_joint"] = lift_hold
    sim.place(first)
    sim.hold_lift(lift_hold)

    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)

    recorder = None
    if not args.no_video:
        recorder = OffscreenRecorder(
            sim.model, args.output, args.camera, args.width, args.height, args.video_stride, args.gif_fps
        )

    trace = []
    errs = []
    lift_series = []
    t0 = time.monotonic()
    for i in range(start, stop + 1):
        targets = row16_to_targets(rows[i])
        targets["C_joint"] = lift_hold
        if args.mode == "kinematic":
            sim.place(targets)
        else:
            sim.set_targets(targets)
            sim.step_frame(lock_lift=lift_hold)
        sim.hold_lift(lift_hold)
        qpos = sim.snapshot(SYNC_JOINTS + ["C_joint"])
        frame_err = max(abs(qpos[j] - targets[j]) for j in SYNC_JOINTS)
        lift_series.append(qpos["C_joint"])
        errs.append(frame_err)
        trace.append({
            "frame": i,
            "timestamp_s": None if stamps is None else float(stamps[i]),
            "target": {j: targets[j] for j in SYNC_JOINTS},
            "qpos": qpos,
        })
        if recorder is not None:
            recorder.capture(sim.data, i - start)
        if viewer is not None:
            viewer.sync()
        if args.realtime:
            delay = t0 + (i - start + 1) / 30.0 - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    if viewer is not None:
        viewer.close()

    args.output.mkdir(parents=True, exist_ok=True)
    video_info = None
    if recorder is not None:
        video_info = recorder.finish()

    moved = {
        j: float(max(f["qpos"][j] for f in trace) - min(f["qpos"][j] for f in trace))
        for j in SYNC_JOINTS
    }
    summary = {
        "scene": "products/std_wholebody/mujoco/robot_only/scene.xml",
        "episode": episode_name(parquet),
        "source": column,
        "mode": args.mode,
        "frames_in_episode": int(n),
        "frames_replayed": len(trace),
        "start_frame": start,
        "stop_frame": stop,
        "max_abs_tracking_error": float(max(errs)),
        "mean_abs_tracking_error": float(np.mean(errs)),
        "qpos_range_per_joint": moved,
        "left_arm_moved": any(moved[f"A_left_Degree{k}_joint"] > 1e-3 for k in range(1, 8)),
        "right_arm_moved": any(moved[f"A_right_Degree{k}_joint"] > 1e-3 for k in range(1, 8)),
        "published_to_ros": False,
        "lift_hold_m": lift_hold,
        "lift_qpos_min": float(min(lift_series)),
        "lift_qpos_max": float(max(lift_series)),
        "lift_direction_changes": int(sum(
            1
            for a, b in zip(np.diff(lift_series), np.diff(lift_series)[1:])
            if a * b < 0
        )) if len(lift_series) > 2 else 0,
        "video": video_info,
    }
    (args.output / "replay_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (args.output / "replay_trace.json").write_text(json.dumps(trace, ensure_ascii=False) + "\n")
    summary["wrote"] = repo_relative(args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
