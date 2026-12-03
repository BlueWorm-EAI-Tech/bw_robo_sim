# Validation / 2026-12-02

Host: 208; project: `/home/szw-bot1/bw_robo_sim`.

The validation below was recorded before the repository's first commit. Check Git for the current branch and remote state.

## Environment setup recheck / 2026-12-03

- Ubuntu 22.04.5 LTS, RTX 5080, NVIDIA driver 595.99.02, uv 0.9.9, Python 3.11.14.
- Both `./scripts/setup.sh` and `./scripts/setup.sh --sysid` passed after the installer pinned Python 3.11.
- A temporary demo run passed with `success: true`, lift and release, and exit code 0; its output was removed after verification.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q` passed: 17 tests, 6 Gymnasium warnings. Plugin auto-loading was disabled because the host ROS pytest plugin cannot import its Python 3.10 dependencies into this Python 3.11 environment.

## Resource sizing measurement / 2026-12-03

- One default headless demo: 13.99 s wall time, 15.45 s CPU time, 4083 MiB peak process RSS, 330 MiB peak increase in total GPU memory use, `success: true`.
- Full 17-test suite: 48.78 s wall time, 49.95 s CPU time, 6238 MiB peak process RSS, 644 MiB peak increase in total GPU memory use, all passed.
- GPU baseline was 644 MiB on a shared RTX 5080; GPU changes are whole-card samples rather than per-process allocation. Temporary benchmark outputs were removed.
- Current on-disk sizes: `.venv` 459 MiB, robot assets 258 MiB, `.git` 104 MiB. The README minimum specification is an estimate from these measurements, not a validation on lower-spec hardware.

## Current default: realdata_v1

- Python 3.11.14; MuJoCo 3.3.7; Gymnasium 1.2.2; NVIDIA RTX 5080.
- Frozen setup with identification extra: passed (`./scripts/setup.sh --sysid`).
- MJCF compilation: passed; nq=29, nv=28, nu=22, meshes=26.
- Pytest: **11 passed**, 6 expected Gymnasium warnings; `evidence/sysid_strict/pytest.txt`.
- Warnings concern physical-unit actions and unbounded observation spaces; no test failures.
- EGL rendering: overview, front, left_wrist, right_wrist passed.
- GLFW default-profile viewer: opened on DISPLAY=:0, running verified, closed; `evidence/sysid_strict/viewer.json`.
- Full physical grasp with contacts enabled: passed, both left pads touched cube, cube lifted and released at target.
- Maximum cube center z: 0.567380403 m; final cube xyz: [0.399432088, 0.279966748, 0.449991477] m.
- No force-limit clipping occurred during reviewed response replay.

## Identification evidence

- Audited 175 datasets, 138688 frames, nominal 30 Hz.
- Shoulder order mapped from pitch/roll/yaw to URDF pitch/yaw/roll; user confirmed matching hardware.
- Gripper direction checked from paired wrist video: normalized 0=open, 1=closed. Metric opening scale remains inherited from URDF.
- Both wrist cameras have nominal, explicitly uncalibrated extrinsics; environment-camera video was not used.
- Reviewed 87 candidate windows via paired wrist frames; accepted 34 one-second windows: train 21, validation 6, test 7. Task groups do not cross splits.
- Labels mean no visible contact in sampled wrist frames, not force-sensor-confirmed free motion.
- Per-joint profile selection used validation only; 11 joints selected, 3 arm joints retain baseline control.
- Reviewed task-disjoint test RMSE: 0.006808019 -> 0.003164000 rad (53.5% lower).
- Some test task groups were seen in exploratory round 1. Two previously unevaluated task groups have one window each: 0.001856722 -> 0.001388045 rad (25.2% lower).
- Right wrist yaw regressed on reviewed test: 0.000930193 -> 0.002952320 rad; retained rather than selecting again on test errors.
- Some response parameters hit search boundaries and are not uniquely identifiable from this dataset.
- These are short-window, small-sample response results; not full-episode, all-load or sim-to-real validation.

## Reproduction and integrity

- Exact reproduction passed: selected parameters, baseline metrics and identified metrics identical in `evidence/sysid_reproduced/`.
- Paired wrist review sheets regenerated using local ffmpeg: passed; `evidence/wrist_review_reproduced/`.
- Original 175 Parquet SHA256 values unchanged; 66 used wrist video file hashes verified.
- Source model provenance retained. No real robot, camera, driver, shared Python environment or existing project was modified.
- Python syntax, text whitespace, relative documentation links and `git diff --check`: passed.
- Simulation and viewer processes created for validation were closed. Environments, reproducible tools and evidence are retained.

Detailed results, figures and limitations: [calibration report](products/std_wholebody/mujoco/calibration/README.md).

## Historical initial baseline

The initial baseline passed its original 5-test suite and contact-only grasp. Evidence remains in `evidence/acceptance/` and `evidence/pytest.txt`. Exploratory identification results (including the earlier 32.7% improvement) remain in `evidence/sysid/`; they are not the final reviewed result.

## Conformal pad geometry amendment / 2026-12-02

Current geometry uses four CAD-conformal 4 mm pads. Materials remain uncalibrated; arm-response parameters are unchanged. Earlier identification metrics refer to the historical scene. See [pad construction and limitations](products/std_wholebody/assets/robot/GRIPPER_PADDING.md) and `evidence/gripper_padding/` for current geometry validation.

Current pad revision: **13 tests passed**, 6 expected Gymnasium warnings. Both `realdata_v1` and `baseline` physical demos passed with bilateral left-pad contacts, lift and release. Default-profile peak cube center z = 0.567683703 m. Both empty grippers reached the derived 91.33 mm sum-travel boundary without exceeding it in per-physics-step checks under both profiles.

## Current wrist D405 RGB revision / 2026-12-02

- 17 tests passed, with the same 6 expected Gymnasium warnings; `evidence/wrist_d405/pytest.txt`.
- All 175 dataset metadata files agree on paired wrist RGB at 480x270, 30 fps. Device identities and reference capture settings are recorded with source hashes.
- Verified off-center principal points, unequal focal lengths, configurable mounts, camera following wrist motion, frame-buffer isolation and reset.
- One simulated second yields 31 synchronized pairs including t=0. Each actual sample falls at the first 2 ms physics step after its ideal 30 Hz timestamp.
- Camera-enabled and state-only simulations produce matching qpos/qvel to 1e-12 in the tested moving-arm rollout.
- Existing physical grasp, gripper geometry/closure and four-view render tests passed.
- Camera intrinsics/extrinsics remain explicitly approximate and configurable. No real-camera/robot operation, depth, distortion or photometric matching is claimed.
- Export evidence: `evidence/wrist_d405/capture/frames.json`, paired PNG files and `camera_config.json`.

## Upstream URDF inspection / 2026-12-02

- Cloned `bw_std_description` at c1a853488c6c66cfd6156802e331cab455b2acf7; sparse v1 assets are complete and the source worktree is clean.
- Compared all XML attributes with numeric tolerance, and SHA256 of all 26 meshes: kinematics/inertia/geometry agree with the current source. Only the left-wheel visual alpha differs (0.25 vs 1).
- Isolated colcon build, launch argument inspection and actual RViz/GUI/RSP startup passed. Preview processes were stopped; no real robot/camera access.
- Current simulation assets and calibration were not replaced. Details: `products/std_wholebody/assets/robot/URDF_SOURCE_REVIEW.md`; evidence: `evidence/urdf_review/`.
