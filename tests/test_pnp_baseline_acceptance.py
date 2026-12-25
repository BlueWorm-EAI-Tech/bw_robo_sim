"""Pick-and-place baseline: complete acceptance checks (DRAFT, not part of the repo).

Run from the repo root on 208:
  cd /home/szw-bot1/bw_robo_sim
  MUJOCO_GL=egl PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -p no:cacheprovider \
      -rA /tmp/pnp_test_design/test_pnp_baseline_acceptance.py

Environment overrides (read-only use; nothing is written into the repo):
  PNP_REPO        repo root (default /home/szw-bot1/bw_robo_sim)
  PNP_DEMO_OUTPUT directory that holds demo output (result.json, trace.json, demo.gif).
                  If unset, the official demo is run into /tmp/pnp_test_design/demo_run.

The checks target problems a user can see directly: table alignment, objects on the
table, reset stability, home pose / reach, every demo phase, success criteria,
contact-only grasping, and visual coverage of the demo.
Only cameras that exist in the official scene are used (discovered at runtime).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import mujoco

REPO = Path(os.environ.get("PNP_REPO", "/home/szw-bot1/bw_robo_sim"))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from bw_robo_sim import make  # noqa: E402

OUT = Path("/tmp/pnp_test_design/results")
OUT.mkdir(parents=True, exist_ok=True)

PHASES = ["approach", "descend", "grasp", "lift", "transfer", "place", "hold", "release", "retreat", "settle"]

# Tolerances (metres / radians). Chosen to catch clearly visible problems.
TOL_ALIGN_DEG = 1.0        # table yaw / tilt vs world axes
TOL_CENTER_Y = 0.005       # table centre vs robot midline y=0
TOL_LEG_SYM = 0.005
MIN_EDGE_MARGIN = 0.03     # object footprint to nearest table edge
TOL_RESET_XY = 0.005       # cube drift after reset settle
TOL_RESET_Z = 0.003
LIFT_Z = 0.50              # env has_lifted threshold
SUCCESS_XY = 0.035         # env success tolerances (read from env semantics)
SUCCESS_Z = 0.012
MIN_PIXELS = 25            # object must occupy at least this many pixels


# ----------------------------------------------------------------------------- helpers
def _record(name, data):
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=2, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


@pytest.fixture(scope="module")
def env():
    e = make(render_mode="rgb_array", width=640, height=480)
    e.reset(seed=0)
    yield e
    e.close()


def world_geoms(m):
    return [i for i in range(m.ngeom) if m.geom_bodyid[i] == 0]


def table_geom(m):
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    assert gid >= 0, "scene has no geom named 'table'"
    return gid


def box_corners_world(m, d, gid):
    c = d.geom_xpos[gid]
    R = d.geom_xmat[gid].reshape(3, 3)
    s = m.geom_size[gid]
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                pts.append(c + R @ (s * np.array([sx, sy, sz])))
    return np.array(pts)


def table_info(m, d):
    gid = table_geom(m)
    assert m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX, "table is not a box geom"
    pts = box_corners_world(m, d, gid)
    return {
        "gid": gid,
        "center": d.geom_xpos[gid].copy(),
        "R": d.geom_xmat[gid].reshape(3, 3).copy(),
        "xmin": pts[:, 0].min(), "xmax": pts[:, 0].max(),
        "ymin": pts[:, 1].min(), "ymax": pts[:, 1].max(),
        "top": pts[:, 2].max(), "bottom": pts[:, 2].min(),
    }


def leg_geoms(m, d, t):
    legs = []
    for g in world_geoms(m):
        if g == t["gid"] or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        pts = box_corners_world(m, d, g) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else None
        top = pts[:, 2].max() if pts is not None else d.geom_xpos[g][2] + m.geom_rbound[g]
        bottom = pts[:, 2].min() if pts is not None else d.geom_xpos[g][2] - m.geom_rbound[g]
        if bottom < 0.05 and top > 0.15 and top <= t["bottom"] + 0.01:
            legs.append(g)
    return legs


def cube_half(m, env):
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    return m.geom_size[gid].copy(), gid


def plate_radius(m):
    return float(m.site_size[m.site("target").id][0])


def robot_geom_mask(m):
    mask = np.zeros(m.ngeom, dtype=bool)
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if b != 0 and m.body(b).name != "cube" and (m.geom_contype[g] or m.geom_conaffinity[g]):
            mask[g] = True
    return mask


def contacts_between(m, d, pred):
    out = []
    for c in d.contact[: d.ncon]:
        n1, n2 = m.geom(int(c.geom1)).name, m.geom(int(c.geom2)).name
        if pred(int(c.geom1), int(c.geom2)):
            out.append((n1, n2, float(c.dist)))
    return out


def geom_label(m, g):
    n = m.geom(g).name
    if n:
        return n
    return f"unnamed#{g}@{np.round(m.geom_pos[g], 3).tolist()}"


# ----------------------------------------------------------------------------- 1. table
def test_table_axis_aligned_and_centered(env):
    m, d = env.model, env.data
    t = table_info(m, d)
    R = t["R"]
    # yaw of table x axis in world xy plane; tilt of table z axis from world z
    yaw = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    # compare footprint with axis-aligned bounding box: rotated table => corners off bbox edges
    info = {"table_center": t["center"], "yaw_deg": yaw, "tilt_deg": tilt,
            "x_range": [t["xmin"], t["xmax"]], "y_range": [t["ymin"], t["ymax"]],
            "top_z": t["top"], "quat": m.geom_quat[t["gid"]]}
    _record("table_alignment", info)
    assert abs(yaw) <= TOL_ALIGN_DEG, f"table is rotated by yaw {yaw:.2f} deg (not axis aligned)"
    assert tilt <= TOL_ALIGN_DEG, f"table is tilted by {tilt:.2f} deg"
    assert abs(t["center"][1]) <= TOL_CENTER_Y, f"table centre y={t['center'][1]:.4f} is not on robot midline y=0"
    assert abs(t["ymax"] + t["ymin"]) <= 2 * TOL_CENTER_Y, "table y extent is not symmetric about y=0"


def test_table_legs_symmetric_and_supporting(env):
    m, d = env.model, env.data
    t = table_info(m, d)
    legs = leg_geoms(m, d, t)
    rows = []
    for g in legs:
        pts = box_corners_world(m, d, g)
        rows.append({"geom": geom_label(m, g), "center": d.geom_xpos[g].tolist(),
                     "x_range": [pts[:, 0].min(), pts[:, 0].max()],
                     "y_range": [pts[:, 1].min(), pts[:, 1].max()],
                     "top": pts[:, 2].max()})
    problems = []
    if len(legs) == 0:
        problems.append("no table legs found (table appears to float or legs missing)")
    centers = np.array([r["center"] for r in rows]) if rows else np.zeros((0, 3))
    # mirror symmetry about y=0
    for c in centers:
        mirror = c * np.array([1, -1, 1])
        if len(centers) == 0 or np.min(np.linalg.norm(centers - mirror, axis=1)) > TOL_LEG_SYM:
            problems.append(f"leg at {np.round(c, 3).tolist()} has no mirror leg across y=0")
    # mirror symmetry about table centre x (front/back)
    for c in centers:
        mirror = c.copy(); mirror[0] = 2 * t["center"][0] - c[0]
        if np.min(np.linalg.norm(centers - mirror, axis=1)) > TOL_LEG_SYM:
            problems.append(f"leg at {np.round(c, 3).tolist()} has no mirror leg across table centre x={t['center'][0]:.3f}")
    # each leg must be under the tabletop footprint and touch the underside
    for r in rows:
        xr, yr = r["x_range"], r["y_range"]
        inside = xr[0] >= t["xmin"] - 1e-3 and xr[1] <= t["xmax"] + 1e-3 and yr[0] >= t["ymin"] - 1e-3 and yr[1] <= t["ymax"] + 1e-3
        if not inside:
            overlap_x = min(xr[1], t["xmax"]) - max(xr[0], t["xmin"])
            problems.append(f"leg {r['geom']} is not under the tabletop: leg x {np.round(xr, 3).tolist()} vs table x [{t['xmin']:.3f}, {t['xmax']:.3f}] (x overlap {overlap_x:.3f} m)")
        gap = t["bottom"] - r["top"]
        if abs(gap) > 0.003:
            problems.append(f"leg {r['geom']} top z={r['top']:.3f} does not meet table underside z={t['bottom']:.3f} (gap {gap:.3f})")
    _record("table_legs", {"legs": rows, "problems": problems})
    assert not problems, "; ".join(problems)


# ----------------------------------------------------------------------------- 2. objects on table
def _footprint_margins(t, xmin, xmax, ymin, ymax):
    return {"-x": xmin - t["xmin"], "+x": t["xmax"] - xmax, "-y": ymin - t["ymin"], "+y": t["ymax"] - ymax}


def test_objects_fully_on_table_with_margin_and_no_overlap(env):
    m, d = env.model, env.data
    env.reset(seed=0)
    t = table_info(m, d)
    half, _ = cube_half(m, env)
    cube = np.array(env.config["cube_position"], dtype=float)
    cube_m = _footprint_margins(t, cube[0] - half[0], cube[0] + half[0], cube[1] - half[1], cube[1] + half[1])
    pr = plate_radius(m)
    plate = m.site_pos[m.site("target").id].copy()
    plate_m = _footprint_margins(t, plate[0] - pr, plate[0] + pr, plate[1] - pr, plate[1] + pr)
    # randomized resets move the cube by up to +-0.015 in x/y
    rnd = 0.015
    cube_rand_m = _footprint_margins(t, cube[0] - half[0] - rnd, cube[0] + half[0] + rnd, cube[1] - half[1] - rnd, cube[1] + half[1] + rnd)
    # overlap: distance between cube footprint and plate disc
    dx = max(abs(plate[0] - cube[0]) - half[0], 0.0)
    dy = max(abs(plate[1] - cube[1]) - half[1], 0.0)
    gap = float(np.hypot(dx, dy) - pr)
    dxr = max(abs(plate[0] - cube[0]) - half[0] - rnd, 0.0)
    dyr = max(abs(plate[1] - cube[1]) - half[1] - rnd, 0.0)
    gap_rand = float(np.hypot(dxr, dyr) - pr)
    info = {"cube_pos": cube, "cube_half": half, "cube_margins": cube_m, "cube_margins_randomized": cube_rand_m,
            "plate_center": plate, "plate_radius": pr, "plate_margins": plate_m,
            "cube_plate_gap": gap, "cube_plate_gap_randomized_worst": gap_rand,
            "cube_bottom_minus_table_top": cube[2] - half[2] - t["top"],
            "plate_site_z_minus_table_top": plate[2] - t["top"]}
    _record("objects_on_table", info)
    problems = []
    for name, mg in [("cube", cube_m), ("cube(randomized)", cube_rand_m), ("plate", plate_m)]:
        worst = min(mg.values())
        if worst < MIN_EDGE_MARGIN:
            problems.append(f"{name} margin to nearest table edge {worst:.3f} m < {MIN_EDGE_MARGIN} m ({ {k: round(v, 3) for k, v in mg.items()} })")
    if gap_rand < 0.01:
        problems.append(f"cube and plate footprints overlap or nearly touch (worst gap {gap_rand:.3f} m)")
    if abs(cube[2] - half[2] - t["top"]) > 0.005:
        problems.append(f"cube bottom is {cube[2] - half[2] - t['top']:.4f} m from table top (should rest on table)")
    if abs(plate[2] - t["top"]) > 0.005:
        problems.append(f"plate site z={plate[2]:.4f} is not on table top z={t['top']:.4f}")
    assert not problems, "; ".join(problems)


# ----------------------------------------------------------------------------- 3. reset stability
@pytest.mark.parametrize("seed,randomize", [(0, False), (7, False), (42, True), (1, True), (2, True)])
def test_reset_objects_stay_put(seed, randomize):
    e = make()
    try:
        obs, _ = e.reset(seed=seed, options={"randomize": randomize})
        m, d = e.model, e.data
        t = table_info(m, d)
        half, cube_gid = cube_half(m, e)
        p0 = d.xpos[e.cube_id].copy()
        q0 = d.qpos[e.cube_qadr + 3: e.cube_qadr + 7].copy()
        robot_mask = robot_geom_mask(m)
        robot_hits = []
        for _ in range(50):  # 2 s
            e.step(e.home)
            for c in d.contact[: d.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 == cube_gid and robot_mask[g2]) or (g2 == cube_gid and robot_mask[g1]):
                    robot_hits.append((geom_label(m, g1), geom_label(m, g2)))
        p1 = d.xpos[e.cube_id].copy()
        q1 = d.qpos[e.cube_qadr + 3: e.cube_qadr + 7].copy()
        tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * (q1[1] ** 2 + q1[2] ** 2), -1, 1))))
        drift_xy = float(np.linalg.norm(p1[:2] - p0[:2]))
        info = {"seed": seed, "randomize": randomize, "cube_at_reset": p0, "cube_after_2s": p1,
                "drift_xy": drift_xy, "dz": float(p1[2] - p0[2]), "tilt_deg": tilt,
                "cube_robot_contacts": sorted(set(robot_hits)), "quat0": q0}
        _record(f"reset_stability_{seed}_{int(randomize)}", info)
        problems = []
        if drift_xy > TOL_RESET_XY:
            problems.append(f"cube slid {drift_xy * 100:.2f} cm in xy after reset")
        if abs(p1[2] - p0[2]) > TOL_RESET_Z or p1[2] - half[2] < t["top"] - 0.005:
            problems.append(f"cube z changed {p0[2]:.4f} -> {p1[2]:.4f} (fell?)")
        if tilt > 3.0:
            problems.append(f"cube tilted {tilt:.1f} deg")
        if robot_hits:
            problems.append(f"cube touched robot at reset: {sorted(set(robot_hits))}")
        assert not problems, "; ".join(problems)
    finally:
        e.close()


# ----------------------------------------------------------------------------- 4. home pose / reach
def _ik_probe(e, pos):
    try:
        q = e.solve_ik(np.asarray(pos, dtype=float))
        return {"target": list(map(float, pos)), "ok": True}
    except RuntimeError as ex:
        msg = str(ex)
        res = None
        if "residual=" in msg:
            res = float(msg.split("residual=")[1])
        return {"target": list(map(float, pos)), "ok": False, "residual": res, "error": msg}


def test_home_pose_ready_for_grasp(env):
    e = env
    m, d = e.model, e.data
    e.reset(seed=0)
    t = table_info(m, d)
    half, _ = cube_half(m, e)
    cube = d.xpos[e.cube_id].copy()
    tcp0 = d.site_xpos[e.tcp_id].copy()
    robot_mask = robot_geom_mask(m)
    table_gid = t["gid"]
    legs = set(leg_geoms(m, d, t))

    def robot_table(dd):
        hits = []
        for c in dd.contact[: dd.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if (robot_mask[g1] and (g2 == table_gid or g2 in legs)) or (robot_mask[g2] and (g1 == table_gid or g1 in legs)):
                hits.append((geom_label(m, g1), geom_label(m, g2), round(float(c.dist), 5)))
        return hits

    hits_reset = robot_table(d)
    # lowest robot collision point above table region
    for _ in range(25):
        e.step(e.home)
    hits_settled = robot_table(d)
    tcp1 = d.site_xpos[e.tcp_id].copy()
    goal = e._obs()["desired_goal"].copy()
    hover = float(max(cube[2], goal[2]) + 0.12)
    approach = [cube[0], cube[1], hover]
    descend = [cube[0], cube[1], cube[2] + 0.025]
    probes = {
        "approach_above_cube": _ik_probe(e, approach),
        "descend_to_cube": _ik_probe(e, descend),
        "lift": _ik_probe(e, [cube[0], cube[1], hover]),
        "transfer_above_plate": _ik_probe(e, [goal[0], goal[1], hover]),
        "place_on_plate": _ik_probe(e, [goal[0], goal[1], goal[2] + 0.025]),
        "retreat": _ik_probe(e, [goal[0], goal[1], hover + 0.01]),
    }
    # lowest collision geom of left gripper at home
    grip_low = np.inf
    for g in range(m.ngeom):
        b = m.body(m.geom_bodyid[g]).name
        if b.startswith("A_left_Degree") and (m.geom_contype[g] or m.geom_conaffinity[g]):
            grip_low = min(grip_low, d.geom_xpos[g][2] - m.geom_rbound[g])
    info = {"home_C_joint": float(e.home[m.actuator("C_joint").id]),
            "tcp_at_reset": tcp0, "tcp_after_1s_hold": tcp1, "cube": cube,
            "tcp_to_cube_dist": float(np.linalg.norm(tcp0 - cube)),
            "left_gripper_lowest_collision_z_bound": grip_low, "table_top": t["top"],
            "robot_table_contacts_reset": hits_reset, "robot_table_contacts_settled": hits_settled,
            "ik": probes}
    _record("home_pose", info)
    problems = []
    if hits_reset or hits_settled:
        problems.append(f"robot penetrates table/legs at home: {hits_reset or hits_settled}")
    if grip_low < t["top"]:
        problems.append(f"left gripper reaches below table top at home (lowest {grip_low:.3f} < {t['top']:.3f})")
    for k, v in probes.items():
        if not v["ok"]:
            problems.append(f"IK cannot reach {k} {np.round(v['target'], 3).tolist()} (residual {v['residual']})")
    assert not problems, "; ".join(problems)


# ----------------------------------------------------------------------------- 5-7. demo rollout with instrumentation
def _instrumented_demo(seed=0, render=True, camera="overview"):
    """Reproduce bw_robo_sim.demo.run phase by phase, recording state and frames."""
    from PIL import Image
    e = make(render_mode="rgb_array" if render else None, width=640, height=480)
    rec = {"seed": seed, "phases": {}, "frames": [], "trace": [], "error": None, "eq_active_seen": False}
    try:
        obs, _ = e.reset(seed=seed)
        m, d = e.model, e.data
        cube0 = obs["achieved_goal"].copy(); goal = obs["desired_goal"].copy()
        rec["cube0"] = cube0; rec["goal"] = goal
        cmd = e.home.copy(); q = cmd[e.arm_act].copy()
        contacts = set(); max_z = 0.0
        cube_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube")
        pad_bodies = {m.body(i).name for i in range(m.nbody) if m.body(i).name in ("A_left_Degree8_link", "A_left_Degree9_link")}
        prev_cube = cube0.copy()
        max_jump = 0.0
        held_no_contact_steps = 0
        rel_cube_in_grip = []

        def grip_frame_rel():
            R = d.site_xmat[e.tcp_id].reshape(3, 3)
            return R.T @ (d.xpos[e.cube_id] - d.site_xpos[e.tcp_id])

        def cube_pad_contacts():
            n = 0
            for c in d.contact[: d.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                if cube_gid in (g1, g2):
                    other = g2 if g1 == cube_gid else g1
                    if m.body(m.geom_bodyid[other]).name in pad_bodies:
                        n += 1
            return n

        def move(pos, grip, steps, label):
            nonlocal cmd, q, max_z, prev_cube, max_jump, held_no_contact_steps
            ph = {"label": label, "target_pos": None if pos is None else list(map(float, pos)), "grip_cmd": grip,
                  "ik_ok": True, "steps_done": 0}
            rec["phases"][label] = ph
            if pos is not None:
                try:
                    q = e.solve_ik(pos, initial=q)
                except RuntimeError as ex:
                    ph["ik_ok"] = False; ph["ik_error"] = str(ex)
                    raise
            target = cmd.copy(); target[e.arm_act] = q; target[e.finger_act] = grip
            start = cmd.copy()
            z_start = float(d.xpos[e.cube_id][2])
            for k in range(steps):
                a = (k + 1) / steps; a = a * a * (3 - 2 * a)
                obs, _, _, _, info = e.step(start + (target - start) * a)
                max_z = max(max_z, float(obs["achieved_goal"][2]))
                contacts.update(info["cube_contacts"])
                if m.neq and hasattr(d, "eq_active") and not np.all(d.eq_active[: m.neq] == m.eq_active0[: m.neq]):
                    rec["eq_active_seen"] = True
                cube = obs["achieved_goal"].copy()
                jump = float(np.linalg.norm(cube - prev_cube)); max_jump = max(max_jump, jump)
                prev_cube = cube
                npad = cube_pad_contacts()
                if label in ("lift", "transfer") and cube[2] > cube0[2] + 0.03 and npad == 0:
                    held_no_contact_steps += 1
                if label in ("lift", "transfer"):
                    rel_cube_in_grip.append(grip_frame_rel())
                rec["trace"].append({"phase": label, "cube": cube.tolist(), "tcp": d.site_xpos[e.tcp_id].tolist(),
                                     "contacts": info["cube_contacts"], "pad_contacts": npad,
                                     "finger": float(d.qpos[e.qadr[e.finger_act]][0]),
                                     "is_success": info["is_success"], "has_lifted": info["has_lifted"]})
                ph["steps_done"] += 1
                if render and k % 4 == 0:
                    rec["frames"].append((label, e.render(camera=camera)))
            cmd = target
            tcp = d.site_xpos[e.tcp_id].copy()
            ph["tcp_end"] = tcp
            if pos is not None:
                ph["tcp_error"] = float(np.linalg.norm(tcp - np.asarray(pos)))
            ph["cube_end"] = d.xpos[e.cube_id].copy()
            ph["cube_z_start"] = z_start
            ph["finger_end"] = float(d.qpos[e.qadr[e.finger_act]][0])
            ph["pad_contacts_end"] = cube_pad_contacts()
            ph["contacts_end"] = info["cube_contacts"]

        hover = float(max(cube0[2], goal[2]) + 0.12)
        seq = [
            ([cube0[0], cube0[1], hover], 0, 45, "approach"),
            ([cube0[0], cube0[1], cube0[2] + 0.025], 0, 60, "descend"),
            (None, 0.041, 50, "grasp"),
            ([cube0[0], cube0[1], hover], 0.041, 70, "lift"),
            ([goal[0], goal[1], hover], 0.041, 90, "transfer"),
            ([goal[0], goal[1], goal[2] + 0.025], 0.041, 120, "place"),
            (None, 0.041, 40, "hold"),
            (None, 0, 45, "release"),
            ([goal[0], goal[1], hover + .01], 0, 60, "retreat"),
            (None, 0, 40, "settle"),
        ]
        try:
            for args in seq:
                move(*args)
        except RuntimeError as ex:
            rec["error"] = str(ex)
        info = e._info()
        rec["final_info"] = {k: info[k] for k in ("is_success", "has_lifted", "cube_contacts")}
        rec["max_cube_z"] = max_z
        rec["final_cube"] = d.xpos[e.cube_id].copy()
        rec["contacts_all"] = sorted(contacts)
        rec["max_cube_step_jump"] = max_jump
        rec["held_no_contact_steps"] = held_no_contact_steps
        if rel_cube_in_grip:
            arr = np.array(rel_cube_in_grip)
            rec["cube_rel_gripper_spread"] = float(np.max(np.linalg.norm(arr - arr[0], axis=1)))
        # welds / mocap
        rec["equality_types"] = [int(x) for x in m.eq_type]
        rec["nmocap"] = int(m.nmocap)
        # segmentation ids for visibility
        if render:
            rec["final_frame"] = e.render(camera=camera)
        rec["camera"] = camera
    finally:
        e.close()
    return rec


@pytest.fixture(scope="module")
def demo_rec():
    rec = _instrumented_demo(seed=0, render=True, camera="overview")
    summary = {k: v for k, v in rec.items() if k not in ("frames", "trace", "final_frame")}
    _record("instrumented_demo", summary)
    (OUT / "instrumented_trace.json").write_text(json.dumps(rec["trace"]) + "\n")
    if rec["frames"]:
        from PIL import Image
        imgs = [Image.fromarray(f) for _, f in rec["frames"]]
        imgs[0].save(OUT / "instrumented_demo.gif", save_all=True, append_images=imgs[1:], duration=160, loop=0)
    return rec


def test_demo_all_phases_complete(demo_rec):
    rec = demo_rec
    cube0 = np.asarray(rec["cube0"]); goal = np.asarray(rec["goal"])
    problems = []
    status = {}
    for p in PHASES:
        ph = rec["phases"].get(p)
        if ph is None:
            status[p] = "NOT REACHED"; problems.append(f"{p}: not reached (demo aborted earlier: {rec['error']})")
            continue
        if not ph["ik_ok"]:
            status[p] = "IK FAILED"; problems.append(f"{p}: {ph['ik_error']}")
            continue
        errs = []
        if p not in ("place",) and ph.get("tcp_error") is not None and ph["tcp_error"] > 0.015:
            errs.append(f"TCP {ph['tcp_error'] * 100:.1f} cm from target")
        cube_end = np.asarray(ph["cube_end"])
        if p == "descend" and np.linalg.norm(np.asarray(ph["tcp_end"]) - cube0) > 0.03:
            errs.append("gripper not at cube after descend")
        if p == "grasp" and ph["pad_contacts_end"] < 2:
            errs.append(f"grasp ended with {ph['pad_contacts_end']} cube-finger contacts (need both fingers)")
        if p == "lift" and cube_end[2] < cube0[2] + 0.05:
            errs.append(f"cube not lifted (z {cube_end[2]:.3f}, start {cube0[2]:.3f})")
        if p == "transfer" and (np.linalg.norm(cube_end[:2] - goal[:2]) > SUCCESS_XY or cube_end[2] < LIFT_Z - 0.02):
            errs.append(f"cube not carried above plate (cube {np.round(cube_end, 3).tolist()})")
        if p == "place" and (np.linalg.norm(cube_end[:2] - goal[:2]) > SUCCESS_XY or abs(cube_end[2] - goal[2]) > 0.02):
            errs.append(f"cube not placed on plate (cube {np.round(cube_end, 3).tolist()}, goal {np.round(goal, 3).tolist()})")
        if p == "place" and ph.get("tcp_error") is not None and ph["tcp_error"] > 0.02:
            errs.append(f"TCP {ph['tcp_error'] * 100:.1f} cm from place target")
        if p == "hold" and (np.linalg.norm(cube_end[:2] - goal[:2]) > SUCCESS_XY or abs(cube_end[2] - goal[2]) > 0.02):
            errs.append(f"cube not settled on plate during hold (cube {np.round(cube_end, 3).tolist()}, goal {np.round(goal, 3).tolist()})")
        if p == "release" and (ph["finger_end"] > 0.012 or ph["pad_contacts_end"] > 0):
            errs.append(f"gripper not released (finger {ph['finger_end']:.4f}, pad contacts {ph['pad_contacts_end']})")
        if p == "retreat" and np.asarray(ph["tcp_end"])[2] < goal[2] + 0.06:
            errs.append("gripper did not retreat upward")
        if p == "settle":
            if np.linalg.norm(cube_end[:2] - goal[:2]) > SUCCESS_XY or abs(cube_end[2] - goal[2]) > SUCCESS_Z:
                errs.append(f"cube not stable on plate at end (cube {np.round(cube_end, 3).tolist()})")
        status[p] = "OK" if not errs else "FAILED: " + "; ".join(errs)
        problems += [f"{p}: {x}" for x in errs]
    if not (rec["final_info"]["is_success"] and rec["final_info"]["has_lifted"]):
        problems.append(f"final result not successful: {rec['final_info']}")
    _record("demo_phase_status", {"status": status, "problems": problems})
    assert not problems, " | ".join(problems)


def test_grasp_is_contact_only(demo_rec):
    rec = demo_rec
    m_eq = rec["equality_types"]
    problems = []
    # eq types: 0 connect, 1 weld, 2 joint, 3 tendon
    if any(t in (0, 1) for t in m_eq):
        problems.append(f"scene has weld/connect equality constraints: {m_eq}")
    if rec["nmocap"] > 0:
        problems.append(f"scene has {rec['nmocap']} mocap bodies")
    if rec["eq_active_seen"]:
        problems.append("equality constraint activation changed during demo")
    if rec["max_cube_step_jump"] > 0.03:
        problems.append(f"cube jumped {rec['max_cube_step_jump'] * 100:.1f} cm within one control step (teleport?)")
    reached_lift = "lift" in rec["phases"] and rec["phases"]["lift"]["steps_done"] > 0
    if not reached_lift:
        problems.append("lift phase never ran, so contact-only grasping cannot be confirmed")
    elif rec["held_no_contact_steps"] > 0:
        problems.append(f"cube was airborne for {rec['held_no_contact_steps']} steps without finger contact")
    _record("grasp_contact_only", {"problems": problems, "max_jump": rec["max_cube_step_jump"],
                                   "held_no_contact_steps": rec["held_no_contact_steps"],
                                   "cube_rel_gripper_spread": rec.get("cube_rel_gripper_spread")})
    assert not problems, "; ".join(problems)


# ----------------------------------------------------------------------------- 6. success criteria
def _set_cube(e, pos, vel=None):
    d = e.data
    d.qpos[e.cube_qadr: e.cube_qadr + 3] = pos
    d.qpos[e.cube_qadr + 3: e.cube_qadr + 7] = [1, 0, 0, 0]
    dof = e.model.joint("cube_free").dofadr[0]
    d.qvel[dof: dof + 6] = 0 if vel is None else vel
    mujoco.mj_forward(e.model, d)


def _set_finger(e, v):
    e.data.qpos[e.qadr[e.finger_act]] = v
    mujoco.mj_forward(e.model, e.data)


def test_success_requires_lift_goal_release_and_stability():
    e = make()
    results = {}
    try:
        goal = None
        # (a) cube resting at goal, never lifted, released, still -> must NOT be success for the task
        e.reset(seed=0); goal = e._obs()["desired_goal"].copy()
        _set_cube(e, goal); _set_finger(e, 0.0)
        info = e._info()
        results["at_goal_never_lifted"] = {"is_success": info["is_success"], "has_lifted": info["has_lifted"]}
        # (b) lifted then at goal, released, still -> success
        e.reset(seed=0)
        _set_cube(e, [goal[0], goal[1], 0.55]); e._info()
        _set_cube(e, goal); _set_finger(e, 0.0)
        info = e._info()
        results["lifted_then_at_goal_released"] = {"is_success": info["is_success"], "has_lifted": info["has_lifted"]}
        # (c) lifted, at goal, but gripper still closed (holding) -> not success
        e.reset(seed=0)
        _set_cube(e, [goal[0], goal[1], 0.55]); e._info()
        _set_cube(e, goal); _set_finger(e, 0.03)
        info = e._info()
        results["at_goal_still_grasped"] = {"is_success": info["is_success"], "has_lifted": info["has_lifted"]}
        # (d) lifted, at goal, released, but moving -> not success
        e.reset(seed=0)
        _set_cube(e, [goal[0], goal[1], 0.55]); e._info()
        _set_cube(e, goal, vel=[0.3, 0, 0, 0, 0, 0]); _set_finger(e, 0.0)
        info = e._info()
        results["at_goal_moving"] = {"is_success": info["is_success"], "has_lifted": info["has_lifted"]}
        # (e) lifted, released, but 6 cm away from goal -> not success
        e.reset(seed=0)
        _set_cube(e, [goal[0], goal[1], 0.55]); e._info()
        _set_cube(e, [goal[0] + 0.06, goal[1], goal[2]]); _set_finger(e, 0.0)
        info = e._info()
        results["lifted_but_off_goal"] = {"is_success": info["is_success"], "has_lifted": info["has_lifted"]}
        # (f) lifted, released, on goal xy but hovering 5 cm above -> not success
        e.reset(seed=0)
        _set_cube(e, [goal[0], goal[1], 0.55]); e._info()
        _set_cube(e, [goal[0], goal[1], goal[2] + 0.05]); _set_finger(e, 0.0)
        info = e._info()
        results["lifted_but_above_goal"] = {"is_success": info["is_success"], "has_lifted": info["has_lifted"]}
        # (g) lifted flag must reset on reset
        e.reset(seed=0)
        results["after_reset_has_lifted"] = e._info()["has_lifted"]
    finally:
        e.close()
    _record("success_criteria", results)
    problems = []
    a = results["at_goal_never_lifted"]
    if a["is_success"] and not a["has_lifted"]:
        problems.append("env is_success is True for a cube sitting at the goal that was never lifted (terminated=is_success, so the episode ends as success without any pick)")
    b = results["lifted_then_at_goal_released"]
    if not (b["is_success"] and b["has_lifted"]):
        problems.append(f"lifted + at goal + released + still is not reported as success: {b}")
    for k in ("at_goal_still_grasped", "at_goal_moving", "lifted_but_off_goal", "lifted_but_above_goal"):
        if results[k]["is_success"]:
            problems.append(f"{k}: is_success True but should be False")
    if results["after_reset_has_lifted"]:
        problems.append("has_lifted not cleared by reset")
    assert not problems, "; ".join(problems)


def test_demo_reported_success_matches_trace(official_demo):
    """The official demo's success flag must agree with what actually happened in its trace."""
    out = Path(official_demo["dir"])
    rj, tj = out / "result.json", out / "trace.json"
    if not rj.exists():
        pytest.fail(f"official demo produced no result.json in {out} (demo crashed before finishing)")
    res = json.loads(rj.read_text())
    trace = json.loads(tj.read_text()) if tj.exists() else []
    phases = [t["phase"] for t in trace]
    max_z = max((t["cube"][2] for t in trace), default=0.0)
    final = np.array(trace[-1]["cube"]) if trace else None
    goal = np.array(res["goal"])
    info = {"result": res, "phases_in_trace": sorted(set(phases), key=phases.index), "trace_max_cube_z": max_z,
            "trace_final_cube": final}
    _record("demo_result_consistency", info)
    problems = []
    missing = [p for p in PHASES if p not in phases]
    if missing:
        problems.append(f"trace misses phases {missing}")
    if res["success"]:
        if max_z <= LIFT_Z:
            problems.append("demo reports success but cube never rose above lift height")
        if final is not None and (np.linalg.norm(final[:2] - goal[:2]) > SUCCESS_XY or abs(final[2] - goal[2]) > SUCCESS_Z):
            problems.append("demo reports success but final cube is not at goal")
    assert not problems, "; ".join(problems)


# ----------------------------------------------------------------------------- 8. visual coverage
def _demo_output_dir():
    p = os.environ.get("PNP_DEMO_OUTPUT")
    if p:
        return Path(p)
    return OUT / "official_demo"


@pytest.fixture(scope="module")
def official_demo():
    import subprocess
    out = _demo_output_dir()
    if not os.environ.get("PNP_DEMO_OUTPUT"):
        out.mkdir(parents=True, exist_ok=True)
        envp = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
        proc = subprocess.run([sys.executable, "-m", "bw_robo_sim.demo", "--seed", "0", "--output", str(out)],
                              cwd=str(REPO), env=envp, capture_output=True, text=True, timeout=900)
        (out / "stdout.txt").write_text(proc.stdout)
        (out / "stderr.txt").write_text(proc.stderr)
        rc = proc.returncode
    else:
        rc = None
    return {"dir": out, "returncode": rc}


def _seg_renderer(m, w, h):
    r = mujoco.Renderer(m, height=h, width=w)
    r.enable_segmentation_rendering()
    return r


def _ids(m, kind, pred):
    n = {"geom": m.ngeom, "site": m.nsite}[kind]
    obj = m.geom if kind == "geom" else m.site
    return {i for i in range(n) if pred(obj(i).name or "", m)}


def test_demo_visual_covers_all_phases(demo_rec, official_demo):
    """Frames of the demo must include every phase, and cube, plate and gripper must be visible."""
    from PIL import Image
    rec = demo_rec
    problems = []
    out = official_demo["dir"]
    gif = out / "demo.gif"
    official = {"dir": str(out), "returncode": official_demo["returncode"], "gif_exists": gif.exists(),
                "files": sorted(p.name for p in out.iterdir()) if out.exists() else []}
    if not gif.exists():
        problems.append(f"official demo produced no demo.gif in {out}")
    else:
        im = Image.open(gif)
        official["gif_frames"] = getattr(im, "n_frames", 1)
        official["gif_size"] = im.size
    phases_seen = sorted({lab for lab, _ in rec["frames"]}, key=lambda x: PHASES.index(x))
    missing = [p for p in PHASES if p not in phases_seen]
    if missing:
        problems.append(f"rendered demo frames miss phases {missing}")

    # visibility via segmentation on the instrumented frames (one representative frame per phase)
    e = make(render_mode="rgb_array", width=640, height=480)
    try:
        m = e.model
        e.reset(seed=0)
        cam = rec["camera"]
        cube_ids = _ids(m, "geom", lambda n, m: n == "cube")
        plate_ids = _ids(m, "site", lambda n, m: n == "target")
        grip_ids = _ids(m, "geom", lambda n, m: n.startswith(("left_pad", "A_left_Degree8", "A_left_Degree9")) or
                        m.body(m.geom_bodyid[m.geom(n).id]).name in ("A_left_Degree8_link", "A_left_Degree9_link") if n else False)
        # replay instrumented demo states is not stored; instead re-run quickly without rendering? Use stored frames' colours instead.
    finally:
        e.close()

    vis = _visibility_by_replay(cam)
    for p in PHASES:
        v = vis.get(p)
        if v is None:
            problems.append(f"{p}: no frame to check visibility")
            continue
        for obj in ("cube", "plate", "gripper"):
            if v[obj] < MIN_PIXELS:
                problems.append(f"{p}: {obj} visible pixels={v[obj]} (<{MIN_PIXELS}) in {cam} view")
    _record("visual_coverage", {"official": official, "phases_seen": phases_seen, "visibility": vis, "problems": problems})
    assert not problems, " | ".join(problems)


def _visibility_by_replay(cam):
    """Replay the demo deterministically and count segmentation pixels for cube, plate site and left gripper."""
    e = make()
    vis = {}
    r = None
    try:
        m, d = e.model, e.data
        r = _seg_renderer(m, 640, 480)
        obs, _ = e.reset(seed=0)
        cube0 = obs["achieved_goal"].copy(); goal = obs["desired_goal"].copy()
        cmd = e.home.copy(); q = cmd[e.arm_act].copy()
        cube_ids = {m.geom("cube").id}
        plate_ids = {m.site("target").id}
        grip_bodies = {"A_left_Degree8_link", "A_left_Degree9_link"}
        grip_ids = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in grip_bodies and m.geom_group[g] != 3}
        opt = mujoco.MjvOption(); opt.geomgroup[3] = 0

        def count(label):
            r.update_scene(d, camera=cam, scene_option=opt)
            seg = r.render()
            objid, objtype = seg[..., 0], seg[..., 1]
            is_geom = objtype == int(mujoco.mjtObj.mjOBJ_GEOM)
            is_site = objtype == int(mujoco.mjtObj.mjOBJ_SITE)
            vis[label] = {
                "cube": int(np.sum(is_geom & np.isin(objid, list(cube_ids)))),
                "plate": int(np.sum(is_site & np.isin(objid, list(plate_ids)))),
                "gripper": int(np.sum(is_geom & np.isin(objid, list(grip_ids)))),
            }
            from PIL import Image
            e2 = e
            rgb_opt = opt
            rr = mujoco.Renderer(m, height=480, width=640)
            rr.update_scene(d, camera=cam, scene_option=rgb_opt)
            Image.fromarray(rr.render()).save(OUT / f"phase_{PHASES.index(label)}_{label}.png")
            rr.close()

        hover = float(max(cube0[2], goal[2]) + 0.12)
        seq = [
            ([cube0[0], cube0[1], hover], 0, 45, "approach"),
            ([cube0[0], cube0[1], cube0[2]], 0, 60, "descend"),
            (None, 0.041, 50, "grasp"),
            ([cube0[0], cube0[1], hover], 0.041, 70, "lift"),
            ([goal[0], goal[1], hover], 0.041, 90, "transfer"),
            ([goal[0], goal[1], goal[2] + .004], 0.041, 80, "place"),
            (None, 0.041, 80, "hold"),
            (None, 0, 45, "release"),
            ([goal[0], goal[1], hover + .01], 0, 60, "retreat"),
            (None, 0, 40, "settle"),
        ]
        count_initial = True
        try:
            for pos, grip, steps, label in seq:
                if pos is not None:
                    q = e.solve_ik(pos, initial=q)
                target = cmd.copy(); target[e.arm_act] = q; target[e.finger_act] = grip
                start = cmd.copy()
                for k in range(steps):
                    a = (k + 1) / steps; a = a * a * (3 - 2 * a)
                    e.step(start + (target - start) * a)
                cmd = target
                count(label)
        except RuntimeError:
            pass
    finally:
        if r is not None:
            r.close()
        e.close()
    return vis


def test_reset_view_shows_table_cube_plate(env):
    """Static sanity: at reset the overview/front cameras show cube and plate (sites included)."""
    e = env
    m, d = e.model, e.data
    e.reset(seed=0)
    cams = [m.camera(i).name for i in range(m.ncam) if m.camera(i).name in ("overview", "front")]
    r = _seg_renderer(m, 640, 480)
    res = {}
    try:
        for cam in cams:
            opt = mujoco.MjvOption(); opt.geomgroup[3] = 0
            r.update_scene(d, camera=cam, scene_option=opt)
            seg = r.render()
            objid, objtype = seg[..., 0], seg[..., 1]
            is_geom = objtype == int(mujoco.mjtObj.mjOBJ_GEOM)
            is_site = objtype == int(mujoco.mjtObj.mjOBJ_SITE)
            grip_bodies = {"A_left_Degree8_link", "A_left_Degree9_link"}
            grip_ids = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in grip_bodies and m.geom_group[g] != 3]
            res[cam] = {"cube": int(np.sum(is_geom & (objid == m.geom("cube").id))),
                        "plate": int(np.sum(is_site & (objid == m.site("target").id))),
                        "table": int(np.sum(is_geom & (objid == m.geom("table").id))),
                        "gripper": int(np.sum(is_geom & np.isin(objid, grip_ids)))}
    finally:
        r.close()
    _record("reset_view_visibility", res)
    problems = []
    for cam, v in res.items():
        for obj, n in v.items():
            if n < MIN_PIXELS:
                problems.append(f"{cam}: {obj} visible pixels={n}")
    assert cams, "no overview/front camera in scene"
    assert not problems, "; ".join(problems)
