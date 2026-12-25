"""Fast layout/home checks for the pick-and-place baseline."""
import json
from pathlib import Path
import numpy as np
import mujoco
import pytest
from bw_robo_sim import make

ROOT = Path(__file__).resolve().parents[1]
TASK = json.loads((ROOT / 'products/std_wholebody/mujoco/pick_and_place/task.json').read_text())

def test_table_centered_axis_aligned():
    env = make()
    try:
        env.reset(seed=0)
        gid = env.model.geom('table').id
        pos = env.data.geom_xpos[gid]
        R = env.data.geom_xmat[gid].reshape(3, 3)
        assert abs(pos[1]) < 5e-3
        # columns nearly world axes
        assert abs(abs(R[0, 0]) - 1) < 1e-3 or abs(abs(R[1, 0]) - 1) < 1e-3
        assert abs(R[2, 2]) > 0.999
    finally:
        env.close()

def test_objects_on_table_with_margin():
    env = make()
    try:
        obs, _ = env.reset(seed=0)
        gid = env.model.geom('table').id
        c = env.data.geom_xpos[gid]
        s = env.model.geom_size[gid]
        xmin, xmax = c[0] - s[0], c[0] + s[0]
        ymin, ymax = c[1] - s[1], c[1] + s[1]
        top = c[2] + s[2]
        cube = obs['achieved_goal']
        target = env.model.site_pos[env.target_id]
        plate_r = float(env.model.site_size[env.target_id][0])
        cube_h = 0.02
        for name, xy, rad in [('cube', cube[:2], cube_h), ('target', target[:2], plate_r)]:
            assert xy[0] - rad >= xmin + 0.05, name
            assert xy[0] + rad <= xmax - 0.05, name
            assert xy[1] - rad >= ymin + 0.05, name
            assert xy[1] + rad <= ymax - 0.05, name
            assert min(xy[0]-xmin, xmax-xy[0], xy[1]-ymin, ymax-xy[1]) >= 0.12, name
        assert abs(cube[2] - (top + cube_h)) < 0.005
        # no overlap of footprints
        assert np.linalg.norm(cube[:2] - target[:2]) > plate_r + cube_h + 0.02
    finally:
        env.close()

def test_home_reaches_cube_and_goal():
    env = make(dynamics_profile='baseline')
    try:
        obs, _ = env.reset(seed=0)
        cube = obs['achieved_goal']
        goal = obs['desired_goal']
        hover = float(max(cube[2], goal[2]) + 0.12)
        q = env.home[env.arm_act].copy()
        for pos in ([cube[0], cube[1], hover], [cube[0], cube[1], cube[2]], [goal[0], goal[1], hover], [goal[0], goal[1], goal[2] + 0.004]):
            q = env.solve_ik(pos, initial=q)
        c = float(env.home[env.model.actuator('C_joint').id])
        lo, hi = map(float, env.ranges[env.model.actuator('C_joint').id])
        assert lo + 0.01 < c < hi - 0.01
        # head pitch about +40 deg
        h = float(env.home[env.model.actuator('H_Degree3_joint').id])
        assert abs(h - np.deg2rad(40)) < 1e-3
    finally:
        env.close()

def test_reset_cube_stable():
    env = make(dynamics_profile='baseline')
    try:
        obs, _ = env.reset(seed=0)
        p0 = obs['achieved_goal'].copy()
        for _ in range(50):
            env.step(env.home)
        p1 = env._obs()['achieved_goal']
        assert np.linalg.norm(p1[:2] - p0[:2]) < 5e-3
        assert abs(p1[2] - p0[2]) < 3e-3
    finally:
        env.close()
