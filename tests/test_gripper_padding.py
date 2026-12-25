import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
from bw_robo_sim import make

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'products/std_wholebody/assets/robot'

def test_conformal_geometry_and_asset_integrity():
    metadata = json.loads((ASSET / 'gripper_padding.json').read_text())
    assert len(metadata['pads']) == 4
    for pad in metadata['pads'].values():
        folder = ASSET / 'meshes' / 'padding'
        source = ASSET / 'meshes' / pad['source_mesh']
        assert hashlib.sha256(source.read_bytes()).hexdigest() == pad['source_sha256']
        for filename, digest in pad['derived_sha256'].items():
            assert hashlib.sha256((folder / filename).read_bytes()).hexdigest() == digest
        z = np.load(folder / pad['construction_certificate'])
        base, offset, faces = z['base_vertices'], z['offset_vertices'], z['faces']
        np.testing.assert_allclose(base[faces], z['source_triangles'], atol=1e-7)
        thickness = np.einsum('fvc,fc->fv', (offset-base)[faces], z['normals'])
        np.testing.assert_allclose(thickness, .004, atol=2e-6, rtol=0)
        # Closed visual shell, including the boundary side walls.
        triangles = [list(map(lambda v: int(v.split('/')[0]), line.split()[1:]))
                     for line in (folder / pad['visual_mesh']).read_text().splitlines()
                     if line.startswith('f ')]
        edges = Counter(tuple(sorted((f[i], f[(i+1)%3]))) for f in triangles for i in range(3))
        assert set(edges.values()) == {2}
        assert len(pad['collision_meshes']) == len(faces)


def test_both_empty_grippers_stop_at_padded_gap():
    env = make()
    try:
        env.reset()
        action = env.home.copy()
        # v1: Degree9 mimics Degree8, so only master finger actuators exist.
        for side in ['left', 'right']:
            act = env.model.actuator(f'A_{side}_Degree8_joint').id
            action[act] = env.ranges[act, 1]
        peak = np.zeros(2)
        for _ in range(60 * env.frame_skip):
            env._physics_step(action)
            peak = np.maximum(peak, env.data.ten_length)
        limits = env.model.tendon_range[:, 1]
        assert np.all(peak <= limits + .0001)
        assert np.all(np.abs(env.data.ten_length - limits) < .0001)
        assert np.all(np.isfinite(env.data.qpos))
        # Mimic coupling: slave tracks master.
        for side, mult in [('left', 1.0), ('right', -1.0)]:
            q8 = env.data.qpos[env.model.joint(f'A_{side}_Degree8_joint').qposadr[0]]
            q9 = env.data.qpos[env.model.joint(f'A_{side}_Degree9_joint').qposadr[0]]
            assert abs(q9 - mult * q8) < 1e-3
    finally:
        env.close()
