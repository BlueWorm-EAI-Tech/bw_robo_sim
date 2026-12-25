"""Rebuild the standalone MuJoCo model from a standard / v1 wholebody URDF."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
import numpy as np
import sys
from gripper_padding import build_pad

ROOT = Path(__file__).resolve().parents[1]
PRODUCT = ROOT / 'products/std_wholebody'
sys.path.insert(0, str(ROOT / 'src'))
from bw_robo_sim.wrist_cameras import load_config, camera_xml

PACKAGE_PREFIXES = (
    'package://bw_std_description/',
)


def numbers(s):
    return np.fromstring(s, sep=' ')


def fmt(v):
    return ' '.join(f'{x:.12g}' for x in v)


def rotation(rpy):
    r, p, y = numbers(rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def pose(element):
    import mujoco
    if element is None:
        return {'pos': '0 0 0', 'quat': '1 0 0 0'}
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, rotation(element.get('rpy', '0 0 0')).ravel())
    return {'pos': element.get('xyz', '0 0 0'), 'quat': fmt(q)}


def recorded_source(source: Path) -> str:
    """Record a source identity without a machine-specific absolute path."""
    resolved = source.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return resolved.name


def resolve_urdf(source: Path) -> Path:
    for rel in ('urdf/std_v1.urdf', 'urdf/standard.urdf'):
        path = source / rel
        if path.exists():
            return path
    raise FileNotFoundError(f'No standard/std_v1 URDF under {source}/urdf')


def mesh_relpath(filename: str) -> str:
    for prefix in PACKAGE_PREFIXES:
        if filename.startswith(prefix):
            return filename[len(prefix):]
    raise ValueError(f'Unsupported mesh package path: {filename}')


def stl_triangle_count(data: bytes) -> int:
    if len(data) < 84:
        return 0
    return int.from_bytes(data[80:84], 'little')


def stl_to_obj(stl_path: Path, obj_path: Path) -> None:
    """Lossless triangle dump to OBJ so MuJoCo can load meshes over the 200k STL face cap."""
    data = stl_path.read_bytes()
    n = stl_triangle_count(data)
    dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attr', '<u2')])
    triangles = np.frombuffer(data, dtype=dtype, offset=84, count=n)['vertices'].reshape(-1, 3)
    vertices, inverse = np.unique(triangles, axis=0, return_inverse=True)
    with obj_path.open('w') as f:
        np.savetxt(f, vertices, fmt='v %.9g %.9g %.9g')
        np.savetxt(f, inverse.reshape(-1, 3) + 1, fmt='f %d %d %d')


def joint_axis(joint) -> np.ndarray:
    axis = numbers(joint.find('axis').get('xyz'))
    return axis / np.linalg.norm(axis)


def mimic_spec(joint):
    mimic = joint.find('mimic')
    if mimic is None:
        return None
    return {
        'joint': mimic.get('joint'),
        'multiplier': float(mimic.get('multiplier', '1')),
        'offset': float(mimic.get('offset', '0')),
    }


def build_finger_pad(meshes: Path, urdf, side: str, degree: int):
    """Build a conformal pad; flip inward if the joint-axis contact patch cannot offset."""
    link_name = f'A_{side}_Degree{degree}_link'
    visual = urdf.find(f"link[@name='{link_name}']/visual")
    origin = visual.find('origin')
    joint = urdf.find(f"joint[@name='A_{side}_Degree{degree}_joint']")
    name = f'{side}_pad_{degree}'
    R = rotation(origin.get('rpy', '0 0 0'))
    t = numbers(origin.get('xyz', '0 0 0'))
    axis = joint_axis(joint)
    source = meshes / f'{link_name}.STL'
    errors = []
    for inward, label in ((axis, 'joint_axis'), (-axis, 'flipped_axis')):
        try:
            pad = build_pad(source, R, t, inward, meshes / 'padding', name, thickness=.004)
            pad['inward_selection'] = label
            return pad
        except ValueError as exc:
            errors.append(f'{label}: {exc}')
    raise ValueError(f'Pad build failed for {link_name}: ' + ' | '.join(errors))


def build(source, convex_collision=None):
    import mujoco
    source = Path(source)
    dest = PRODUCT / 'assets/robot'
    meshes = dest / 'meshes'
    meshes.mkdir(parents=True, exist_ok=True)
    urdf_path = resolve_urdf(source)
    shutil.copy2(urdf_path, dest / 'standard.urdf')
    urdf = ET.parse(urdf_path).getroot()
    manifest = {
        'source': recorded_source(source),
        'urdf': recorded_source(source) + '/' + str(urdf_path.relative_to(source)),
        'files': {},
    }
    mesh_files = {}
    for mesh in urdf.findall('.//mesh'):
        rel = mesh_relpath(mesh.get('filename'))
        src = source / rel
        if not src.exists():
            raise FileNotFoundError(src)
        target = meshes / src.name
        changed = (
            not target.exists()
            or hashlib.sha256(src.read_bytes()).digest() != hashlib.sha256(target.read_bytes()).digest()
        )
        if changed:
            shutil.copy2(src, target)
        manifest['files'][str(target.relative_to(PRODUCT))] = hashlib.sha256(target.read_bytes()).hexdigest()
        # MuJoCo's STL reader caps triangle count at 200000; lossless OBJ has no such cap.
        data = target.read_bytes()
        n = stl_triangle_count(data)
        if n > 200000:
            converted = target.with_suffix('.obj')
            if changed or not converted.exists():
                stl_to_obj(target, converted)
            target = converted
            manifest['files'][str(target.relative_to(PRODUCT))] = hashlib.sha256(target.read_bytes()).hexdigest()
        mesh_files[src.name] = target.name
    manifest['files']['assets/robot/standard.urdf'] = hashlib.sha256(urdf_path.read_bytes()).hexdigest()
    (dest / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')

    # CoACD convex collision parts. Use an explicit export directory when given;
    # otherwise reuse the convex meshes already stored in this repository.
    convex_dir = meshes / 'convex'
    convex_dir.mkdir(exist_ok=True)
    convex_parts = {}  # link mesh stem -> list of asset names
    if convex_collision is None:
        for dst in sorted(convex_dir.glob('*_convex_*.obj')):
            stem = dst.name.split('_convex_')[0]
            convex_parts.setdefault(stem, []).append(dst.stem)
            manifest['files'][str(dst.relative_to(PRODUCT))] = hashlib.sha256(dst.read_bytes()).hexdigest()
        if len(convex_parts) < 25:
            raise RuntimeError(
                'Convex collision meshes are incomplete in the repository. '
                'Pass --convex-collision with the decomposition export directory.'
            )
    else:
        convex_collision = Path(convex_collision)
        report_path = convex_collision / 'decomposition_report.json'
        if report_path.exists():
            decomp_report = json.loads(report_path.read_text())
        else:
            decomp_report = {}
            for meta in sorted(convex_collision.glob('*/meta.json')):
                info = json.loads(meta.read_text())
                decomp_report[info['stem']] = info
        if len(decomp_report) < 25:
            raise RuntimeError(f'Convex decomposition incomplete: {len(decomp_report)}/25 links in {convex_collision}')
        for stem, info in decomp_report.items():
            names = []
            for part in info['parts']:
                src = convex_collision / stem / part['file']
                dst = convex_dir / part['file']
                if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                    shutil.copy2(src, dst)
                names.append(Path(part['file']).stem)
                manifest['files'][str(dst.relative_to(PRODUCT))] = hashlib.sha256(dst.read_bytes()).hexdigest()
            convex_parts[stem] = names
    (dest / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')

    cameras = load_config()
    pads = {}
    for side in ['left', 'right']:
        for degree in [8, 9]:
            link_name = f'A_{side}_Degree{degree}_link'
            pads[link_name] = build_finger_pad(meshes, urdf, side, degree)

    closing_limits = {}
    for side in ['left', 'right']:
        joint8 = urdf.find(f"joint[@name='A_{side}_Degree8_joint']")
        joint9 = urdf.find(f"joint[@name='A_{side}_Degree9_joint']")
        axis = joint_axis(joint8)
        pad8 = pads[f'A_{side}_Degree8_link']
        pad9 = pads[f'A_{side}_Degree9_link']
        v8 = np.load(meshes / 'padding' / pad8['construction_certificate'])['offset_vertices']
        v9 = np.load(meshes / 'padding' / pad9['construction_certificate'])['offset_vertices']
        v8 = v8 + numbers(joint8.find('origin').get('xyz'))
        v9 = v9 + numbers(joint9.find('origin').get('xyz'))
        # Gap along the master (Degree8) closing axis between opposing pad surfaces.
        closing_limits[side] = float(np.min(v9 @ axis) - np.max(v8 @ axis))
        if closing_limits[side] <= 0:
            # Right-hand geometry can flip the projected order; take absolute gap.
            closing_limits[side] = float(abs(np.min(v9 @ axis) - np.max(v8 @ axis)))

    (dest / 'gripper_padding.json').write_text(json.dumps({
        'schema_version': 1,
        'pads': pads,
        'coverage': 'largest connected inner CAD contact surface on all four fingers',
        'opposing_pad_contacts_enabled': False,
        'unmeasured_material_parameters_retained': True,
        'sum_finger_travel_limit_m': closing_limits,
        'closure_safety_margin_m': 0,
        'symmetric_actuator_travel_limit_m': {s: v / 2 for s, v in closing_limits.items()},
        'closure_stop_status': 'numerical geometric stop, not measured pad compression; gripper servo damping increased to 80 for stable closure',
        'closure_constraint': 'fixed tendon limits coupled finger travel at the geometric pad-to-pad gap; bare URDF joint ranges unchanged',
        'mimic_joints': {
            f'A_{side}_Degree9_joint': mimic_spec(urdf.find(f"joint[@name='A_{side}_Degree9_joint']"))
            for side in ['left', 'right']
        },
    }, indent=2) + '\n')

    model = ET.Element('mujoco', model='std_wholebody_pick_and_place')
    ET.SubElement(model, 'compiler', angle='radian', meshdir='../../assets/robot/meshes', autolimits='true', inertiafromgeom='false')
    ET.SubElement(model, 'option', timestep='0.002', integrator='implicitfast', gravity='0 0 -9.81', cone='elliptic', iterations='80')
    ET.SubElement(model, 'size', njmax='8000', nconmax='8000')
    visual = ET.SubElement(model, 'visual')
    ET.SubElement(visual, 'global', offwidth='1280', offheight='960')
    ET.SubElement(visual, 'quality', shadowsize='2048')
    defaults = ET.SubElement(model, 'default')
    ET.SubElement(defaults, 'joint', damping='2', armature='0.02')
    ET.SubElement(defaults, 'geom', friction='1 0.01 0.001', solref='0.008 1', solimp='0.95 0.99 0.001')
    asset = ET.SubElement(model, 'asset')
    ET.SubElement(asset, 'texture', name='floor_tex', type='2d', builtin='checker', rgb1='0.18 0.22 0.25', rgb2='0.25 0.29 0.32', width='512', height='512')
    ET.SubElement(asset, 'material', name='floor_mat', texture='floor_tex', texrepeat='4 4')
    for filename in sorted({Path(m.get('filename')).name for m in urdf.findall('.//mesh')}):
        ET.SubElement(asset, 'mesh', name=Path(filename).stem, file=mesh_files[filename])
    for pad in pads.values():
        for filename in [pad['visual_mesh'], *pad['collision_meshes']]:
            ET.SubElement(asset, 'mesh', name=Path(filename).stem, file='padding/' + filename)

    for stem, names in sorted(convex_parts.items()):
        for n in names:
            ET.SubElement(asset, 'mesh', name=n, file='convex/' + n + '.obj')

    world = ET.SubElement(model, 'worldbody')
    ET.SubElement(world, 'light', pos='0.6 0.1 2.4', dir='0 0 -1', diffuse='0.8 0.8 0.8', specular='0.2 0.2 0.2', castshadow='false')
    ET.SubElement(world, 'light', pos='1.1 -0.7 1.8', dir='-0.25 0.35 -1', diffuse='0.6 0.6 0.6', castshadow='false')
    ET.SubElement(world, 'light', pos='0.4 0.9 1.6', dir='0.15 -0.35 -1', diffuse='0.5 0.5 0.5', castshadow='false')
    ET.SubElement(world, 'light', pos='0.9 0.0 1.2', dir='0 0 -1', diffuse='0 0 0', castshadow='false')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='3 3 .1', material='floor_mat', contype='1', conaffinity='3')
    ET.SubElement(world, 'camera', name='overview', pos='1.5 -1.3 1.0', xyaxes='0.7926 0.6097 -0.0000 -0.1026 0.1334 0.9857', fovy='45')
    ET.SubElement(world, 'camera', name='front', pos='1.05 0.08 0.82', xyaxes='0 1 0 -0.42 0 0.908', fovy='46')
    # Workspace is in front of the robot, table centered on the robot midline. Table top z=.43 m.
    ET.SubElement(world, 'geom', name='table', type='box', pos='.67 0 .405', size='.29 .39 .025', rgba='.55 .38 .23 1', contype='1', conaffinity='3')
    for x in [.43, .91]:
        for y in [-.35, .35]:
            ET.SubElement(world, 'geom', type='box', pos=fmt([x, y, .19]), size='.025 .025 .19', rgba='.25 .25 .27 1', contype='1', conaffinity='3')
    ET.SubElement(world, 'site', name='target', type='cylinder', pos='.51 0 .432', size='.055 .001', rgba='0.1 0.85 0.25 .55')

    links = {l.get('name'): l for l in urdf.findall('link')}
    children = {}
    parent_of = {}
    for j in urdf.findall('joint'):
        children.setdefault(j.find('parent').get('link'), []).append(j)
        parent_of[j.find('child').get('link')] = j.find('parent').get('link')

    mimics = {}
    for j in urdf.findall('joint'):
        spec = mimic_spec(j)
        if spec is not None:
            mimics[j.get('name')] = spec

    actuator = ET.SubElement(model, 'actuator')
    equality = ET.SubElement(model, 'equality') if mimics else None

    def add_link(parent, name, joint=None):
        b = ET.SubElement(parent, 'body', name=name, **(pose(joint.find('origin')) if joint is not None else {'pos': '0 0 .055'}))
        link = links[name]
        inertia = link.find('inertial')
        if inertia is not None:
            it = inertia.find('inertia')
            a = {k: float(v) for k, v in it.attrib.items()}
            mat = np.array([[a['ixx'], a['ixy'], a['ixz']], [a['ixy'], a['iyy'], a['iyz']], [a['ixz'], a['iyz'], a['izz']]])
            orig = inertia.find('origin')
            R = rotation(orig.get('rpy', '0 0 0'))
            mat = R @ mat @ R.T
            ET.SubElement(
                b, 'inertial', pos=orig.get('xyz'), mass=inertia.find('mass').get('value'),
                fullinertia=fmt([mat[0, 0], mat[1, 1], mat[2, 2], mat[0, 1], mat[0, 2], mat[1, 2]]),
            )
        # Wheels remain fixed; the torso, arms, fingers and head keep their URDF joints.
        if joint is not None and joint.get('type') not in ['fixed', 'continuous']:
            jname = joint.get('name')
            lim = joint.find('limit')
            lo, hi = lim.get('lower'), lim.get('upper')
            ET.SubElement(
                b, 'joint', name=jname,
                type='slide' if joint.get('type') == 'prismatic' else 'hinge',
                axis=joint.find('axis').get('xyz'), range=f'{lo} {hi}',
                damping='10' if jname == 'C_joint' else '2',
            )
            if jname in mimics:
                spec = mimics[jname]
                # polycoef: q2 = a0 + a1*q1 + ...  =>  q_mimic = offset + multiplier * q_master
                ET.SubElement(
                    equality, 'joint',
                    joint1=spec['joint'], joint2=jname,
                    polycoef=fmt([spec['offset'], spec['multiplier'], 0, 0, 0]),
                )
            else:
                finger = 'Degree8' in jname or 'Degree9' in jname
                kp = 800 if finger else (4000 if jname == 'C_joint' else 350)
                force = 25 if finger else (600 if jname == 'C_joint' else 100)
                if finger:
                    side = 'left' if 'left' in jname else 'right'
                    # Master finger only; mimic slave is driven by equality.
                    ctrl_hi = min(float(hi), closing_limits[side] / 2)
                    ctrl_lo = max(float(lo), 0.0) if float(lo) >= 0 else float(lo)
                    # Degree8 masters use [0, travel]; keep lower bound from URDF.
                    ctrl_lo = float(lo)
                    ctrl_hi = min(float(hi), closing_limits[side] / 2) if float(hi) > 0 else float(hi)
                    ET.SubElement(
                        actuator, 'position', name=jname, joint=jname, kp=str(kp), kv='80',
                        ctrlrange=f'{ctrl_lo} {ctrl_hi}', forcerange=f'-{force} {force}',
                    )
                else:
                    ET.SubElement(
                        actuator, 'position', name=jname, joint=jname, kp=str(kp), kv='40',
                        ctrlrange=f'{lo} {hi}', forcerange=f'-{force} {force}',
                    )
        for idx, v in enumerate(link.findall('visual')):
            mesh = v.find('geometry/mesh')
            if mesh is None:
                continue
            col = v.find('material/color')
            rgba = col.get('rgba') if col is not None else '.8 .8 .8 1'
            ET.SubElement(
                b, 'geom', name=f'{name}_visual_{idx}', type='mesh',
                mesh=Path(mesh.get('filename')).stem, rgba=rgba,
                contype='0', conaffinity='0', group='2', **pose(v.find('origin')),
            )
            # Collision geoms are added once from CoACD parts (below), not from visual meshes.

        # CoACD convex parts: collide with scene and non-adjacent robot links.
        # contype=2 conaffinity=3 => self-collision on + floor/table/cube (contype 1, conaffinity 3).
        # Parent-child pairs are excluded explicitly in <contact><exclude>.
        if not any(s in name for s in ['Degree8', 'Degree9']):
            col = link.find('collision')
            if col is not None:
                me = col.find('geometry/mesh')
                stem = Path(me.get('filename')).stem if me is not None else None
                if stem in convex_parts:
                    for i, asset_name in enumerate(convex_parts[stem]):
                        ET.SubElement(
                            b, 'geom', name=f'{name}_collision_{i}', type='mesh',
                            mesh=asset_name, contype='2', conaffinity='3',
                            group='3', rgba='.8 .2 .2 .2', **pose(col.find('origin')),
                        )
        if name in pads:
            pad = pads[name]
            ET.SubElement(
                b, 'geom', name=pad['name'] + '_visual', type='mesh', mesh=pad['name'],
                rgba='.10 .11 .12 1', contype='0', conaffinity='0', group='2',
            )
            bits = {
                'left_pad_8': (4, 8), 'left_pad_9': (8, 4),
                'right_pad_8': (16, 32), 'right_pad_9': (32, 16),
            }
            collision, opposite = bits[pad['name']]
            for filename in pad['collision_meshes']:
                part = Path(filename).stem
                ET.SubElement(
                    b, 'geom', name=part, type='mesh', mesh=part,
                    contype=str(collision), conaffinity='1', group='3',
                    friction='2 .02 .002', condim='4',
                )
        if name == 'A_left_Degree7_link':
            ET.SubElement(b, 'site', name='left_tcp', pos='.17336 0 -.0375', size='.006', rgba='1 .2 .1 1')
        if name == 'A_right_Degree7_link':
            ET.SubElement(b, 'site', name='right_tcp', pos='.17336 0 -.0375', size='.006', rgba='.2 .2 1 1')
        for camera in cameras['cameras'].values():
            if camera['mount']['parent_body'] == name:
                ET.SubElement(b, 'camera', **camera_xml(camera))
        for j in children.get(name, []):
            add_link(b, j.find('child').get('link'), j)

    add_link(world, 'base_footprint')

    tendon = ET.SubElement(model, 'tendon')
    for side, limit in closing_limits.items():
        # Tendon measures coupled closing travel. Left mimic +1 => q8+q9; right mimic -1 => q8-q9.
        mult = mimics.get(f'A_{side}_Degree9_joint', {}).get('multiplier', 1.0)
        stop = ET.SubElement(
            tendon, 'fixed', name=side + '_padded_closure', limited='true',
            range=f'0 {limit:.12g}', solreflimit='.008 1', solimplimit='.999 .999 .001',
        )
        ET.SubElement(stop, 'joint', joint=f'A_{side}_Degree8_joint', coef='1')
        # coef on slave so tendon length ≈ master_travel * (1 - sign_adjusted) tracks gap.
        # For multiplier M (q9=M*q8): length = q8 + (1/M if M else 0)... use coef = sign for sum of |travel|.
        # length = q8 - sign(M)*q9 keeps length = q8 - M*q8 / ... wait:
        # q9 = M*q8. Want length = q8 + |travel of slave along close| = q8 + q8 = 2*q8 when |M|=1.
        # length = q8 - (1/M)*q9? If M=1: q8-q9=0. Wrong.
        # length = q8 + q9/M: M=1 -> q8+q9=2q8; M=-1 -> q8+q9/(-1)=q8-q9=q8-(-q8)=2q8. Yes.
        slave_coef = 1.0 / mult if mult != 0 else 1.0
        ET.SubElement(stop, 'joint', joint=f'A_{side}_Degree9_joint', coef=f'{slave_coef:.12g}')


    contact = ET.SubElement(model, 'contact')
    for child, parent in sorted(parent_of.items()):
        ET.SubElement(contact, 'exclude', body1=parent, body2=child)

    cube = ET.SubElement(world, 'body', name='cube', pos='.52 .18 .451')
    ET.SubElement(cube, 'freejoint', name='cube_free')
    ET.SubElement(cube, 'inertial', pos='0 0 0', mass='.06', diaginertia='.000016 .000016 .000016')
    ET.SubElement(cube, 'geom', name='cube', type='box', size='.02 .02 .02', rgba='.9 .15 .08 1', contype='1', conaffinity='3', condim='4')

    out = PRODUCT / 'mujoco/pick_and_place/scene.xml'
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(model)
    ET.ElementTree(model).write(out, encoding='unicode')
    m = mujoco.MjModel.from_xml_path(str(out))
    print(f'Compiled {out}: nq={m.nq}, nv={m.nv}, nu={m.nu}, meshes={m.nmesh}, neq={m.neq}, ntendon={m.ntendon}')
    print('actuators:', [m.actuator(i).name for i in range(m.nu)])
    print('equality:', m.neq)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument(
        '--source', type=Path, required=True,
        help='Description package root containing urdf/ and meshes/',
    )
    p.add_argument(
        '--convex-collision', type=Path, default=None,
        help='Optional convex decomposition export. If omitted, reuse meshes/convex already in this repository.',
    )
    args = p.parse_args()
    build(args.source, args.convex_collision)
