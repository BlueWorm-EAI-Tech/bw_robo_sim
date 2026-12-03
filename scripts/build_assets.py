"""Rebuild the standalone MuJoCo model from the original standard URDF."""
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
sys.path.insert(0,str(ROOT/'src'))
from bw_robo_sim.wrist_cameras import load_config, camera_xml

def numbers(s):
    return np.fromstring(s, sep=' ')

def fmt(v):
    return ' '.join(f'{x:.12g}' for x in v)

def rotation(rpy):
    r, p, y = numbers(rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr], [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])

def pose(element):
    import mujoco
    if element is None:
        return {'pos': '0 0 0', 'quat': '1 0 0 0'}
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, rotation(element.get('rpy', '0 0 0')).ravel())
    return {'pos':element.get('xyz','0 0 0'), 'quat':fmt(q)}

def build(source):
    import mujoco
    dest = PRODUCT / 'assets/robot'
    meshes = dest / 'meshes'
    meshes.mkdir(parents=True, exist_ok=True)
    urdf_path = source / 'urdf/standard.urdf'
    shutil.copy2(urdf_path, dest/'standard.urdf')
    urdf = ET.parse(urdf_path).getroot()
    manifest = {'source':str(source), 'files':{}}
    mesh_files={}
    for mesh in urdf.findall('.//mesh'):
        rel = mesh.get('filename').split('package://mantis_description/')[1]
        src = source/rel
        target=meshes/src.name
        changed = not target.exists() or hashlib.sha256(src.read_bytes()).digest() != hashlib.sha256(target.read_bytes()).digest()
        if changed: shutil.copy2(src,target)
        manifest['files'][str(target.relative_to(PRODUCT))] = hashlib.sha256(target.read_bytes()).hexdigest()
        # MuJoCo's STL reader caps triangle count at 200000; lossless OBJ has no such cap.
        data=target.read_bytes()
        n=int.from_bytes(data[80:84],'little')
        if n>200000:
            converted=target.with_suffix('.obj')
            if changed or not converted.exists():
                dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attr','<u2')])
                triangles=np.frombuffer(data,dtype=dtype,offset=84,count=n)['vertices'].reshape(-1,3)
                vertices,inverse=np.unique(triangles,axis=0,return_inverse=True)
                with converted.open('w') as f:
                    np.savetxt(f,vertices,fmt='v %.9g %.9g %.9g')
                    np.savetxt(f,inverse.reshape(-1,3)+1,fmt='f %d %d %d')
            target=converted
            manifest['files'][str(target.relative_to(PRODUCT))] = hashlib.sha256(target.read_bytes()).hexdigest()
        mesh_files[src.name]=target.name
    manifest['files']['assets/robot/standard.urdf']=hashlib.sha256(urdf_path.read_bytes()).hexdigest()
    (dest/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    cameras=load_config()
    pads={}
    for side in ['left','right']:
        for degree in [8,9]:
            link_name=f'A_{side}_Degree{degree}_link'
            visual=urdf.find(f"link[@name='{link_name}']/visual")
            origin=visual.find('origin')
            joint=urdf.find(f"joint[@name='A_{side}_Degree{degree}_joint']")
            name=f'{side}_pad_{degree}'
            pads[link_name]=build_pad(meshes/f'{link_name}.STL',rotation(origin.get('rpy','0 0 0')),
                numbers(origin.get('xyz','0 0 0')),numbers(joint.find('axis').get('xyz')),
                meshes/'padding',name,thickness=.004)
    closing_limits={}
    for side in ['left','right']:
        joint8=urdf.find(f"joint[@name='A_{side}_Degree8_joint']")
        joint9=urdf.find(f"joint[@name='A_{side}_Degree9_joint']")
        axis=numbers(joint8.find('axis').get('xyz'));axis/=np.linalg.norm(axis)
        pad8=pads[f'A_{side}_Degree8_link'];pad9=pads[f'A_{side}_Degree9_link']
        v8=np.load(meshes/'padding'/pad8['construction_certificate'])['offset_vertices']
        v9=np.load(meshes/'padding'/pad9['construction_certificate'])['offset_vertices']
        v8+=numbers(joint8.find('origin').get('xyz'));v9+=numbers(joint9.find('origin').get('xyz'))
        closing_limits[side]=float(np.min(v9@axis)-np.max(v8@axis))
    (dest/'gripper_padding.json').write_text(json.dumps({'schema_version':1,
        'pads':pads,'coverage':'largest connected inner CAD contact surface on all four fingers',
        'opposing_pad_contacts_enabled':False,'unmeasured_material_parameters_retained':True,
        'sum_finger_travel_limit_m':closing_limits,
        'closure_safety_margin_m':0,
        'symmetric_actuator_travel_limit_m':{s:v/2 for s,v in closing_limits.items()},
        'closure_stop_status':'numerical geometric stop, not measured pad compression; gripper servo damping increased to 80 for stable closure',
        'closure_constraint':'fixed tendon limits the sum of opposing slide travel at the geometric pad-to-pad gap; bare URDF joint ranges unchanged'},indent=2)+'\n')
    model = ET.Element('mujoco',model='std_wholebody_pick_and_place')
    ET.SubElement(model,'compiler',angle='radian',meshdir='../../assets/robot/meshes',autolimits='true',inertiafromgeom='false')
    ET.SubElement(model,'option',timestep='0.002',integrator='implicitfast',gravity='0 0 -9.81',cone='elliptic',iterations='80')
    ET.SubElement(model,'size',njmax='3000',nconmax='1000')
    visual=ET.SubElement(model,'visual')
    ET.SubElement(visual,'global',offwidth='1280',offheight='960')
    ET.SubElement(visual,'quality',shadowsize='2048')
    defaults=ET.SubElement(model,'default')
    ET.SubElement(defaults,'joint',damping='2',armature='0.02')
    ET.SubElement(defaults,'geom',friction='1 0.01 0.001',solref='0.008 1',solimp='0.95 0.99 0.001')
    asset=ET.SubElement(model,'asset')
    ET.SubElement(asset,'texture',name='floor_tex',type='2d',builtin='checker',rgb1='0.18 0.22 0.25',rgb2='0.25 0.29 0.32',width='512',height='512')
    ET.SubElement(asset,'material',name='floor_mat',texture='floor_tex',texrepeat='4 4')
    for filename in sorted({Path(m.get('filename')).name for m in urdf.findall('.//mesh')}):
        ET.SubElement(asset,'mesh',name=Path(filename).stem,file=mesh_files[filename])
    for pad in pads.values():
        for filename in [pad['visual_mesh'],*pad['collision_meshes']]:
            ET.SubElement(asset,'mesh',name=Path(filename).stem,file='padding/'+filename)
    world=ET.SubElement(model,'worldbody')
    ET.SubElement(world,'light',pos='1 -1 3',dir='-0.3 0 -1',diffuse='0.8 0.8 0.8')
    ET.SubElement(world,'light',pos='0 2 2',dir='0 -1 -1',diffuse='0.5 0.5 0.5')
    ET.SubElement(world,'geom',name='floor',type='plane',size='3 3 .1',material='floor_mat',contype='1',conaffinity='3')
    ET.SubElement(world,'camera',name='overview',pos='2 -2 1.7',xyaxes='.724 .690 0 -.210 .220 .952',fovy='50')
    ET.SubElement(world,'camera',name='front',pos='1.7 .3 1.2',xyaxes='0 1 0 -.35 0 .94')
    # Workspace is in front of the robot, left arm side. Table top z=.43 m.
    ET.SubElement(world,'geom',name='table',type='box',pos='.67 .25 .405',size='.29 .39 .025',rgba='.55 .38 .23 1',contype='1',conaffinity='3')
    for x in [.32,.82]:
        for y in [-.1,.6]:
            ET.SubElement(world,'geom',type='box',pos=fmt([x,y,.19]),size='.025 .025 .19',rgba='.25 .25 .27 1',contype='1',conaffinity='3')
    ET.SubElement(world,'site',name='target',type='cylinder',pos='.4 .28 .432',size='.055 .001',rgba='0.1 0.85 0.25 .55')
    links={l.get('name'):l for l in urdf.findall('link')}
    children={}
    for j in urdf.findall('joint'): children.setdefault(j.find('parent').get('link'),[]).append(j)
    actuator=ET.SubElement(model,'actuator')
    def add_link(parent,name,joint=None):
        b=ET.SubElement(parent,'body',name=name,**(pose(joint.find('origin')) if joint is not None else {'pos':'0 0 .055'}))
        link=links[name]
        inertia=link.find('inertial')
        if inertia is not None:
            it=inertia.find('inertia'); a={k:float(v) for k,v in it.attrib.items()}
            mat=np.array([[a['ixx'],a['ixy'],a['ixz']],[a['ixy'],a['iyy'],a['iyz']],[a['ixz'],a['iyz'],a['izz']]])
            orig=inertia.find('origin'); R=rotation(orig.get('rpy','0 0 0'))
            mat=R@mat@R.T
            ET.SubElement(b,'inertial',pos=orig.get('xyz'),mass=inertia.find('mass').get('value'),fullinertia=fmt([mat[0,0],mat[1,1],mat[2,2],mat[0,1],mat[0,2],mat[1,2]]))
        # Wheels remain fixed; the torso, arms, fingers and head keep their URDF joints.
        if joint is not None and joint.get('type') not in ['fixed','continuous']:
            jname=joint.get('name');lim=joint.find('limit'); lo,hi=lim.get('lower'),lim.get('upper')
            ET.SubElement(b,'joint',name=jname,type='slide' if joint.get('type')=='prismatic' else 'hinge',axis=joint.find('axis').get('xyz'),range=f'{lo} {hi}',damping='10' if jname=='C_joint' else '2')
            finger='Degree8' in jname or 'Degree9' in jname
            kp=800 if finger else (4000 if jname=='C_joint' else 350)
            force=25 if finger else (600 if jname=='C_joint' else 100)
            ctrl_hi=min(float(hi), closing_limits['left' if 'left' in jname else 'right']/2) if finger else hi
            ET.SubElement(actuator,'position',name=jname,joint=jname,kp=str(kp),kv='80' if finger else '40',ctrlrange=f'{lo} {ctrl_hi}',forcerange=f'-{force} {force}')
        for idx,v in enumerate(link.findall('visual')):
            mesh=v.find('geometry/mesh')
            if mesh is None: continue
            col=v.find('material/color'); rgba=col.get('rgba') if col is not None else '.8 .8 .8 1'
            ET.SubElement(b,'geom',name=f'{name}_visual_{idx}',type='mesh',mesh=Path(mesh.get('filename')).stem,rgba=rgba,contype='0',conaffinity='0',group='2',**pose(v.find('origin')))
            # Convex link hulls collide with the scene but not each other. Finger contact uses pads below.
            if not any(s in name for s in ['Degree8','Degree9']):
                ET.SubElement(b,'geom',name=f'{name}_collision_{idx}',type='mesh',mesh=Path(mesh.get('filename')).stem,contype='2',conaffinity='1',group='3',rgba='.8 .2 .2 .2',**pose(v.find('origin')))
        if name in pads:
            pad=pads[name]
            ET.SubElement(b,'geom',name=pad['name']+'_visual',type='mesh',mesh=pad['name'],
                rgba='.10 .11 .12 1',contype='0',conaffinity='0',group='2')
            # Pad-to-pad closure uses the geometric tendon stop below.
            # Thin tiled skins otherwise tunnel and produce flipped contact normals.
            bits={'left_pad_8':(4,8),'left_pad_9':(8,4),
                  'right_pad_8':(16,32),'right_pad_9':(32,16)}
            collision,opposite=bits[pad['name']]
            for filename in pad['collision_meshes']:
                part=Path(filename).stem
                ET.SubElement(b,'geom',name=part,type='mesh',mesh=part,
                    contype=str(collision),conaffinity='1',group='3',
                    friction='2 .02 .002',condim='4')
        if name=='A_left_Degree7_link':
            ET.SubElement(b,'site',name='left_tcp',pos='.185245 0 .032629',size='.006',rgba='1 .2 .1 1')

        if name=='A_right_Degree7_link':
            ET.SubElement(b,'site',name='right_tcp',pos='.185245 0 .032629',size='.006',rgba='.2 .2 1 1')

        for camera in cameras['cameras'].values():
            if camera['mount']['parent_body']==name:ET.SubElement(b,'camera',**camera_xml(camera))
        for j in children.get(name,[]): add_link(b,j.find('child').get('link'),j)
    add_link(world,'base_footprint')
    tendon=ET.SubElement(model,'tendon')
    for side,limit in closing_limits.items():
        stop=ET.SubElement(tendon,'fixed',name=side+'_padded_closure',limited='true',
            range=f'0 {limit:.12g}',solreflimit='.008 1',solimplimit='.999 .999 .001')
        for degree in [8,9]:
            ET.SubElement(stop,'joint',joint=f'A_{side}_Degree{degree}_joint',coef='1')
    cube=ET.SubElement(world,'body',name='cube',pos='.4 .2 .451')
    ET.SubElement(cube,'freejoint',name='cube_free')
    ET.SubElement(cube,'inertial',pos='0 0 0',mass='.06',diaginertia='.000016 .000016 .000016')
    ET.SubElement(cube,'geom',name='cube',type='box',size='.02 .02 .02',rgba='.9 .15 .08 1',contype='1',conaffinity='3',condim='4')
    out=PRODUCT/'mujoco/pick_and_place/scene.xml'
    out.parent.mkdir(parents=True,exist_ok=True)
    ET.indent(model)
    ET.ElementTree(model).write(out,encoding='unicode')
    m=mujoco.MjModel.from_xml_path(str(out))
    print(f'Compiled {out}: nq={m.nq}, nv={m.nv}, nu={m.nu}, meshes={m.nmesh}')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('/home/szw-bot1/standard_0930/src/mantis_description'))
    build(p.parse_args().source)
