"""Derive a conformal pad from the connected inner contact surface of a CAD finger.

Vertices are in the URDF finger body's frame, including the visual mesh transform.
The visual shell is watertight. Per-triangle convex solids preserve the curved
surface for MuJoCo collision instead of taking one convex hull of the whole pad.
"""
from pathlib import Path
import hashlib
import numpy as np

def read_stl(path):
    raw=Path(path).read_bytes()
    count=int.from_bytes(raw[80:84],'little')
    if len(raw)!=84+count*50:raise ValueError(f'Expected binary STL: {path}')
    dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
    return np.frombuffer(raw,dtype=dtype,offset=84,count=count)['vertices'].astype(float)

def connected_contact_patch(triangles,inward):
    cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    lengths=np.linalg.norm(cross,axis=1)
    normals=cross/np.maximum(lengths[:,None],1e-30)
    inward=np.asarray(inward,dtype=float);inward/=np.linalg.norm(inward)
    candidates=np.flatnonzero((normals@inward>.9)&(lengths>1e-12))
    if not len(candidates):raise ValueError('No inward-facing CAD surface found')
    _,inverse=np.unique(np.round(triangles[candidates].reshape(-1,3),7),axis=0,return_inverse=True)
    faces=inverse.reshape(-1,3)
    edges={};adj=[set() for _ in candidates]
    for i,face in enumerate(faces):
        for a,b in zip(face,np.roll(face,-1)):
            key=tuple(sorted((int(a),int(b))))
            for other in edges.get(key,[]):adj[i].add(other);adj[other].add(i)
            edges.setdefault(key,[]).append(i)
    seen=set();components=[]
    for i in range(len(candidates)):
        if i in seen:continue
        seen.add(i);stack=[i];component=[]
        while stack:
            j=stack.pop();component.append(int(candidates[j]))
            for other in adj[j]:
                if other not in seen:seen.add(other);stack.append(other)
        components.append(component)
    selected=np.array(max(components,key=lambda ids:lengths[ids].sum()),dtype=int)
    # Reject an unexpected robot model rather than padding a screw hole or mount.
    area=lengths[selected].sum()/2
    if not .001<area<.004:raise ValueError(f'Unexpected main contact area: {area}')
    return selected,normals[selected],area

def write_obj(path,vertices,faces):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as file:
        file.write('# Generated conformal finger pad; dimensions in metres\n')
        np.savetxt(file,vertices,fmt='v %.12g %.12g %.12g')
        np.savetxt(file,np.asarray(faces,dtype=int)+1,fmt='f %d %d %d')

def build_pad(source,rotation,translation,inward,output,name,thickness=.004):
    if not 0<thickness<.01:raise ValueError('Pad thickness must be between 0 and 10 mm')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    triangles=read_stl(source)@np.asarray(rotation).T+np.asarray(translation)
    selected,normals,area=connected_contact_patch(triangles,inward)
    flat=triangles[selected].reshape(-1,3)
    _,first,inverse=np.unique(np.round(flat,7),axis=0,return_index=True,return_inverse=True)
    vertices=flat[first];faces=inverse.reshape(-1,3)
    offsets=np.zeros_like(vertices)
    for i in range(len(vertices)):
        adjacent=normals[np.any(faces==i,axis=1)]
        # Miter adjacent facets: preserve 4 mm normal thickness and weld the seam.
        # rcond suppresses sub-milliradian STL roundoff, not the CAD curvature.
        offsets[i]=np.linalg.lstsq(adjacent,np.full(len(adjacent),thickness),rcond=1e-3)[0]
    normal_distances=np.einsum('fi,fvi->fv',normals,offsets[faces])
    if np.max(np.abs(normal_distances-thickness))>2e-6:
        raise ValueError('CAD surface could not be offset at the requested thickness')
    combined=np.vstack([vertices,vertices+offsets]);nv=len(vertices)
    shell=[*faces[:,::-1],*(faces+nv)]
    edge_faces={}
    for face in faces:
        for a,b in zip(face,np.roll(face,-1)):
            edge_faces.setdefault(tuple(sorted((int(a),int(b)))),[]).append((int(a),int(b)))
    boundary=[]
    for edge,oriented in edge_faces.items():
        if len(oriented)==1:
            a,b=oriented[0];shell.extend([[a,b,b+nv],[a,b+nv,a+nv]]);boundary.append([a,b])
        elif len(oriented)!=2:raise ValueError('Nonmanifold contact surface')
    visual=output/f'{name}.obj';write_obj(visual,combined,shell)
    # Every tile is a closed six-vertex convex solid. MuJoCo cannot fill the
    # inter-facet curvature as it would for a single convex collision mesh.
    prism_faces=[[2,1,0],[3,4,5],[0,1,4],[0,4,3],[1,2,5],[1,5,4],[2,0,3],[2,3,5]]
    pieces=[]
    for i,face in enumerate(faces):
        path=output/f'{name}_part_{i:02d}.obj'
        write_obj(path,np.vstack([vertices[face],(vertices+offsets)[face]]),prism_faces)
        pieces.append(path)
    # NPZ is a construction certificate used by geometric validation tests.
    certificate=output/f'{name}_construction.npz'
    np.savez_compressed(certificate,base_vertices=vertices,offset_vertices=vertices+offsets,
                        source_triangles=triangles[selected],faces=faces,normals=normals,
                        source_face_indices=selected,boundary=np.asarray(boundary))
    derived=[visual,*pieces,certificate]
    return {'name':name,'source_mesh':Path(source).name,
            'source_sha256':hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            'derived_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in derived},
            'source_to_body_rotation':np.asarray(rotation).tolist(),
            'source_to_body_translation_m':np.asarray(translation).tolist(),
            'inward_axis':np.asarray(inward).tolist(),
            'source_contact_faces':selected.tolist(),'contact_area_m2':float(area),
            'thickness_m':thickness,'normal_thickness_min_m':float(normal_distances.min()),
            'normal_thickness_max_m':float(normal_distances.max()),
            'base_bounds_m':[vertices.min(axis=0).tolist(),vertices.max(axis=0).tolist()],
            'pad_bounds_m':[combined.min(axis=0).tolist(),combined.max(axis=0).tolist()],
            'visual_mesh':visual.name,'collision_meshes':[p.name for p in pieces],
            'construction_certificate':certificate.name,
            'offset_method':'mitered normal offset of largest connected inward-facing CAD patch',
            'collision_method':'closed convex solids per source triangle',
            'material_status':'unmeasured; inherits previous friction and contact solver parameters',
            'mass_status':'not added; density unknown, original CAD body inertials retained'}
