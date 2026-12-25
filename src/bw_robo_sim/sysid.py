"""Read-only real-data audit, effective closed-loop identification and replay.

No robot interfaces. The fitted response is not a motor torque/inertia estimate.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = ROOT/'products/std_wholebody/mujoco/calibration'
DATA_INDICES = np.array([0, 2, 1, 3, 4, 5, 6, 8, 10, 9, 11, 12, 13, 14])
JOINTS = [f'A_{side}_Degree{i}_joint' for side in ['left', 'right'] for i in range(1, 8)]
DT = 1/30
LENGTH = 60
HISTORY = 8

def task_group(name):
    return re.sub(r'_\d{8}_\d{6}_ep\d+$', '', name)

def split_for(name):
    bucket = int(hashlib.sha256(task_group(name).encode()).hexdigest()[:8], 16) % 10
    return 'train' if bucket < 6 else 'validation' if bucket < 8 else 'test'

def load_windows(dataset_root):
    import pyarrow.parquet as pq
    import mujoco
    scene = ROOT/'products/std_wholebody/mujoco/pick_and_place/scene.xml'
    model = mujoco.MjModel.from_xml_path(str(scene))
    limits = np.array([model.joint(j).range for j in JOINTS])
    expected = [f'{side}_{j}_joint.pos' for side in ['left', 'right'] for j in
                ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw','gripper']]
    windows = []
    audit = {'datasets': [], 'excluded_windows': {}, 'mapping': dict(zip(JOINTS, DATA_INDICES.tolist())),
             'sampling_hz':30, 'environment_camera_used':False,
             'screening':'both grippers <0.08 in action and state throughout the window; motion present; finite; within URDF limits; not proof of no contact'}
    counts = audit['excluded_windows']
    for info in sorted(dataset_root.glob('*/meta/info.json')):
        folder = info.parent.parent
        meta = json.loads(info.read_text())
        if meta['features']['action']['names'] != expected or meta['features']['observation.state']['names'] != expected:
            raise ValueError(f'Unexpected joint schema: {folder}')
        if meta['fps'] != 30: raise ValueError(f'Unexpected fps: {folder}')
        actions, states, timestamps, sources = [], [], [], []
        for file in sorted((folder/'data').rglob('*.parquet')):
            table = pq.read_table(file, columns=['action','observation.state','timestamp'])
            actions.extend(table['action'].to_pylist());states.extend(table['observation.state'].to_pylist())
            timestamps.extend(table['timestamp'].to_pylist())
            sources.append({'path':str(file.relative_to(dataset_root)), 'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
        a, s, ts = np.asarray(actions), np.asarray(states), np.asarray(timestamps)
        if not len(a): continue
        if not np.all(np.diff(ts)>0):raise ValueError(f'Nonmonotonic timestamps: {folder}')
        if np.max(np.abs(np.diff(ts)-DT))>.002:raise ValueError(f'Irregular timeline: {folder}')
        group = task_group(folder.name); split = split_for(folder.name)
        row = {'name':folder.name,'group':group,'split':split,'frames':len(a),'sources':sources,'windows':0}
        audit['datasets'].append(row)
        for start in range(0, len(a)-LENGTH+1, LENGTH):
            aa=a[start:start+LENGTH];ss=s[start:start+LENGTH]
            reason = None
            if not np.all(np.isfinite(aa)) or not np.all(np.isfinite(ss)): reason='nonfinite'
            elif not (np.all(aa[:,[7,15]]<.08) and np.all(ss[:,[7,15]]<.08)):reason='gripper_not_open'
            elif np.max(np.std(ss[:,DATA_INDICES],axis=0))<.02:reason='low_motion'
            elif np.any(ss[:,DATA_INDICES]<limits[:,0]) or np.any(ss[:,DATA_INDICES]>limits[:,1]):reason='state_outside_nominal_limits'
            elif np.any(aa[:,DATA_INDICES]<limits[:,0]) or np.any(aa[:,DATA_INDICES]>limits[:,1]):reason='action_outside_nominal_limits'
            if reason:
                counts[reason]=counts.get(reason,0)+1;continue
            indices=np.maximum(0,np.arange(start-HISTORY,start+LENGTH))
            velocity=(s[start,DATA_INDICES]-s[max(0,start-1),DATA_INDICES])/DT
            if np.max(np.abs(velocity))>3:
                counts['large_initial_velocity']=counts.get('large_initial_velocity',0)+1;continue
            windows.append({'episode':folder.name,'group':group,'start':start,'split':split,
                            'u':a[indices][:,DATA_INDICES], 'q':ss[:,DATA_INDICES], 'v0':velocity,
                            'gripper':ss[:,[7,15]], 'root':str(folder)})
            row['windows']+=1
    audit['frames']=sum(d['frames'] for d in audit['datasets'])
    audit['candidate_windows']={s:sum(w['split']==s for w in windows) for s in ['train','validation','test']}
    for left in ['train','validation','test']:
        for right in ['train','validation','test']:
            if left != right:
                assert not ({w['group'] for w in windows if w['split']==left}&{w['group'] for w in windows if w['split']==right})
    if not all(audit['candidate_windows'].values()):raise ValueError('Not enough data in each split')
    return windows,audit

def select(windows,split,max_count=None):
    candidates=[w for w in windows if w['split']==split]
    # Hash ordering avoids privileging alphabetically adjacent tasks.
    candidates.sort(key=lambda w:hashlib.sha256(f"{w['episode']}:{w['start']}".encode()).hexdigest())
    return candidates if max_count is None else candidates[:max_count]

def response(windows,joint,wn,zeta,bias,delay_frames):
    """Exact ZOH integration of q''=wn²(u(t-delay)+b-q)-2*zeta*wn*q'."""
    from scipy.linalg import expm
    if wn<=0 or zeta<=0:raise ValueError('unstable response parameters')
    F=np.array([[0.,1.],[-wn*wn,-2*zeta*wn]])
    A=expm(F*DT);B=np.linalg.solve(F,(A-np.eye(2))@np.array([0.,wn*wn]))
    u=np.array([w['u'][:,joint] for w in windows])
    k=int(delay_frames);frac=delay_frames-k
    delayed=(1-frac)*u[:,HISTORY-k:HISTORY-k+LENGTH]+frac*u[:,HISTORY-k-1:HISTORY-k-1+LENGTH]
    q=np.array([w['q'][0,joint] for w in windows]);v=np.array([w['v0'][joint] for w in windows])
    out=np.empty((len(windows),LENGTH));out[:,0]=q
    for t in range(LENGTH-1):
        drive=delayed[:,t]+bias
        qnext=A[0,0]*q+A[0,1]*v+B[0]*drive
        v=A[1,0]*q+A[1,1]*v+B[1]*drive;q=qnext;out[:,t+1]=q
    return out

def error(pred,real):
    # The first 0.2s is initialization warmup; never reinitialize within a window.
    return float(np.sqrt(np.mean((pred[:,6:]-real[:,6:])**2)))

def fit(windows,output):
    from scipy.optimize import least_squares
    train=select(windows,'train',100);validation=select(windows,'validation')
    params={};details={}
    for j,name in enumerate(JOINTS):
        y=np.array([w['q'][:,j] for w in train]);yv=np.array([w['q'][:,j] for w in validation])
        candidates=[]
        for delay in range(7):
            def residual(x):
                pred=response(train,j,np.exp(x[0]),np.exp(x[1]),x[2],delay)
                return (pred[:,6:]-y[:,6:]).ravel()
            result=least_squares(residual,[np.log(15),np.log(1),0],
                    bounds=([np.log(2),np.log(.35),-.08],[np.log(100),np.log(3),.08]),
                    loss='soft_l1',f_scale=.015,max_nfev=55)
            wn,zeta,bias=float(np.exp(result.x[0])),float(np.exp(result.x[1])),float(result.x[2])
            score=error(response(validation,j,wn,zeta,bias,delay),yv)
            candidates.append({'wn_rad_s':wn,'damping_ratio':zeta,'bias_rad':bias,
                               'delay_s':delay*DT,'validation_rmse_rad':score,'train_rmse_rad':error(response(train,j,wn,zeta,bias,delay),y),
                               'fit_converged':bool(result.success)})
        best=min(candidates,key=lambda x:x['validation_rmse_rad'])
        params[name]={k:v for k,v in best.items() if k in ['wn_rad_s','damping_ratio','bias_rad','delay_s']}
        details[name]=candidates
        print(name,json.dumps(best),flush=True)
    profile={'schema_version':1,'kind':'effective_closed_loop_v1','name':'realdata_v1',
             'status':'empirical_effective_response_short_visual_free_motion_windows',
             'limited_identifiability_joints':[j for j,x in params.items() if x['wn_rad_s']>99 or x['damping_ratio']<.351 or x['damping_ratio']>2.99],
             'source_sampling_hz':30,'selected_on':'task-disjoint validation set','joints':params,
             'gripper_calibration':'direction verified from wrist video; metric scale inherited from URDF, not measured',
             'compensation':'model-based computed torque; not independently identified motor dynamics',
             'wrist_cameras':'nominal extrinsics, not calibrated','environment_camera_used':False}
    output.mkdir(parents=True,exist_ok=True)
    (output/'candidate.json').write_text(json.dumps(profile,indent=2)+'\n')
    (output/'fit_details.json').write_text(json.dumps(details,indent=2)+'\n')
    return profile

def replay(windows,profile=None):
    """Full MuJoCo replay, contacts disabled to isolate candidate free-motion response."""
    import mujoco
    from bw_robo_sim import make
    env=make(dynamics_profile=profile or 'baseline')
    env.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    acts=np.array([env.model.actuator(j).id for j in JOINTS]);qadr=env.qadr[acts];dadr=env.dadr[acts]
    result=[];clipped=0
    try:
        for w in windows:
            env.reset()
            env.data.qpos[qadr]=w['q'][0]
            env.data.qvel[dadr]=w['v0']
            for side,g in [('left',0),('right',1)]:
                for degree in [8,9]:
                    act=env.model.actuator(f'A_{side}_Degree{degree}_joint').id
                    env.data.qpos[env.qadr[act]]=np.clip(w['gripper'][0,g],0,1)*.04965
            env.data.ctrl[:]=env.data.qpos[env.qadr]
            mujoco.mj_forward(env.model,env.data)
            if env.servo:
                hist=[]
                for u in w['u'][:HISTORY]:
                    a=env.data.ctrl.copy();a[acts]=u;hist.append(a)
                env.servo.reset(env.data.ctrl,history=hist,history_dt=DT)
            out=[w['q'][0].copy()]
            steps=0
            for t in range(LENGTH-1):
                action=env.home.copy();action[acts]=w['u'][HISTORY+t]
                desired=round((t+1)*DT/env.model.opt.timestep)
                for _ in range(desired-steps):env._physics_step(action)
                steps=desired
                out.append(env.data.qpos[qadr].copy())
            result.append(out)
            if env.servo:clipped+=env.servo.clipped_steps
    finally:env.close()
    return np.asarray(result),clipped

def metrics(pred,windows):
    true=np.array([w['q'] for w in windows]);diff=pred[:,6:]-true[:,6:]
    return {'rmse_rad':float(np.sqrt(np.mean(diff**2))),
            'per_joint_rmse_rad':dict(zip(JOINTS,np.sqrt(np.mean(diff**2,axis=(0,1))).tolist())),
            'windows':len(windows),'seconds_scored':len(windows)*(LENGTH-6)*DT}

def evaluate(windows,candidate,output,publish=False):
    # Validation chooses which joints to replace. Test is evaluated only after this choice.
    val=select(windows,'validation',40)
    baseline,_=replay(val);proposed,clip=replay(val,candidate)
    bm,cm=metrics(baseline,val),metrics(proposed,val)
    accepted={name:p for name,p in candidate['joints'].items()
              if cm['per_joint_rmse_rad'][name]<bm['per_joint_rmse_rad'][name]*.98}
    if not accepted:raise RuntimeError('No joint improved on MuJoCo validation; keep baseline')
    profile={**candidate,'joints':accepted,'fallback_joints':[j for j in JOINTS if j not in accepted]}
    profile['limited_identifiability_joints']=[j for j in profile.get('limited_identifiability_joints',[]) if j in accepted]
    (output/'selected.json').write_text(json.dumps(profile,indent=2)+'\n')
    selected_val,svclip=replay(val,profile)
    test=select(windows,'test',60)
    tb,_=replay(test);tp,tclip=replay(test,profile)
    report={'validation_baseline':bm,'validation_candidate':cm,'validation_selected':metrics(selected_val,val),
            'test_baseline':metrics(tb,test),'test_selected':metrics(tp,test),
            'selected_joints':list(accepted),'fallback_joints':profile['fallback_joints'],
            'force_clipped_steps':{'validation_candidate':clip,'validation_selected':svclip,'test_selected':tclip},
            'contacts_disabled_for_response_replay':True,
            'test_selection':'up to 60 reviewed windows in deterministic hash order; task-disjoint from train and validation; some task groups were evaluated in exploratory round 1',
            'test_windows':[{'episode':w['episode'],'start':w['start']} for w in test],
            'validation_windows':[{'episode':w['episode'],'start':w['start']} for w in val]}
    report['heldout_improvement_fraction']=1-report['test_selected']['rmse_rad']/report['test_baseline']['rmse_rad']
    report['accepted']=bool(report['heldout_improvement_fraction']>.05 and np.all(np.isfinite(tp)))
    (output/'replay_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(output/'heldout_trajectories.npz',baseline=tb,selected=tp,truth=np.array([w['q'] for w in test]),action=np.array([w['u'][HISTORY:] for w in test]))
    if report['accepted'] and publish:
        PROFILE_DIR.mkdir(parents=True,exist_ok=True)
        profile['validation']={'heldout_improvement_fraction':report['heldout_improvement_fraction'],
                               'baseline_rmse_rad':report['test_baseline']['rmse_rad'],
                               'selected_rmse_rad':report['test_selected']['rmse_rad']}
        (PROFILE_DIR/'realdata_v1.json').write_text(json.dumps(profile,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['audit','fit','evaluate','all'])
    p.add_argument('--data',type=Path,required=True,help='Recorded wholebody dataset root')
    p.add_argument('--output',type=Path,default=ROOT/'evidence/sysid')
    p.add_argument('--review-manifest',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.publish and not args.review_manifest:raise ValueError('Publishing requires a reviewed manifest')
    windows,audit=load_windows(args.data)
    if args.review_manifest:
        review=json.loads(args.review_manifest.read_text())
        global LENGTH
        LENGTH=int(review['window_frames'])
        if LENGTH<15 or LENGTH>60:raise ValueError('Review window length must be 15..60')
        allowed={(w['episode'],w['start']):w for w in review['rows'] if w['accepted']}
        filtered=[]
        for w in windows:
            if (w['episode'],w['start']) in allowed:
                annotation=allowed[(w['episode'],w['start'])]
                if annotation['split']!=w['split'] or annotation['group']!=w['group']:raise ValueError('Review split mismatch')
                w={**w,'q':w['q'][:LENGTH],'u':w['u'][:HISTORY+LENGTH],'gripper':w['gripper'][:LENGTH]}
                filtered.append(w)
        if len(filtered)!=len(allowed):raise ValueError('Review windows no longer match source screening')
        windows=filtered
        audit['reviewed_windows']={s:sum(w['split']==s for w in windows) for s in ['train','validation','test']}
        audit['review_manifest_sha256']=hashlib.sha256(args.review_manifest.read_bytes()).hexdigest()
        audit['review_window_frames']=LENGTH
    (args.output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('audit',audit['candidate_windows'],audit['excluded_windows'],flush=True)
    if args.stage in ['fit','all']:
        fitted=fit(windows,args.output)
        if args.review_manifest:
            fitted['review_manifest']=args.review_manifest.name
            fitted['review_manifest_sha256']=audit['review_manifest_sha256']
            (args.output/'candidate.json').write_text(json.dumps(fitted,indent=2)+'\n')
    if args.stage in ['evaluate','all']:
        candidate=json.loads((args.output/'candidate.json').read_text())
        if not evaluate(windows,candidate,args.output,publish=args.publish)['accepted']:raise SystemExit('Held-out gate rejected profile')

if __name__=='__main__':main()
