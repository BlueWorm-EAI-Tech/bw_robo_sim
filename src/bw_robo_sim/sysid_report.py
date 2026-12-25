"""Generate durable figures, provenance and a report from one identification run."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from bw_robo_sim.sysid import ROOT, PROFILE_DIR, JOINTS

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'evidence/sysid_strict');p.add_argument('--data',type=Path,required=True,help='Recorded wholebody dataset root')
    args=p.parse_args();out=args.output
    audit=json.loads((out/'audit.json').read_text())
    metrics=json.loads((out/'replay_metrics.json').read_text())
    review=json.loads((PROFILE_DIR/'review_manifest.json').read_text())
    profile=json.loads((PROFILE_DIR/'realdata_v1.json').read_text())
    data=np.load(out/'heldout_trajectories.npz')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figs=PROFILE_DIR/'figures';figs.mkdir(exist_ok=True)
    b=np.array(list(metrics['test_baseline']['per_joint_rmse_rad'].values()))
    c=np.array(list(metrics['test_selected']['per_joint_rmse_rad'].values()))
    labels=[j.replace('A_','').replace('_joint','') for j in JOINTS]
    fig,ax=plt.subplots(figsize=(11,5));x=np.arange(len(JOINTS))
    ax.bar(x-.2,np.rad2deg(b),.4,label='Baseline');ax.bar(x+.2,np.rad2deg(c),.4,label='Real-data response')
    ax.set_xticks(x,labels,rotation=55,ha='right');ax.set_ylabel('RMSE (degrees)')
    ax.set_title('Reviewed task-disjoint evaluation (short free-motion windows)')
    ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(figs/'joint_rmse.png',dpi=160);plt.close(fig)
    # A deterministic example, not selected for the size of its improvement.
    fig,axes=plt.subplots(7,2,figsize=(11,13),sharex=True)
    t=np.arange(data['truth'].shape[1])/30
    for j,ax in enumerate(axes.T.ravel()):
        ax.plot(t,data['truth'][0,:,j],label='Real',color='black',lw=1.8)
        ax.plot(t,data['baseline'][0,:,j],label='Baseline',alpha=.8)
        ax.plot(t,data['selected'][0,:,j],label='Identified',alpha=.8)
        ax.set_title(labels[j],fontsize=9);ax.set_ylabel('rad');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);axes[-1,0].set_xlabel('seconds');axes[-1,1].set_xlabel('seconds')
    fig.tight_layout();fig.savefig(figs/'example_trajectory.png',dpi=150);plt.close(fig)
    # Cluster bootstrap by task, not by correlated frames.
    windows=metrics['test_windows'];groups=[]
    from bw_robo_sim.sysid import task_group
    for w in windows:groups.append(task_group(w['episode']))
    unique=sorted(set(groups));rng=np.random.default_rng(20261202);boot=[]
    eb=np.mean((data['baseline'][:,6:]-data['truth'][:,6:])**2,axis=(1,2))
    ec=np.mean((data['selected'][:,6:]-data['truth'][:,6:])**2,axis=(1,2))
    for _ in range(2000):
        selected=rng.choice(unique,len(unique),replace=True)
        idx=np.concatenate([np.flatnonzero(np.array(groups)==g) for g in selected])
        boot.append(1-np.sqrt(ec[idx].mean()/eb[idx].mean()))
    ci=np.percentile(boot,[2.5,97.5]).tolist()
    fresh=set(review['fresh_test_groups']);fi=[i for i,g in enumerate(groups) if g in fresh]
    fresh_result={'windows':len(fi),'groups':sorted({groups[i] for i in fi})}
    if fi:
        fresh_result.update(baseline_rmse_rad=float(np.sqrt(eb[fi].mean())),selected_rmse_rad=float(np.sqrt(ec[fi].mean())))
        fresh_result['improvement_fraction']=1-fresh_result['selected_rmse_rad']/fresh_result['baseline_rmse_rad']
    provenance={'source_data_root':'wholebody',
                'datasets':audit['datasets'],'review_manifest_sha256':hashlib.sha256((PROFILE_DIR/'review_manifest.json').read_bytes()).hexdigest(),
                'scene_sha256':hashlib.sha256((ROOT/'products/std_wholebody/mujoco/pick_and_place/scene.xml').read_bytes()).hexdigest(),
                'source_code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'src/bw_robo_sim/sysid.py',ROOT/'src/bw_robo_sim/control.py',ROOT/'src/bw_robo_sim/backends/mujoco_env.py',ROOT/'scripts/build_assets.py',ROOT/'src/bw_robo_sim/review_wrist.py']},
                'wrist_videos':{},'review_basis':'visual separation in sampled paired wrist frames; no force-ground-truth claim',
                'environment_camera_used':False}
    for row in review['rows']:
        if not row['accepted']:continue
        for side in ['left','right']:
            for file in (args.data/row['episode']/f'videos/observation.images.{side}_wrist_cam').rglob('*.mp4'):
                provenance['wrist_videos'][str(file.relative_to(args.data))]=hashlib.sha256(file.read_bytes()).hexdigest()
    summary={'dataset_count':len(audit['datasets']),'frames':audit['frames'],
             'screening':audit['excluded_windows'],'reviewed_windows':audit['reviewed_windows'],
             'source_hz':30,'window_frames':audit['review_window_frames'],'metrics':metrics,
             'task_cluster_bootstrap_improvement_95pct_interval':ci,'fresh_test_only':fresh_result,
             'reviewed_test_was_previously_used_in_exploratory_round':'some task groups; no fitting or per-joint selection used test errors',
             'default_profile':'realdata_v1','camera_extrinsics':'nominal, uncalibrated',
             'not_identified':['true motor gains','actuator torque/current calibration','link mass/inertia','contact friction/compliance','gripper metric opening scale','head/torso response']}
    (PROFILE_DIR/'identification_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (PROFILE_DIR/'realdata_v1.provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps({'improvement_fraction':metrics['heldout_improvement_fraction'],'bootstrap_95pct':ci,'fresh_test':fresh_result},indent=2))

if __name__=='__main__':main()
