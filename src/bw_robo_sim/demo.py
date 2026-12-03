"""Physical contact-only pick and place demonstration (no weld/teleport)."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from bw_robo_sim import make

def run(viewer=False,output=None,seed=0,dynamics_profile="realdata_v1"):
    env=make(render_mode='human' if viewer else 'rgb_array',dynamics_profile=dynamics_profile)
    frames=[];trace=[];contacts=set();max_z=0
    try:
        obs,_=env.reset(seed=seed)
        cube=obs['achieved_goal'];goal=obs['desired_goal']
        cmd=env.home.copy();q=cmd[env.arm_act].copy()
        def move(pos,grip,steps,label):
            nonlocal cmd,q,max_z
            if pos is not None:q=env.solve_ik(pos,initial=q)
            target=cmd.copy();target[env.arm_act]=q;target[env.finger_act]=grip
            start=cmd.copy()
            for k in range(steps):
                tick=time.monotonic()
                a=(k+1)/steps;a=a*a*(3-2*a)
                obs,_,_,_,info=env.step(start+(target-start)*a)
                max_z=max(max_z,float(obs['achieved_goal'][2]))
                contacts.update(info['cube_contacts'])
                trace.append({'phase':label,'cube':obs['achieved_goal'].tolist(),'tcp':env.data.site_xpos[env.tcp_id].tolist(),'contacts':info['cube_contacts']})
                if output and k%4==0:frames.append(Image.fromarray(env.render()))
                if viewer:time.sleep(max(0,.04-(time.monotonic()-tick)))
            cmd=target
        move([cube[0],cube[1],.56],0,40,'approach')
        move([cube[0],cube[1],cube[2]],0,55,'descend')
        move(None,.043,45,'grasp')
        move([cube[0],cube[1],.57],.043,65,'lift')
        move([goal[0],goal[1],.57],.043,75,'transfer')
        move([goal[0],goal[1],goal[2]+.004],.043,65,'place')
        move(None,0,40,'release')
        move([goal[0],goal[1],.58],0,55,'retreat')
        move(None,0,35,'settle')
        info=env._info()
        result={'dynamics_profile':dynamics_profile,'seed':seed,'success':bool(info['is_success'] and info['has_lifted']),'has_lifted':info['has_lifted'],'max_cube_z':max_z,'final_cube':env._obs()['achieved_goal'].tolist(),'goal':goal.tolist(),'cube_contacts':sorted(contacts),'steps':env.elapsed,'mujoco_version':__import__('mujoco').__version__}
        if output:
            output=Path(output);output.mkdir(parents=True,exist_ok=True)
            (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
            (output/'trace.json').write_text(json.dumps(trace)+'\n')
            Image.fromarray(env.render()).save(output/'final.png')
            if frames:frames[0].save(output/'demo.gif',save_all=True,append_images=frames[1:],duration=160,loop=0)
        print(json.dumps(result,indent=2))
        return result
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--viewer',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--dynamics-profile',choices=['baseline','realdata_v1'],default='realdata_v1')
    args=p.parse_args()
    if not run(args.viewer,args.output,args.seed,args.dynamics_profile)['success']:raise SystemExit('Physical pick and place failed')

if __name__=='__main__':main()
