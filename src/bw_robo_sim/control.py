"""Effective closed-loop response in physical simulation; not motor identification."""
from collections import deque
from pathlib import Path
import json
import numpy as np
import mujoco

class EffectiveServo:
    def __init__(self,model,qadr,dadr,profile):
        config=json.loads(Path(profile).read_text()) if isinstance(profile,(str,Path)) else profile
        if config.get('schema_version')!=1 or config.get('kind')!='effective_closed_loop_v1':
            raise ValueError('Unsupported calibration profile')
        self.model=model
        entries=list(config['joints'].items())
        self.acts=np.array([model.actuator(j).id for j,_ in entries])
        self.qadr=qadr[self.acts];self.dadr=dadr[self.acts]
        self.wn=np.array([p['wn_rad_s'] for _,p in entries])
        self.zeta=np.array([p['damping_ratio'] for _,p in entries])
        self.bias=np.array([p['bias_rad'] for _,p in entries])
        self.delay=np.array([p['delay_s'] for _,p in entries])/model.opt.timestep
        if not entries or not np.all(np.isfinite(np.r_[self.wn,self.zeta,self.bias,self.delay])) or np.any(self.wn<=0) or np.any(self.zeta<=0) or np.any(self.delay<0) or np.any(self.delay>500):
            raise ValueError('Invalid or unstable calibration profile')
        self.capacity=int(np.ceil(self.delay.max()))+3
        self.history=deque(maxlen=self.capacity)
        self.mass=np.zeros((model.nv,model.nv));self.acc=np.zeros(model.nv)
        self.limits=model.actuator_forcerange[self.acts].copy()
        self.clipped_steps=0
        # Replace the existing position actuators on selected joints only.
        model.actuator_gainprm[self.acts,:]=0
        model.actuator_biasprm[self.acts,:]=0

    def reset(self,action,history=None,history_dt=None):
        self.history.clear();self.clipped_steps=0
        for i in range(self.capacity):
            if history:
                age=(self.capacity-1-i)*self.model.opt.timestep
                index=max(0,len(history)-1-int(np.floor(age/history_dt)))
                self.history.append(np.array(history[index],copy=True))
            else:self.history.append(np.array(action,copy=True))

    def apply(self,data,action):
        self.history.append(np.array(action,copy=True))
        hist=np.asarray(self.history)
        lo=np.floor(self.delay).astype(int);frac=self.delay-lo
        values=hist[-1-lo,self.acts]*(1-frac)+hist[-2-lo,self.acts]*frac
        error=values+self.bias-data.qpos[self.qadr]
        self.acc[:]=0
        self.acc[self.dadr]=self.wn**2*error-2*self.zeta*self.wn*data.qvel[self.dadr]
        mujoco.mj_fullM(self.model,self.mass,data.qM)
        torque=(self.mass@self.acc+data.qfrc_bias-data.qfrc_passive)[self.dadr]
        clipped=np.clip(torque,self.limits[:,0],self.limits[:,1])
        if np.any(torque!=clipped):self.clipped_steps+=1
        data.qfrc_applied[self.dadr]=clipped
