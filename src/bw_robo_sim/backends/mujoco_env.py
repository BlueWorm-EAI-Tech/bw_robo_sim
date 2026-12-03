"""MuJoCo implementation of the standard whole-body pick and place task."""
from pathlib import Path
import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

ROOT = Path(__file__).resolve().parents[3]

class PickAndPlaceEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array', 'human'], 'render_fps': 25}

    def __init__(self, render_mode=None, max_episode_steps=750, width=640, height=480, dynamics_profile="realdata_v1", wrist_images=False, camera_config=None):
        if render_mode not in [None, 'rgb_array', 'human']:
            raise ValueError('render_mode must be None, rgb_array or human')
        self.render_mode=render_mode
        self.model=mujoco.MjModel.from_xml_path(str(ROOT/'products/std_wholebody/mujoco/pick_and_place/scene.xml'))
        from bw_robo_sim.wrist_cameras import WristRGB, load_config
        self.camera_config=load_config(camera_config)
        self.wrist_cameras=WristRGB(self.model,self.camera_config)
        self.wrist_images=bool(wrist_images)
        self.data=mujoco.MjData(self.model)
        self.frame_skip=20
        self.max_episode_steps=max_episode_steps
        self.width,self.height=width,height
        self.renderer=None;self.viewer=None
        self.joint_ids=self.model.actuator_trnid[:,0].copy()
        self.qadr=self.model.jnt_qposadr[self.joint_ids]
        self.dadr=self.model.jnt_dofadr[self.joint_ids]
        self.ranges=self.model.actuator_ctrlrange.copy()
        self.arm_act=np.array([self.model.actuator(f'A_left_Degree{i}_joint').id for i in range(1,8)])
        self.finger_act=np.array([self.model.actuator(f'A_left_Degree{i}_joint').id for i in [8,9]])
        self.tcp_id=self.model.site('left_tcp').id
        self.cube_id=self.model.body('cube').id
        self.cube_qadr=self.model.joint('cube_free').qposadr[0]
        self.target_id=self.model.site('target').id
        self.action_space=spaces.Box(self.ranges[:,0].astype(np.float32),self.ranges[:,1].astype(np.float32),dtype=np.float32)
        # joint positions / velocities, cube pose, TCP position, target position
        self.observation_space=spaces.Dict({
            'observation':spaces.Box(-np.inf,np.inf,shape=(2*self.model.nu+10,),dtype=np.float64),
            'achieved_goal':spaces.Box(-np.inf,np.inf,shape=(3,),dtype=np.float64),
            'desired_goal':spaces.Box(-np.inf,np.inf,shape=(3,),dtype=np.float64)})
        if self.wrist_images:
            for role,camera in self.camera_config['cameras'].items():
                w,h=camera['resolution']
                self.observation_space.spaces['observation.images.'+role]=spaces.Box(0,255,shape=(h,w,3),dtype=np.uint8)
        self._load_home()
        self.servo=None
        self.dynamics_profile=dynamics_profile
        if dynamics_profile != 'baseline':
            from bw_robo_sim.control import EffectiveServo
            profile=ROOT/'products/std_wholebody/mujoco/calibration/realdata_v1.json' if dynamics_profile == 'realdata_v1' else dynamics_profile
            self.servo=EffectiveServo(self.model,self.qadr,self.dadr,profile)

    def _load_home(self):
        config=json.loads((ROOT/'products/std_wholebody/mujoco/pick_and_place/task.json').read_text())
        self.config=config
        self.home=np.array([config['home'].get(self.model.actuator(i).name,0.) for i in range(self.model.nu)])

    def _obs(self):
        obs={'observation':np.concatenate([self.data.qpos[self.qadr],self.data.qvel[self.dadr],self.data.qpos[self.cube_qadr:self.cube_qadr+7],self.data.site_xpos[self.tcp_id]]).copy(),
                'achieved_goal':self.data.xpos[self.cube_id].copy(),
                'desired_goal':self.model.site_pos[self.target_id].copy()+[0,0,.018]}
        if self.wrist_images:obs.update(self.wrist_cameras.images())
        return obs

    def _info(self):
        cube=self.data.xpos[self.cube_id]
        goal=self._obs()['desired_goal']
        speed=np.linalg.norm(self.data.qvel[self.model.joint('cube_free').dofadr[0]:][:3])
        released=bool(np.max(self.data.qpos[self.qadr[self.finger_act]])<.012)
        contact_names=set()
        for c in self.data.contact:
            names={self.model.geom(int(g)).name for g in [c.geom1,c.geom2]}
            if 'cube' in names: contact_names.update(names-{'cube'})
        contact_geoms=sorted(contact_names)
        contact_names={n.split('_part_')[0] if '_pad_' in n else n for n in contact_names}
        success=bool(np.linalg.norm(cube[:2]-goal[:2])<.035 and abs(cube[2]-goal[2])<.012 and speed<.05 and released)
        self.lifted=self.lifted or bool(cube[2]>.50)
        info={'is_success':success,'has_lifted':self.lifted,'cube_contacts':sorted(contact_names),'cube_contact_geoms':contact_geoms, 'elapsed_steps':self.elapsed}
        if self.wrist_images:info['wrist_cameras']=self.wrist_cameras.info()
        return info

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        options=options or {}
        unknown=set(options)-{'randomize'}
        if unknown: raise ValueError(f'Unknown reset options: {unknown}')
        mujoco.mj_resetData(self.model,self.data)
        self.data.qpos[self.qadr]=self.home
        self.data.ctrl[:]=self.home
        pos=np.array(self.config['cube_position'],dtype=float)
        if options.get('randomize',False):pos[:2]+=self.np_random.uniform(-.015,.015,size=2)
        self.data.qpos[self.cube_qadr:self.cube_qadr+3]=pos
        self.data.qpos[self.cube_qadr+3:self.cube_qadr+7]=[1,0,0,0]
        self.elapsed=0;self.lifted=False
        if self.servo:self.servo.reset(self.home)
        mujoco.mj_forward(self.model,self.data)
        if self.wrist_images:self.wrist_cameras.reset(self.data)
        if self.render_mode=='human': self.render()
        return self._obs(),self._info()

    def step(self,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(self.model.nu,) or not np.all(np.isfinite(action)):
            raise ValueError(f'action must contain {self.model.nu} finite joint targets')
        if np.any(action<self.ranges[:,0]) or np.any(action>self.ranges[:,1]):
            raise ValueError('joint position target outside configured actuator limits')
        if self.wrist_images:self.wrist_cameras.interval_frames=[]
        for _ in range(self.frame_skip):
            self._physics_step(action)
        self.elapsed+=1
        if not np.all(np.isfinite(self.data.qpos)):raise RuntimeError('non-finite simulation state')
        info=self._info()
        obs=self._obs()
        reward=float(info['is_success'])
        if self.render_mode=='human': self.render()
        return obs,reward,info['is_success'],self.elapsed>=self.max_episode_steps,info

    def _physics_step(self,action):
        self.data.ctrl[:]=action
        self.data.qfrc_applied[:]=0
        self.data.qfrc_applied[self.dadr]=self.data.qfrc_bias[self.dadr]
        if self.servo:self.servo.apply(self.data,action)
        mujoco.mj_step(self.model,self.data)
        if self.wrist_images:self.wrist_cameras.update(self.data)

    def capture_wrist_cameras(self):
        """Capture both configured RGB streams now, without advancing simulation."""
        return self.wrist_cameras.capture(self.data)

    def wrist_frames(self):
        """All 30-Hz frames from the latest reset/step; read before the next step."""
        import copy
        return copy.deepcopy(self.wrist_cameras.interval_frames)

    def render(self,camera='overview'):
        if self.render_mode=='human':
            if self.viewer is None:
                from mujoco import viewer as mjviewer
                self.viewer=mjviewer.launch_passive(self.model,self.data)
                self.viewer.cam.lookat[:]=[.3,.1,.6];self.viewer.cam.distance=2.2
                self.viewer.cam.azimuth=135;self.viewer.cam.elevation=-25
                self.viewer.opt.geomgroup[3]=0
            self.viewer.sync()
            return None
        if self.renderer is None:self.renderer=mujoco.Renderer(self.model,height=self.height,width=self.width)
        option=mujoco.MjvOption();option.geomgroup[3]=0
        self.renderer.update_scene(self.data,camera=camera,scene_option=option)
        return self.renderer.render().copy()

    def close(self):
        self.wrist_cameras.close()
        if self.renderer is not None:self.renderer.close();self.renderer=None
        if self.viewer is not None:self.viewer.close();self.viewer=None

    def solve_ik(self,position,initial=None,rotation=None):
        """Offline bounded damped least squares; leaves the live simulation untouched."""
        d=mujoco.MjData(self.model)
        d.qpos[:]=self.data.qpos
        act=self.arm_act;qadr=self.qadr[act];dadr=self.dadr[act]
        q=self.home[act].copy() if initial is None else np.array(initial,dtype=float)
        target_R=np.eye(3) if rotation is None else rotation
        jp=np.zeros((3,self.model.nv));jr=np.zeros_like(jp)
        best=(float('inf'),q.copy())
        for _ in range(500):
            d.qpos[qadr]=q;mujoco.mj_forward(self.model,d)
            R=d.site_xmat[self.tcp_id].reshape(3,3)
            pe=np.asarray(position)-d.site_xpos[self.tcp_id]
            re=.5*sum((np.cross(R[:,i],target_R[:,i]) for i in range(3)),np.zeros(3))
            err=np.r_[pe,.3*re]
            score=np.linalg.norm(err)
            if score<best[0]:best=(score,q.copy())
            if np.linalg.norm(pe)<.0005 and np.linalg.norm(R-target_R)<.015:return q
            mujoco.mj_jacSite(self.model,d,jp,jr,self.tcp_id)
            J=np.vstack([jp[:,dadr],.3*jr[:,dadr]])
            dq=J.T@np.linalg.solve(J@J.T+np.eye(6)*.00005,err)
            q=np.clip(q+np.clip(dq,-.08,.08),self.ranges[act,0]+.001,self.ranges[act,1]-.001)
        raise RuntimeError(f'IK unreachable at {position}; residual={best[0]:.5f}')
