import json
from pathlib import Path
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from bw_robo_sim import make
from bw_robo_sim.sysid import split_for, task_group, JOINTS

def test_task_split_has_no_episode_leakage():
    names=['same_task_20261002_100000_ep001','same_task_20261002_101000_ep002']
    assert task_group(names[0])==task_group(names[1])=='same_task'
    assert split_for(names[0])==split_for(names[1])

def test_review_manifest_does_not_cross_task_splits():
    from bw_robo_sim.sysid import PROFILE_DIR
    review=json.loads((PROFILE_DIR/'review_manifest.json').read_text())
    groups={s:set() for s in ['train','validation','test']}
    for row in review['rows']:
        if row['accepted']:
            assert row['split']==split_for(row['episode'])
            groups[row['split']].add(row['group'])
    assert not groups['train']&groups['validation']
    assert not groups['train']&groups['test']
    assert not groups['validation']&groups['test']
    assert review['environment_camera_used'] is False

def test_delayed_servo_preserves_state_and_limits_force():
    env=make(dynamics_profile='baseline')
    from bw_robo_sim.control import EffectiveServo
    config={'schema_version':1,'kind':'effective_closed_loop_v1', 'joints':{
        JOINTS[0]:{'wn_rad_s':20,'damping_ratio':1,'bias_rad':0,'delay_s':.004}}}
    try:
        env.reset()
        servo=EffectiveServo(env.model,env.qadr,env.dadr,config)
        servo.reset(env.home)
        action=env.home.copy();act=env.model.actuator(JOINTS[0]).id
        action[act]+=.1
        q=env.data.qpos.copy()
        servo.apply(env.data,action)
        torque_1=env.data.qfrc_applied[env.dadr[act]]
        servo.apply(env.data,action)
        torque_2=env.data.qfrc_applied[env.dadr[act]]
        servo.apply(env.data,action)
        torque_3=env.data.qfrc_applied[env.dadr[act]]
        np.testing.assert_array_equal(q,env.data.qpos)
        assert torque_1==pytest.approx(torque_2)
        assert torque_3>torque_2
        action[act]+=100
        for _ in range(3):servo.apply(env.data,action)
        assert servo.clipped_steps>0
        force=env.data.qfrc_applied[env.dadr[act]]
        assert env.model.actuator_forcerange[act,0]<=force<=env.model.actuator_forcerange[act,1]
    finally:env.close()

def test_profile_gym_contract_and_deterministic_reset():
    env=make(dynamics_profile='realdata_v1')
    try:
        check_env(env,skip_render_check=True)
        env.reset(seed=3)
        first=env.step(env.home)[0]['observation']
        env.reset(seed=3)
        second=env.step(env.home)[0]['observation']
        np.testing.assert_array_equal(first,second)
        assert env.servo is not None
    finally:env.close()

def test_invalid_profile_rejected():
    config={'schema_version':1,'kind':'effective_closed_loop_v1','joints':{
        JOINTS[0]:{'wn_rad_s':-1,'damping_ratio':1,'bias_rad':0,'delay_s':0}}}
    with pytest.raises(ValueError,match='Invalid or unstable'):
        make(dynamics_profile=config)

def test_calibrated_physical_grasp():
    from bw_robo_sim.demo import run
    result=run(seed=11,dynamics_profile='realdata_v1')
    assert result['success']
    assert {'left_pad_8','left_pad_9','table'}<=set(result['cube_contacts'])
