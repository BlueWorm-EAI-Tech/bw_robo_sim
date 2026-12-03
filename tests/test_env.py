import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from bw_robo_sim import make

def test_gym_contract():
    env=make()
    try:check_env(env,skip_render_check=True)
    finally:env.close()

def test_registered_env_and_seed():
    env=gym.make('BW-StdWholebody-PickAndPlace-v0')
    try:
        a,_=env.reset(seed=42,options={'randomize':True})
        b,_=env.reset(seed=42,options={'randomize':True})
        np.testing.assert_array_equal(a['achieved_goal'],b['achieved_goal'])
        assert env.observation_space.contains(a)
    finally:env.close()

def test_invalid_actions_and_episode_limit():
    env=make(max_episode_steps=2)
    try:
        env.reset()
        with pytest.raises(ValueError):env.step(np.full(env.model.nu,np.nan))
        with pytest.raises(ValueError):env.step(np.zeros(3))
        with pytest.raises(ValueError):env.step(env.ranges[:,1]+1)
        assert not env.step(env.home)[3]
        assert env.step(env.home)[3]
    finally:env.close()

def test_headless_render():
    env=make(render_mode='rgb_array',width=320,height=240)
    try:
        env.reset()
        for camera in ['overview','front','left_wrist','right_wrist']:
            image=env.render(camera=camera)
            assert image.shape==(240,320,3)
            assert image.dtype==np.uint8 and image.std()>5
    finally:env.close()

def test_physical_pick_and_place():
    from bw_robo_sim.demo import run
    result=run(seed=7)
    assert result['success']
    assert result['max_cube_z']>.50
    assert {'left_pad_8','left_pad_9','table'}<=set(result['cube_contacts'])
