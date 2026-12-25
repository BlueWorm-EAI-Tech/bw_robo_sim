import mujoco
import numpy as np
import pytest
from bw_robo_sim import make
from bw_robo_sim.wrist_cameras import load_config, camera_xml, WristRGB


def test_rgb_cadence_observation_and_physics_isolation():
    env, reference = make(wrist_images=True), make()
    try:
        obs, _ = env.reset(seed=7)
        reference.reset(seed=7)
        packets = env.wrist_frames()
        for step in range(25):
            a = env.home.copy()
            a[env.arm_act[0]] += .03 * (step+1) / 25
            obs, _, _, _, info = env.step(a)
            reference.step(a)
            packets.extend(env.wrist_frames())
        assert env.observation_space.contains(obs)
        assert len(packets) == 31  # t=0 through t=1 at 30 Hz, not 25 Hz.
        assert [p['frame_index'] for p in packets] == list(range(31))
        for i, packet in enumerate(packets):
            assert packet['scheduled_timestamp_s'] == pytest.approx(i/30)
            assert -1e-10 <= packet['timestamp_s']-i/30 < .002+1e-10
            expected = {'observation.images.' + r: tuple(c['resolution'][::-1]) + (3,)
                        for r, c in env.camera_config['cameras'].items()}
            assert set(packet['images']) == set(expected)
            for key, image in packet['images'].items():
                assert image.shape == expected[key] and image.dtype == np.uint8
                assert image.std() > 5 or key == 'observation.images.env_cam'  # env_cam is nearly black while head pitch is 0
        np.testing.assert_allclose(env.data.qpos,reference.data.qpos,atol=1e-12,rtol=0)
        np.testing.assert_allclose(env.data.qvel,reference.data.qvel,atol=1e-12,rtol=0)
        # Returned frames/observations cannot mutate the cached sensor state.
        packets[-1]['images']['observation.images.left_wrist_cam'][:] = 0
        assert env.wrist_frames()[-1]['images']['observation.images.left_wrist_cam'].std() > 5
        first_pose = np.array(packets[0]['cameras']['left_wrist_cam']['world_from_optical'])
        last_pose = np.array(info['wrist_cameras']['cameras']['left_wrist_cam']['world_from_optical'])
        assert np.linalg.norm(first_pose-last_pose) > .001
        obs2, info2 = env.reset(seed=7)
        assert info2['wrist_cameras']['frame_index'] == 0
        assert len(env.wrist_frames()) == 1
    finally:
        env.close()
        reference.close()


def test_configurable_intrinsics_and_mount_project_correctly():
    config = load_config()
    # Independent raster test for unequal focal lengths and off-center principal
    # points. No shared projection helper is used for the expected pixel.
    for camera in config['cameras'].values():
        camera['K'] = [[250,0,213],[0,260,149],[0,0,1]]
        camera['mount']['position_m'] = [.02,-.01,0]
        camera['mount']['quaternion_wxyz'] = [1,0,0,0]
    import xml.etree.ElementTree as ET
    root = ET.fromstring('<mujoco><visual><global offwidth="640" offheight="360"/><headlight ambient="1 1 1" diffuse="0 0 0"/></visual><worldbody><geom type="sphere" pos=".12 .04 -1" size=".01" rgba="1 0 0 1"/></worldbody></mujoco>')
    for camera in load_config()['cameras'].values():
        body = ET.SubElement(root.find('worldbody'),'body',name=camera['mount']['parent_body'])
        ET.SubElement(body,'camera',**camera_xml(camera))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    sensors = WristRGB(model,load_config(config))
    try:
        packet = sensors.capture(data)
        for role in config['cameras']:
            im = packet['images']['observation.images.'+role]
            v,u = np.where((im[:,:,0]>100)&(im[:,:,1]<50))
            assert u.mean() == pytest.approx(213+250*.1,abs=.75)
            assert v.mean() == pytest.approx(149-260*.05,abs=.75)
            T=np.asarray(packet['cameras'][role]['world_from_optical'])
            np.testing.assert_allclose(T[:3,3],[.02,-.01,0])
            np.testing.assert_allclose(T[:3,:3],np.diag([1,-1,-1]))
    finally:
        sensors.close()


def test_bad_camera_calibration_rejected():
    c=load_config()
    c['cameras']['left_wrist_cam']['K'][0][0]=-1
    with pytest.raises(ValueError,match='K'):load_config(c)
    c=load_config()
    c['cameras']['right_wrist_cam']['distortion_coefficients'][0]=.1
    with pytest.raises(ValueError,match='distortion'):load_config(c)


def test_runtime_mount_override_preserves_other_camera():
    c=load_config()
    c['cameras']['left_wrist_cam']['mount']['position_m'][0]+=.02
    env=make(camera_config=c)
    try:
        env.reset()
        left=env.model.camera('left_wrist').id
        right=env.model.camera('right_wrist').id
        np.testing.assert_allclose(env.model.cam_pos[left],[.04102738+.02,0,.07515224])
        np.testing.assert_allclose(env.model.cam_pos[right],[.04102738,0,.07515224])
        assert 'observation.images.left_wrist_cam' not in env.observation_space.spaces
    finally:env.close()


def test_env_camera_role_and_observation_keys():
    config = load_config()
    assert 'env_cam' in config['cameras']
    assert config['cameras']['env_cam']['mount']['parent_body'] == 'H_Degree3_link'
    assert config['cameras']['env_cam']['resolution'] == [640, 360]
    env = make(wrist_images=True)
    try:
        obs, _ = env.reset(seed=0)
        for key in ('observation.images.env_cam', 'observation.images.left_wrist_cam',
                    'observation.images.right_wrist_cam'):
            assert key in obs
        assert obs['observation.images.env_cam'].shape == (360, 640, 3)
        assert obs['observation.images.left_wrist_cam'].shape == (270, 480, 3)
        i = env.model.camera('env_cam').id
        assert env.model.cam_bodyid[i] == env.model.body('H_Degree3_link').id
    finally:
        env.close()
    # Older two-camera configs remain valid.
    two = load_config()
    del two['cameras']['env_cam']
    assert set(load_config(two)['cameras']) == {'left_wrist_cam', 'right_wrist_cam'}
