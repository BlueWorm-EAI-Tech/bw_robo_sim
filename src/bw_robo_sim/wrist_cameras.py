"""Configurable robot RGB pinhole cameras (wrist + head env); no hardware access."""
import copy
import json
from pathlib import Path

import mujoco
import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'products/std_wholebody/assets/sensors/wrist_d405.json'
# Both wrist roles are required. env_cam (head D435i on H_Degree3_link) is optional so that
# older two-camera configs and --camera-config overrides keep working.
ROLES = ('left_wrist_cam', 'right_wrist_cam')
OPTIONAL_ROLES = ('env_cam',)
# Public camera aliases: role -> MuJoCo <camera name>.
MUJOCO_CAMERA_NAMES = {
    'left_wrist_cam': 'left_wrist',
    'right_wrist_cam': 'right_wrist',
    'env_cam': 'env_cam',
}


def load_config(source=None):
    config = copy.deepcopy(source) if isinstance(source, dict) else json.loads(Path(source or DEFAULT_CONFIG).read_text())
    roles = set(config.get('cameras', {}))
    if (config.get('schema_version') != 1 or not set(ROLES) <= roles
            or not roles <= set(ROLES) | set(OPTIONAL_ROLES)):
        raise ValueError('Camera config requires schema_version=1, both wrist roles, and optionally env_cam')
    fps = config.get('fps', 0)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Camera fps must be finite and positive')
    for role, camera in config['cameras'].items():
        w, h = camera['resolution']
        if any(type(v) is not int or v <= 0 for v in (w, h)):
            raise ValueError('Camera resolution must contain positive integers')
        K = np.asarray(camera['K'], dtype=float)
        if K.shape != (3, 3) or not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError('Invalid camera K')
        if not np.allclose(K[2], [0, 0, 1]) or K[0, 1] != 0 or K[1, 0] != 0:
            raise ValueError('Only zero-skew pinhole K is supported')
        if any(float(v) != 0 for v in camera.get('distortion_coefficients', [])):
            raise ValueError('Lens distortion is not simulated; use rectified intrinsics')
        pose = camera['mount']
        p, q = np.asarray(pose['position_m']), np.asarray(pose['quaternion_wxyz'])
        if p.shape != (3,) or q.shape != (4,) or not np.all(np.isfinite(np.r_[p, q])) or not np.isclose(np.linalg.norm(q), 1):
            raise ValueError('Mount requires finite position and unit quaternion')
        if camera['mujoco_camera'] != MUJOCO_CAMERA_NAMES[role]:
            raise ValueError('Camera names must preserve the public camera aliases')
        if camera.get('image_key', 'observation.images.' + role) != 'observation.images.' + role:
            raise ValueError('image_key must be observation.images.<role>')
    return config


def camera_xml(camera):
    """MuJoCo principalpixel is an offset, not the absolute CV principal point."""
    w, h = camera['resolution']
    K = np.asarray(camera['K'])
    pose = camera['mount']
    return dict(name=camera['mujoco_camera'], pos=' '.join(map(str, pose['position_m'])),
                quat=' '.join(map(str, pose['quaternion_wxyz'])),
                resolution=f'{w} {h}', sensorsize=f'{w * 1e-5} {h * 1e-5}',
                focalpixel=f'{K[0,0]} {K[1,1]}',
                principalpixel=f'{(w-1)/2-K[0,2]} {K[1,2]-(h-1)/2}')


class WristRGB:
    def __init__(self, model, config):
        self.model, self.config = model, config
        self.renderers = {}
        self.latest = None
        self.interval_frames = []
        self.next_frame = 0
        if config['fps'] > 1 / model.opt.timestep:
            raise ValueError('Camera fps cannot exceed physics frequency')
        for camera in config['cameras'].values():
            i = model.camera(camera['mujoco_camera']).id
            if model.cam_bodyid[i] != model.body(camera['mount']['parent_body']).id:
                raise ValueError('Camera parent body differs from scene; rebuild assets')
            w, h = camera['resolution']
            if w > model.vis.global_.offwidth or h > model.vis.global_.offheight:
                raise ValueError('Camera resolution exceeds scene offscreen framebuffer')
            K = np.asarray(camera['K'])
            model.cam_resolution[i] = [w, h]
            model.cam_sensorsize[i] = [w * 1e-5, h * 1e-5]
            model.cam_intrinsic[i] = [K[0,0]*1e-5, K[1,1]*1e-5,
                                      ((w-1)/2-K[0,2])*1e-5, (K[1,2]-(h-1)/2)*1e-5]
            model.cam_pos[i] = camera['mount']['position_m']
            model.cam_quat[i] = camera['mount']['quaternion_wxyz']

    def capture(self, data):
        # mj_step leaves derived poses at the previous integration stage.
        # Forward a private state so acquisition cannot change live dynamics.
        snapshot = mujoco.MjData(self.model)
        snapshot.qpos[:] = data.qpos
        snapshot.qvel[:] = data.qvel
        snapshot.time = data.time
        mujoco.mj_forward(self.model, snapshot)
        images, cameras = {}, {}
        option = mujoco.MjvOption()
        option.geomgroup[3] = 0
        option.sitegroup[:] = 0  # Task/TCP debug markers are not real sensor content.
        for role, camera in self.config['cameras'].items():
            w, h = camera['resolution']
            if role not in self.renderers:
                self.renderers[role] = mujoco.Renderer(self.model, height=h, width=w)
            renderer = self.renderers[role]
            renderer.update_scene(snapshot, camera=camera['mujoco_camera'], scene_option=option)
            images['observation.images.' + role] = renderer.render().copy()
            i = self.model.camera(camera['mujoco_camera']).id
            # CV optical frame: +X right, +Y down, +Z forward.
            T = np.eye(4)
            T[:3, :3] = snapshot.cam_xmat[i].reshape(3, 3) @ np.diag([1, -1, -1])
            T[:3, 3] = snapshot.cam_xpos[i]
            cameras[role] = dict(K=copy.deepcopy(camera['K']), resolution=[w, h],
                                 world_from_optical=T.tolist(),
                                 intrinsics_status=camera['intrinsics_status'],
                                 extrinsics_status=camera['mount']['status'])
        return dict(images=images, cameras=cameras, timestamp_s=float(data.time))

    def reset(self, data):
        self.latest = None
        self.interval_frames = []
        self.next_frame = 0
        self.update(data)

    def update(self, data):
        scheduled = self.next_frame / self.config['fps']
        if data.time + 1e-10 >= scheduled:
            self.latest = self.capture(data)
            self.latest.update(frame_index=self.next_frame, scheduled_timestamp_s=scheduled)
            self.interval_frames.append(self.latest)
            self.next_frame += 1

    def images(self):
        return {key: value.copy() for key, value in self.latest['images'].items()}

    def info(self):
        return copy.deepcopy({key: value for key, value in self.latest.items() if key != 'images'})

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()
