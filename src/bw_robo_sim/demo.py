"""Physical contact-only pick and place demonstration (no weld/teleport)."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from bw_robo_sim import make

# Grasp/place TCP sits slightly above object centers so Degree6/7 collision
# hulls clear the table top while finger pads still reach the cube.
GRASP_Z_CLEAR = 0.025
PLACE_Z_CLEAR = 0.025

def run(viewer=False, output=None, seed=0, dynamics_profile="realdata_v1"):
    env = make(render_mode='human' if viewer else 'rgb_array', dynamics_profile=dynamics_profile,
               width=960, height=720)
    frames = []
    phase_frames = {}
    trace = []
    contacts = set()
    max_z = 0
    phase_marks = {}
    camera_renderers = {}
    panel = None
    camera_shots = {}
    overview_renderer = None

    def overview_frame():
        nonlocal overview_renderer
        # human viewer render() returns None; keep file output on an offscreen renderer.
        if env.render_mode != 'human':
            return env.render()
        import mujoco
        if overview_renderer is None:
            overview_renderer = mujoco.Renderer(env.model, height=env.height, width=env.width)
        option = mujoco.MjvOption()
        option.geomgroup[3] = 0
        overview_renderer.update_scene(env.data, camera='overview', scene_option=option)
        return overview_renderer.render().copy()
    from bw_robo_sim.camera_panel import render_camera_views, compose_collage, CameraPanel
    try:
        obs, _ = env.reset(seed=seed)
        if viewer:
            panel = CameraPanel()
        views = render_camera_views(env.model, env.data, camera_renderers)
        camera_shots['home'] = compose_collage(views)
        if panel is not None:
            panel.update(views)
        cube = obs['achieved_goal']
        goal = obs['desired_goal']
        # Hover clear of the table/objects; derived from goals so layout edits keep working.
        hover = float(max(cube[2], goal[2]) + 0.12)
        cmd = env.home.copy()
        q = cmd[env.arm_act].copy()

        def move(pos, grip, steps, label):
            nonlocal cmd, q, max_z
            if pos is not None:
                q = env.solve_ik(pos, initial=q)
            target = cmd.copy()
            target[env.arm_act] = q
            target[env.finger_act] = grip
            start = cmd.copy()
            phase_marks[label] = {'start_step': env.elapsed, 'target_pos': None if pos is None else list(map(float, pos)), 'grip': float(grip)}
            # Lift is captured at the end of the phase, when the cube is fully raised.
            # Other phases keep the mid-phase snapshot.
            shot = steps - 1 if label == 'lift' else steps // 2
            for k in range(steps):
                tick = time.monotonic()
                a = (k + 1) / steps
                a = a * a * (3 - 2 * a)
                obs, _, _, _, info = env.step(start + (target - start) * a)
                max_z = max(max_z, float(obs['achieved_goal'][2]))
                contacts.update(info['cube_contacts'])
                trace.append({
                    'phase': label,
                    'cube': obs['achieved_goal'].tolist(),
                    'tcp': env.data.site_xpos[env.tcp_id].tolist(),
                    'contacts': info['cube_contacts'],
                    'is_success': bool(info['is_success']),
                    'has_lifted': bool(info['has_lifted']),
                })
                if output and k % 3 == 0:
                    frames.append(Image.fromarray(overview_frame()))
                if output and k == shot:
                    phase_frames[label] = Image.fromarray(overview_frame())
                if viewer:
                    views = render_camera_views(env.model, env.data, camera_renderers)
                    if panel is not None:
                        panel.update(views)
                    if label not in camera_shots and k == shot:
                        camera_shots[label] = compose_collage(views)
                    time.sleep(max(0, .04 - (time.monotonic() - tick)))
                elif output and label not in camera_shots and k == shot:
                    camera_shots[label] = compose_collage(render_camera_views(env.model, env.data, camera_renderers))
            cmd = target
            phase_marks[label]['end_step'] = env.elapsed
            phase_marks[label]['cube'] = obs['achieved_goal'].tolist()
            phase_marks[label]['tcp'] = env.data.site_xpos[env.tcp_id].tolist()
            if pos is not None:
                phase_marks[label]['tcp_error'] = float(np.linalg.norm(env.data.site_xpos[env.tcp_id] - np.asarray(pos)))

        move([cube[0], cube[1], hover], 0, 45, 'approach')
        move([cube[0], cube[1], cube[2] + 0.025], 0, 60, 'descend')
        move(None, 0.041, 50, 'grasp')
        move([cube[0], cube[1], hover], 0.041, 70, 'lift')
        move([goal[0], goal[1], hover], 0.041, 90, 'transfer')
        # Long place so realdata servo settles with the cube already on the plate
        # before this phase ends (do not hide placement in a later hold).
        move([goal[0], goal[1], goal[2] + 0.025], 0.041, 120, 'place')
        move(None, 0.041, 40, 'hold')
        move(None, 0, 45, 'release')
        move([goal[0], goal[1], hover + .01], 0, 60, 'retreat')
        move(None, 0, 40, 'settle')
        info = env._info()
        result = {
            'dynamics_profile': dynamics_profile,
            'seed': seed,
            'success': bool(info['is_success'] and info['has_lifted']),
            'has_lifted': info['has_lifted'],
            'max_cube_z': max_z,
            'final_cube': env._obs()['achieved_goal'].tolist(),
            'goal': goal.tolist(),
            'hover_z': hover,
            'grasp_z_clear': GRASP_Z_CLEAR,
            'place_z_clear': PLACE_Z_CLEAR,
            'home_C_joint': float(env.home[env.model.actuator('C_joint').id]),
            'cube_contacts': sorted(contacts),
            'steps': env.elapsed,
            'phases': phase_marks,
            'mujoco_version': __import__('mujoco').__version__,
        }
        if output:
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            (output / 'trace.json').write_text(json.dumps(trace) + '\n')
            Image.fromarray(overview_frame()).save(output / 'final.png')
            views = render_camera_views(env.model, env.data, camera_renderers)
            camera_shots['final'] = compose_collage(views)
            camera_shots['home'].save(output / 'cameras_home.png')
            camera_shots['final'].save(output / 'cameras_final.png')
            if 'lift' in camera_shots:
                camera_shots['lift'].save(output / 'cameras_lift.png')
            for label, im in phase_frames.items():
                im.save(output / f'phase_{label}.png')
            if frames:
                frames[0].save(output / 'demo.gif', save_all=True, append_images=frames[1:], duration=120, loop=0)
                try:
                    import imageio.v2 as imageio
                    mp4 = output / 'demo.mp4'
                    imageio.mimsave(mp4, [np.asarray(f) for f in frames], fps=8)
                    result['mp4'] = str(mp4)
                except Exception as exc:
                    result['mp4_error'] = str(exc)
            (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
        return result
    finally:
        if panel is not None:
            panel.close()
        for renderer in camera_renderers.values():
            renderer.close()
        if overview_renderer is not None:
            overview_renderer.close()
        env.close()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--viewer', action='store_true')
    p.add_argument('--output', type=Path)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dynamics-profile', choices=['baseline', 'realdata_v1'], default='realdata_v1')
    args = p.parse_args()
    if not run(args.viewer, args.output, args.seed, args.dynamics_profile)['success']:
        raise SystemExit('Physical pick and place failed')

if __name__ == '__main__':
    main()
