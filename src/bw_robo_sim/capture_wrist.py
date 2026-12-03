"""Export paired simulated wrist RGB samples without starting any hardware."""
import argparse
import json
from pathlib import Path

from PIL import Image
from bw_robo_sim import make


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('evidence/wrist_d405/capture'))
    parser.add_argument('--steps',type=int,default=25,help='25 control steps = 1 simulated second')
    parser.add_argument('--camera-config',type=Path)
    args=parser.parse_args()
    if args.steps<0:parser.error('--steps must be nonnegative')
    env=make(wrist_images=True,camera_config=args.camera_config)
    args.output.mkdir(parents=True,exist_ok=True)
    records=[]
    try:
        env.reset(seed=0)
        def save():
            for packet in env.wrist_frames():
                row={k:v for k,v in packet.items() if k!='images'}
                row['files']={}
                for key,rgb in packet['images'].items():
                    role=key.split('.')[-1]
                    name=f'{role}_{packet["frame_index"]:06d}.png'
                    Image.fromarray(rgb).save(args.output/name)
                    row['files'][key]=name
                records.append(row)
        save()
        for _ in range(args.steps):
            env.step(env.home)
            save()
        (args.output/'frames.json').write_text(json.dumps(records,indent=2)+'\n')
        (args.output/'camera_config.json').write_text(json.dumps(env.camera_config,indent=2)+'\n')
        print(f'Saved {len(records)} synchronized RGB pairs through simulation time {env.data.time:.3f}s to {args.output}')
    finally:env.close()


if __name__=='__main__':main()
