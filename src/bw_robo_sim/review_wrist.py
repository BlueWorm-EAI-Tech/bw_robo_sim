"""Recreate paired wrist review sheets. Never reads the environment video."""
from pathlib import Path
import argparse
import json
import subprocess
import tempfile
from PIL import Image, ImageDraw
from bw_robo_sim.sysid import ROOT, PROFILE_DIR

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('/home/szw-bot1/mantis_data/wholebody'))
    p.add_argument('--manifest',type=Path,default=PROFILE_DIR/'review_manifest.json')
    p.add_argument('--output',type=Path,default=ROOT/'evidence/wrist_review_reproduced')
    p.add_argument('--accepted-only',action='store_true')
    args=p.parse_args();review=json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for entry in review['rows']:
        if args.accepted_only and not entry['accepted']:continue
        canvas=Image.new('RGB',(1600,120),'white');draw=ImageDraw.Draw(canvas)
        label=f"#{entry['review_id']} {entry['split']} | {'accepted' if entry['accepted'] else 'excluded'} | {entry['episode']} | start={entry['start']}"
        draw.text((3,1),label,fill='black')
        for si,side in enumerate(['left','right']):
            video=next((args.data/entry['episode']/f'videos/observation.images.{side}_wrist_cam').rglob('*.mp4'))
            with tempfile.TemporaryDirectory(prefix='bw-wrist-review-') as tmp:
                selector='+'.join('eq(n'+chr(92)+','+str(offset)+')' for offset in review['sampling_offsets'])
                command=['ffmpeg','-nostdin','-loglevel','error','-ss',str(entry['start']/30),'-i',str(video),
                         '-vf',f'select={selector},scale=160:90','-vsync','0','-frames:v','5',str(Path(tmp)/'%02d.png')]
                subprocess.run(command,check=True)
                images=sorted(Path(tmp).glob('*.png'))
                if len(images)!=5:raise RuntimeError(f'Insufficient video frames in {video}')
                for ti,(file,offset) in enumerate(zip(images,review['sampling_offsets'])):
                    with Image.open(file) as im:canvas.paste(im,((si*5+ti)*160,30))
                    draw.text(((si*5+ti)*160+3,15),f'{side} +{offset}/30s',fill='black')
        rows.append(canvas)
    for page in range((len(rows)+5)//6):
        image=Image.new('RGB',(1600,720),'white')
        for row,canvas in enumerate(rows[page*6:(page+1)*6]):image.paste(canvas,(0,row*120))
        image.save(args.output/f'review_{page+1:02d}.jpg')
    print(f'Wrote {len(rows)} paired wrist review rows to {args.output}')

if __name__=='__main__':main()
