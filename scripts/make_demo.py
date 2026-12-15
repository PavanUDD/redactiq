"""Generate a small, reproducible fixture; faults are declared independently of predictions."""
import json
import math
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline import ROOT, Detector, sha256

FPS, W, H, LENGTH = 12, 640, 360, 36
SCENES = [
    ('Clean coverage', 'control', []),
    ('Brief exposure', 'brief', [(15,16)]),
    ('Occlusion interruption', 'occlusion', [(15,18)]),
    ('Motion blur', 'motion', [(15,18)]),
    ('Multiple moving subjects', 'multiple', [(12,21)]),
    ('Poor lighting', 'dark', [(15,18)]),
    ('Small face', 'small', [(10,22)]),
    ('Tracking interruption', 'gap', [(13,19)])]


def encode(src, dst):
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(src),'-an','-c:v','libx264',
                    '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],check=True)
    src.unlink()


def build():
    out=ROOT/'web'/'dist'/'demo'; out.mkdir(parents=True,exist_ok=True)
    image=cv2.imread(str(ROOT/'assets'/'astronaut.png'))
    if image is None:
        raise RuntimeError('Run scripts/fetch_assets.py first.')
    # Manually selected source face rectangle: x176,y63,w95,h115.
    # Crop offset x140,y40; these coordinates never come from YuNet outputs.
    portrait=image[40:200,140:310].copy()
    writers=[cv2.VideoWriter(str(out/f'{n}.avi'),cv2.VideoWriter_fourcc(*'MJPG'),FPS,(W,H)) for n in ['original','redacted','natural']]
    if not all(w.isOpened() for w in writers): raise RuntimeError('MJPG writer unavailable')
    detector=Detector(); annotations=[]; scenes=[]; injected=[]
    for s,(name,kind,faults) in enumerate(SCENES):
        scenes.append(dict(name=name,kind=kind,start=s*LENGTH/FPS,end=(s+1)*LENGTH/FPS))
        for start,end in faults:
            injected.append(dict(id=f'fault-{s}',scene=name,start_frame=s*LENGTH+start,
                                 end_frame=s*LENGTH+end,object_id=f'{s}-0',kind=kind))
        for f in range(LENGTH):
            idx=s*LENGTH+f
            frame=np.full((H,W,3),(38+s*3,30,23+s*2),dtype=np.uint8)
            for yy in range(65,H,40): cv2.line(frame,(0,yy),(W,yy),(56,46,36),1)
            cv2.putText(frame,name,(22,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(215,224,235),1,cv2.LINE_AA)
            cv2.putText(frame,'SYNTHETIC MOTION / NASA PUBLIC-DOMAIN PORTRAIT',(22,H-15),cv2.FONT_HERSHEY_SIMPLEX,.36,(150,159,172),1,cv2.LINE_AA)
            truths=[]
            for person in range(2 if kind=='multiple' else 1):
                scale=.22 if kind=='small' else .98
                patch=cv2.resize(portrait,None,fx=scale,fy=scale)
                if kind=='dark': patch=(patch.astype(float)*.19).astype(np.uint8)
                if kind=='motion' and 15<=f<18:
                    kernel=np.zeros((19,19),np.float32); kernel[9,:]=1/19
                    patch=cv2.filter2D(patch,-1,kernel)
                if kind=='occlusion' and 15<=f<18:
                    cv2.rectangle(patch,(int(28*scale),int(48*scale)),(int(140*scale),int(79*scale)),(32,32,32),-1)
                if kind=='gap' and 13<=f<19:
                    patch=cv2.GaussianBlur(patch,(25,25),0)
                px=int(80+f*3+person*250); py=int(98+12*math.sin(f*.13+person))
                ph,pw=patch.shape[:2]; frame[py:py+ph,px:px+pw]=patch
                box=[int(px+36*scale),int(py+23*scale),int(95*scale),int(115*scale)]
                exposed=person==0 and any(a<=f<b for a,b in faults)
                truths.append(dict(object_id=f'{s}-{person}',box=box,exposed=exposed))
            redacted=frame.copy()
            for truth in truths:
                if not truth['exposed']:
                    x,y,w,h=truth['box']; cv2.rectangle(redacted,(x-8,y-8),(x+w+8,y+h+8),(8,12,18),-1)
            natural=frame.copy()
            for d in detector.detect(frame):
                x,y,w,h=d['box']; cv2.rectangle(natural,(x-10,y-10),(x+w+10,y+h+10),(8,12,18),-1)
            for writer,im in zip(writers,[frame,redacted,natural]): writer.write(im)
            annotations.append(dict(index=idx,scene=name,objects=truths))
    for writer in writers: writer.release()
    for name in ['original','redacted','natural']: encode(out/f'{name}.avi',out/f'{name}.mp4')
    truth=dict(fps=FPS,scenes=scenes,frames=annotations,faults=injected,
               provenance='Synthetic moving crops of the NASA Eileen Collins public-domain portrait. One identity; not representative bodycam footage.',
               source_image_sha256=sha256(ROOT/'assets'/'astronaut.png'),
               manual_face_rectangle=[176,63,95,115],seed='deterministic; no random operations')
    (ROOT/'reports'/'ground_truth.json').write_text(json.dumps(truth,indent=2),encoding='utf-8')
    print(f'Created {len(annotations)} frames at {FPS} fps, {len(injected)} injected fault events.')

if __name__=='__main__': build()
