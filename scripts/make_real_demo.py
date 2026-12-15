"""Create licensed real-footage demonstration; never alters detector outputs.

Fault windows were selected after inspecting this clip (demonstration selection bias).
Geometric labels describe the deliberately unmasked regions, not exhaustive privacy truth.
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import ROOT, analyze, sha256
from scripts.make_demo import encode
from scripts.evaluate import evaluate

OUT = ROOT/'web/dist/real'
# Hand-checked face regions at the selected windows; no synthetic face changes.
# The first case includes a natural detector dropout and its four-frame tracking bound.
FAULTS = [
    dict(id='profile', name='A brief profile exposure', start_frame=12, end_frame=20,
         box=[164,150,135,180], object_id='foreground-left'),
    dict(id='front', name='A visible face loses its mask', start_frame=30, end_frame=36,
         box=[604,174,95,105], object_id='center-right'),
    dict(id='turn', name='Head turn interrupts detection', start_frame=51, end_frame=55,
         box=[310,166,58,91], object_id='center-left')]

# Conservative head masks hand-keyframed from the footage, including turned heads.
# They supplement model masks so the demo visibly returns to coverage after a fault.
HEAD_KEYS = {
 0:[[0,70,300,275],[270,150,115,125],[590,155,120,125],[710,155,250,280]],
 24:[[0,65,290,270],[275,150,120,125],[590,145,125,130],[710,160,250,290]],
 48:[[0,75,280,270],[275,145,125,135],[580,145,115,135],[710,210,250,300]],
 72:[[0,75,230,285],[235,175,115,135],[470,175,105,135],[695,240,265,290]],
 96:[[0,80,240,290],[210,190,115,125],[425,210,85,100],[675,295,285,245]],
 120:[[0,105,255,290],[210,225,115,130],[360,160,90,115],[720,330,240,210]],
 143:[[0,170,210,280],[295,270,120,125],[365,250,105,120],[745,325,215,215]]}

def head_boxes(index):
    keys=sorted(HEAD_KEYS); lo=max(k for k in keys if k<=index); hi=min(k for k in keys if k>=index)
    t=(index-lo)/max(1,hi-lo)
    return np.rint(np.array(HEAD_KEYS[lo])*(1-t)+np.array(HEAD_KEYS[hi])*t).astype(int).tolist()

def run():
    original = OUT/'original.mp4'
    probe=analyze(original,original)
    cap=cv2.VideoCapture(str(original))
    writer=cv2.VideoWriter(str(OUT/'redacted.avi'),cv2.VideoWriter_fourcc(*'MJPG'),12,(960,540))
    assert writer.isOpened()
    truth=dict(fps=12, frames=[], faults=FAULTS)
    for i,obs in enumerate(probe['frames']):
        ok,frame=cap.read(); assert ok
        red=frame.copy()
        for x,y,w,h in head_boxes(i):
            cv2.rectangle(red,(x,y),(x+w,y+h),(12,20,30),-1)
        # Actual detector + bounded tracker output forms the initial redactor.
        for a in obs['temporal']:
            x,y,w,h=a['box']; cv2.rectangle(red,(max(0,x-15),max(0,y-15)),(x+w+15,y+h+15),(12,20,30),-1)
        objects=[]
        for f in FAULTS:
            if f['start_frame']<=i<f['end_frame']:
                x,y,w,h=f['box']; red[y:y+h,x:x+w]=frame[y:y+h,x:x+w]
                objects.append(dict(object_id=f['object_id'],box=f['box'],exposed=True))
        truth['frames'].append(dict(index=i,scene='Licensed office meeting',objects=objects))
        writer.write(red)
    cap.release();writer.release();encode(OUT/'redacted.avi',OUT/'redacted.mp4')
    result=analyze(original,OUT/'redacted.mp4')
    result.update(title='Office meeting · catch the missing mask',
        media=dict(original='real/original.mp4',redacted='real/redacted.mp4'),
        scenes=[dict(name='Licensed office meeting · deliberately injected mask failures',start=0,end=12)],
        provenance='Ketut Subiyanto / Pexels 4630106. Licensed stock footage, trimmed to 12 seconds, resized to 960×540 at 12 fps, no audio. Four participants; no endorsement implied.',
        source_url='https://www.pexels.com/video/video-of-people-having-an-office-meeting-4630106/',
        license_url='https://www.pexels.com/license/',
        source_sha256=sha256(ROOT/'assets/office-meeting-pexels-4630106.mp4'),
        evaluation={m:evaluate(result,truth,m) for m in ['baseline','temporal']},
        evaluation_note='Selected demonstration, not a held-out benchmark. Three deliberate mask-removal intervals; 18 labeled region-frames. Locations were hand-checked after inspecting model behavior. Match IoU > 0.25. False flags below mean predictions outside these injected regions; they require visual adjudication because other natural redactor misses are not exhaustively labeled. No real-world accuracy claim.',
        injected_faults=FAULTS)
    # Show the large profile failure first, including its genuine flow recovery.
    feature=next(e for e in result['events'] if e['first_frame']==12 and 'optical_flow' in e['sources'])
    result['featured_event_id']=feature['id']
    result['featured_frame']=12
    # Lossless enlarged evidence crops use decoded pixels at the exact finding frame.
    for event in result['events']:
        first=event['first_frame']
        candidate=next(a for a in result['frames'][first]['temporal'] if a['flagged'] and a['track_id']==event['track_id'])
        x,y,w,h=candidate['box']; pad=12; x=max(0,x-pad);y=max(0,y-pad);w+=pad*2;h+=pad*2
        event['focus']={}
        for name,frame_index in [('original',first),('redacted',first),('before',first-1)]:
            path=original if name=='original' else OUT/'redacted.mp4'
            video=cv2.VideoCapture(str(path));video.set(cv2.CAP_PROP_POS_FRAMES,frame_index);ok,pixels=video.read();video.release();assert ok
            crop=pixels[y:min(540,y+h),x:min(960,x+w)]
            destination=f'{event["id"]}-{name}.png'
            cv2.imwrite(str(OUT/destination),crop)
            event['focus'][name]='real/'+destination
    result['limitations'] += [
        'Conservative hand-keyframed head masks supplement detector-assisted redaction. Only the 18 injected region-frames are scored; all-face privacy recall and precision are unknown.',
        'Fault timing was selected after observing the detector. This demonstrates behavior and is not an unbiased performance estimate.',
        'A profile or back of a head may remain identifying; the geometric score does not adjudicate recognizability.',
        'Tracking is limited to four missed frames and can drift; no detector confidence or boxes were fabricated.']
    (OUT/'analysis.json').write_text(json.dumps(result),encoding='utf-8')
    (OUT/'data.js').write_text('window.REDACTIQ_REAL = '+json.dumps(result)+';\n',encoding='utf-8')
    (ROOT/'reports/real_ground_truth.json').write_text(json.dumps(truth,indent=2),encoding='utf-8')
    (ROOT/'reports/real_evaluation.json').write_text(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2),encoding='utf-8')
    print(json.dumps(dict(evaluation=result['evaluation'],events=result['events'],performance=result['performance']),indent=2))

if __name__=='__main__': run()
