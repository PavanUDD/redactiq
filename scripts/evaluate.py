"""Measure real pipeline output against independent geometric fixture labels."""
import json
import sys
from pathlib import Path
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline import ROOT, analyze, iou, union_seconds, coverage_signal


def evaluate(result, truth, mode):
    tp=fn=fp=neg=0; scenes={}
    for gt,fr in zip(truth['frames'],result['frames']):
        stat=scenes.setdefault(gt['scene'],dict(tp=0,fn=0,fp=0,exposed_object_frames=0))
        flags=[a for a in fr[mode] if a['flagged']]
        for obj in gt['objects']:
            hit=any(iou(obj['box'],a['box'])>.25 for a in flags)
            if obj['exposed']:
                tp+=int(hit); fn+=int(not hit)
                stat['tp']+=int(hit); stat['fn']+=int(not hit); stat['exposed_object_frames']+=1
            else: neg+=1
        for flag in flags:
            if not any(o['exposed'] and iou(o['box'],flag['box'])>.25 for o in gt['objects']):
                fp+=1; stat['fp']+=1
    caught=0
    for event in truth['faults']:
        if any(any(a['flagged'] and iou(a['box'],o['box'])>.25 for a in result['frames'][i][mode]
                   for o in truth['frames'][i]['objects'] if o['object_id']==event['object_id'])
               for i in range(event['start_frame'],event['end_frame'])): caught+=1
    events=result['events' if mode=='temporal' else 'baseline_events']
    return dict(exposed_object_frames=tp+fn,true_positive_object_frames=tp,missed_object_frames=fn,
                false_positive_predictions=fp,recall=round(tp/max(1,tp+fn),4),
                event_recall=round(caught/max(1,len(truth['faults'])),4),events_caught=caught,
                ground_truth_events=len(truth['faults']),alert_segments=len(events),
                review_seconds=union_seconds(events),review_fraction=round(union_seconds(events)/result['duration_seconds'],4),
                by_scene=scenes)


def run():
    demo=ROOT/'web'/'dist'/'demo'
    truth=json.loads((ROOT/'reports'/'ground_truth.json').read_text())
    result=analyze(demo/'original.mp4',demo/'redacted.mp4')
    result['title']='Controlled coverage stress test'
    result['media']={'original':'demo/original.mp4','redacted':'demo/redacted.mp4'}
    result['scenes']=truth['scenes']; result['provenance']=truth['provenance']
    result['evaluation']={m:evaluate(result,truth,m) for m in ['baseline','temporal']}
    # Separate, naturally occurring misses from the unmodified detector redactor.
    natural=analyze(demo/'original.mp4',demo/'natural.mp4')
    natural_truth=json.loads(json.dumps(truth)); natural_truth['faults']=[]
    a,b=cv2.VideoCapture(str(demo/'original.mp4')),cv2.VideoCapture(str(demo/'natural.mp4'))
    for fr in natural_truth['frames']:
        _,fa=a.read(); _,fb=b.read()
        for obj in fr['objects']:
            changed=coverage_signal(fa,fb,obj['box'])
            obj['exposed']=changed is not None and changed<.28
    a.release(); b.release()
    result['natural_evaluation']={m:evaluate(natural,natural_truth,m) for m in ['baseline','temporal']}
    for value in result['natural_evaluation'].values():
        for key in ['event_recall','events_caught','ground_truth_events']: value.pop(key)
    result['natural_evaluation_note']='Unmodified YuNet redaction on the same synthetic-motion clips. Exposures are labeled using the manually specified source face rectangle and the same pixel-change threshold. This is a geometric proxy, not an independent human privacy adjudication.'
    result['evaluation_note']='Controlled fault injection, 288 frames, one source identity; fixed defaults, no training or held-out generalization claim. Object-frame match IoU > 0.25. Event caught = at least one matched exposed frame. Review time is the union of padded alert windows, not measured human time saved.'
    (demo/'analysis.json').write_text(json.dumps(result),encoding='utf-8')
    (ROOT/'reports'/'evaluation.json').write_text(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2),encoding='utf-8')
    print(json.dumps({'injected':result['evaluation'],'natural':result['natural_evaluation'],'performance':result['performance'],'hardware':result['hardware']},indent=2))

if __name__=='__main__': run()
