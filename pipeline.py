"""CPU-only paired-video coverage triage. No release/compliance certification."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import os
import platform
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'models' / 'yunet.onnx'
CONFIG = dict(detector_threshold=0.8, max_track_gap=4, changed_pixel_threshold=22,
              minimum_changed_fraction=0.28, inner_crop=0.65, threads=2)


def hardware():
    info = dict(os=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count(),
                python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
                execution='CPU / OpenCV DNN', inference_threads=CONFIG['threads'])
    if os.name == 'nt':
        class Memory(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ['total', 'available', 'page', 'page_available',
                                                'virtual', 'virtual_available', 'extended']]
        m = Memory()
        m.length = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            info['ram_gib'] = round(m.total / 2**30, 2)
            info['available_ram_gib_at_start'] = round(m.available / 2**30, 2)
    return info


def peak_memory_mb():
    if os.name == 'nt':
        class Counters(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [
                (n, ctypes.c_size_t) for n in ['peak', 'working', 'poolpeak', 'pool', 'nonpeak', 'non', 'page', 'pagepeak']]
        p = Counters(); p.cb = ctypes.sizeof(p)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        if query(handle, ctypes.byref(p), p.cb):
            return round(p.peak / 2**20, 1)
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    r, d = min(a[0]+a[2], b[0]+b[2]), min(a[1]+a[3], b[1]+b[3])
    inter = max(0, r-x) * max(0, d-y)
    return inter / max(1, a[2]*a[3] + b[2]*b[3] - inter)


def clip_box(box, width, height):
    x, y, w, h = map(float, box)
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(width, int(x+w)), min(height, int(y+h))
    return [x1, y1, max(0, x2-x1), max(0, y2-y1)]


def coverage_signal(original, redacted, box):
    """Fraction of interior pixels altered, NOT a probability of privacy safety."""
    x, y, w, h = box
    inset = (1-CONFIG['inner_crop'])/2
    x, y, w, h = clip_box([x+w*inset, y+h*inset, w*(1-2*inset), h*(1-2*inset)], original.shape[1], original.shape[0])
    if w < 3 or h < 3:
        return None
    a, b = original[y:y+h, x:x+w].astype(np.int16), redacted[y:y+h, x:x+w].astype(np.int16)
    delta = np.max(np.abs(a-b), axis=2)
    return round(float(np.mean(delta > CONFIG['changed_pixel_threshold'])), 4)


class Detector:
    def __init__(self, model=MODEL):
        if not Path(model).is_file():
            raise ValueError('YuNet model missing. Run scripts/fetch_assets.py.')
        cv2.setNumThreads(CONFIG['threads'])
        self.net = cv2.FaceDetectorYN.create(str(model), '', (320, 320), CONFIG['detector_threshold'], 0.3, 5000)

    def detect(self, frame):
        self.net.setInputSize((frame.shape[1], frame.shape[0]))
        _, detections = self.net.detect(frame)
        return [] if detections is None else [dict(box=clip_box(d[:4], frame.shape[1], frame.shape[0]),
                                                  confidence=round(float(d[-1]), 4)) for d in detections]


class TemporalTracker:
    """Greedy IoU association + validated sparse optical-flow gap bridging.

    Track IDs are within this clip only. No recognition or persistent identity store.
    The four-frame bridge is a bound, never an excuse to interpolate indefinitely.
    """
    def __init__(self):
        self.tracks = []
        self.previous = None
        self.next_id = 1

    def update(self, frame, detections):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cut = self.previous is not None and float(np.mean(cv2.absdiff(gray, self.previous))) > 38
        if cut:
            self.tracks = []
        predicted = []
        for t in self.tracks:
            b = t['box']
            mask = np.zeros_like(gray)
            x, y, w, h = b
            mask[y:y+h, x:x+w] = 255
            pts = cv2.goodFeaturesToTrack(self.previous, 40, 0.01, 4, mask=mask)
            if pts is None or len(pts) < 4:
                continue
            nxt, ok, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray, pts, None)
            if nxt is None:
                continue
            back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous, nxt, None)
            good = (ok.ravel() == 1) & (valid.ravel() == 1) & (np.linalg.norm(back-pts, axis=2).ravel() < 1.5)
            if good.sum() < 4:
                continue
            shift = np.median((nxt-pts)[good, 0, :], axis=0)
            if np.linalg.norm(shift) > max(w, h)*0.6:
                continue
            pred = dict(t, box=clip_box([x+shift[0], y+shift[1], w, h], gray.shape[1], gray.shape[0]))
            predicted.append(pred)
        matches, used = [], set()
        for d in detections:
            scores = [(iou(d['box'], t['box']), j) for j, t in enumerate(predicted) if j not in used]
            score, j = max(scores, default=(0, -1))
            if score > 0.2:
                tid = predicted[j]['track_id']; used.add(j)
            else:
                tid = self.next_id; self.next_id += 1
            matches.append(dict(d, track_id=tid, gap=0, source='detector'))
        for j, t in enumerate(predicted):
            if j not in used and t['gap'] < CONFIG['max_track_gap'] and not any(iou(t['box'], d['box']) > .15 for d in matches):
                matches.append(dict(t, gap=t['gap']+1, source='optical_flow', confidence=round(t['confidence']*.85, 4)))
        self.previous = gray
        self.tracks = matches
        return matches, cut


def group_events(frames, fps, mode):
    events, active = [], {}
    for f in frames:
        for a in f[mode]:
            if not a['flagged']:
                continue
            key = a['track_id'] if mode == 'temporal' else 'independent'
            prior = active.get(key)
            if prior and f['index'] - prior['last_frame'] <= 2:
                prior['last_frame'] = f['index']; prior['frames'].append(f['index'])
                prior['sources'].add(a['source'])
                prior['peak_priority'] = max(prior['peak_priority'], a['priority'])
            else:
                prior = dict(first_frame=f['index'], last_frame=f['index'], frames=[f['index']],
                             track_id=key, sources={a['source']}, peak_priority=a['priority'])
                active[key] = prior; events.append(prior)
    for i, e in enumerate(events):
        e.update(id=f'{mode}-{i+1}', start=round(e['first_frame']/fps, 3), end=round((e['last_frame']+1)/fps, 3),
                 review_start=round(max(0,e['first_frame']/fps-.4), 3),
                 review_end=round(min(len(frames)/fps,(e['last_frame']+1)/fps+.4), 3),
                 kind='Temporal coverage gap' if 'optical_flow' in e['sources'] else 'Potential exposed face')
        e['sources'] = sorted(e['sources']); e['frames'] = sorted(set(e['frames']))
    return sorted(events, key=lambda e: (-e['peak_priority'], e['start']))


def union_seconds(events):
    intervals = sorted((e['review_start'],e['review_end']) for e in events)
    total, end = 0, 0
    for a,b in intervals:
        total += max(0,b-max(a,end)); end=max(end,b)
    return round(total, 3)


def analyze(original, redacted, max_frames=1800, progress=None):
    started = time.perf_counter(); machine = hardware()
    a, b = cv2.VideoCapture(str(original)), cv2.VideoCapture(str(redacted))
    try:
        if not a.isOpened() or not b.isOpened():
            raise ValueError('Both files must be readable video files.')
        props = [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT]
        pa, pb = [a.get(p) for p in props], [b.get(p) for p in props]
        if any(abs(x-y) > .05 for x,y in zip(pa,pb)):
            raise ValueError('Video pair must have identical dimensions, frame rate and frame count; edited or retimed pairs are unsupported.')
        width, height, fps, count = pa
        if fps <= 0 or count <= 0 or count > max_frames or max(width,height) > 1920:
            raise ValueError(f'Use a valid video up to {max_frames} frames and 1920 pixels per side.')
        detector, tracker = Detector(), TemporalTracker()
        frames, detection_times, unaligned = [], [], 0
        while True:
            ra, fa = a.read(); rb, fb = b.read()
            if ra != rb:
                raise ValueError('Video pair decoding ended at different frames.')
            if not ra:
                break
            idx = len(frames)
            if idx >= max_frames:
                raise ValueError('Decoded video exceeds frame limit.')
            # Reject gross shifts/retiming; mostly unchanged background must agree.
            delta = np.max(np.abs(fa.astype(np.int16)-fb.astype(np.int16)), axis=2)
            if np.mean(delta < 20) < .40:
                unaligned += 1
            t0 = time.perf_counter(); det = detector.detect(fa)
            detection_times.append(time.perf_counter()-t0)
            tracked, cut = tracker.update(fa, det)
            def scored(items):
                output = []
                for d in items:
                    changed = coverage_signal(fa, fb, d['box'])
                    flagged = changed is not None and changed < CONFIG['minimum_changed_fraction']
                    output.append(dict(d, changed_fraction=changed, flagged=flagged,
                                       priority=round(100*(1-(changed or 0))*d['confidence'])))
                return output
            independent = [dict(d, track_id=0, gap=0, source='detector') for d in det]
            gray = cv2.cvtColor(fa,cv2.COLOR_BGR2GRAY)
            frames.append(dict(index=idx, time=round(idx/fps,4), baseline=scored(independent), temporal=scored(tracked),
                               scene_cut=cut, mean_brightness=round(float(gray.mean()),1)))
            if progress and idx % 12 == 0:
                progress(min(.98, (idx+1)/count))
        if len(frames) != int(count):
            raise ValueError('Decoded frame count differs from the container. Re-encode both videos with a constant frame rate.')
        if unaligned > max(2, len(frames)*.05):
            raise ValueError('Pair appears misaligned or heavily transformed. Comparison requires the same source frames and unchanged background.')
        elapsed = time.perf_counter()-started
        baseline, temporal = group_events(frames,fps,'baseline'), group_events(frames,fps,'temporal')
        return dict(schema_version=1, title='Paired-video coverage analysis', fps=fps, width=int(width), height=int(height),
                    frame_count=len(frames), duration_seconds=round(len(frames)/fps,3), frames=frames,
                    events=temporal, baseline_events=baseline, config=CONFIG, hardware=machine,
                    model=dict(name='YuNet 2023mar', sha256=sha256(MODEL), license='MIT'),
                    inputs=dict(original_sha256=sha256(original), redacted_sha256=sha256(redacted)),
                    performance=dict(elapsed_seconds=round(elapsed,3), processing_fps=round(len(frames)/elapsed,2),
                                     detector_p50_ms=round(float(np.percentile(detection_times,50))*1000,2),
                                     detector_p95_ms=round(float(np.percentile(detection_times,95))*1000,2),
                                     peak_process_memory_mb=peak_memory_mb(),
                                     review_seconds=union_seconds(temporal)),
                    limitations=['Flags indicate potential coverage gaps, not verified identity exposure.',
                                 'A changed face region does not prove effective anonymization.',
                                 'Fully missed faces can escape both methods; no plate, audio or text analysis.',
                                 'Aligned constant-frame-rate pairs only. No compliance certification.',
                                 'Detector score and priority are not calibrated privacy probabilities.'])
    finally:
        a.release(); b.release()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('original'); parser.add_argument('redacted'); parser.add_argument('--output',default='report.json')
    args=parser.parse_args(); result=analyze(args.original,args.redacted)
    Path(args.output).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result['performance'],indent=2))
