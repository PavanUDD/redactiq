import json
import tempfile
import time
import unittest
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient
import app as service
from pipeline import ROOT, CONFIG, TemporalTracker, analyze, coverage_signal, group_events, iou, union_seconds


class Signals(unittest.TestCase):
    def test_unchanged_and_opaque_regions(self):
        source=np.full((100,100,3),160,dtype=np.uint8)
        self.assertEqual(coverage_signal(source,source,[20,20,40,40]),0)
        processed=source.copy(); processed[20:60,20:60]=0
        self.assertEqual(coverage_signal(source,processed,[20,20,40,40]),1)

    def test_box_boundaries_and_tiny_regions(self):
        source=np.zeros((10,10,3),np.uint8)
        self.assertIsNone(coverage_signal(source,source,[9,9,1,1]))
        self.assertEqual(iou([0,0,5,5],[10,10,5,5]),0)
        self.assertEqual(iou([0,0,5,5],[0,0,5,5]),1)

    def test_review_windows_are_unioned_not_double_counted(self):
        self.assertEqual(union_seconds([{'review_start':1,'review_end':3},{'review_start':2,'review_end':5}]),4)

    def test_single_frame_event_is_not_dropped(self):
        records=[{'index':i,'temporal':[]} for i in range(12)]
        records[5]['temporal']=[{'flagged':True,'track_id':1,'source':'detector','priority':85}]
        events=group_events(records,12,'temporal')
        self.assertEqual(len(events),1)
        self.assertGreater(events[0]['end'],events[0]['start'])
        self.assertEqual(events[0]['frames'],[5])

    def test_tracker_bridge_is_bounded(self):
        random=np.random.default_rng(7)
        frame=random.integers(0,255,(100,100,3),dtype=np.uint8)
        tracker=TemporalTracker()
        tracks,_=tracker.update(frame,[{'box':[20,20,50,50],'confidence':.9}])
        tid=tracks[0]['track_id']
        for _ in range(CONFIG['max_track_gap']):
            tracks,_=tracker.update(frame,[])
            self.assertEqual(tracks[0]['track_id'],tid)
            self.assertEqual(tracks[0]['source'],'optical_flow')
        tracks,_=tracker.update(frame,[])
        self.assertEqual(tracks,[])

    def test_scene_cut_clears_tracks(self):
        tracker=TemporalTracker(); frame=np.zeros((100,100,3),np.uint8)
        tracker.update(frame,[{'box':[20,20,50,50],'confidence':.9}])
        tracks,cut=tracker.update(np.full_like(frame,255),[])
        self.assertTrue(cut); self.assertEqual(tracks,[])


class PairValidation(unittest.TestCase):
    def test_invalid_file_rejected(self):
        with self.assertRaisesRegex(ValueError,'readable'):
            analyze('not-a-video.mp4','not-a-video.mp4')

    def test_unequal_frame_count_rejected(self):
        temporary=ROOT/'tests'/'temporary'; temporary.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary) as directory:
            paths=[]
            for count in [2,3]:
                path=Path(directory)/f'{count}.avi'; paths.append(path)
                w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),12,(64,64))
                for _ in range(count): w.write(np.zeros((64,64,3),np.uint8))
                w.release()
            with self.assertRaisesRegex(ValueError,'identical'):
                analyze(*paths)


class APIWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.client=TestClient(service.app)

    def test_static_and_media_range(self):
        self.assertEqual(self.client.get('/').status_code,200)
        res=self.client.get('/demo/original.mp4',headers={'Range':'bytes=0-99'})
        self.assertEqual(res.status_code,206)
        self.assertEqual(len(res.content),100)

    def test_missing_job(self):
        self.assertEqual(self.client.get('/api/jobs/unknown').status_code,404)

    def test_cross_origin_upload_rejected(self):
        files={k:('test.mp4',b'bad','video/mp4') for k in ['original','redacted']}
        res=self.client.post('/api/analyze',files=files,headers={'Origin':'https://untrusted.example'})
        self.assertEqual(res.status_code,403)

    def test_upload_analyze_report_delete(self):
        demo=ROOT/'web'/'dist'/'demo'
        files={k:(k+'.mp4',(demo/(k+'.mp4')).read_bytes(),'video/mp4') for k in ['original','redacted']}
        submitted=self.client.post('/api/analyze',files=files)
        self.assertEqual(submitted.status_code,202,submitted.text)
        job_id=submitted.json()['id']
        try:
            deadline=time.monotonic()+90
            while time.monotonic()<deadline:
                job=self.client.get('/api/jobs/'+job_id).json()
                if job['status'] in ['complete','failed']: break
                time.sleep(.1)
            self.assertEqual(job['status'],'complete',job)
            report=self.client.get('/api/jobs/'+job_id+'/report').json()
            self.assertEqual(report['frame_count'],288)
            self.assertGreater(len(report['events']),0)
            self.assertNotIn('evaluation',report)
            self.assertEqual(self.client.get('/api/jobs/'+job_id+'/media/original',headers={'Range':'bytes=0-9'}).status_code,206)
        finally:
            self.assertEqual(self.client.delete('/api/jobs/'+job_id).status_code,200)
        self.assertFalse((service.RUNTIME/job_id).exists())
        self.assertEqual(self.client.get('/api/jobs/'+job_id).status_code,404)


if __name__=='__main__': unittest.main()
