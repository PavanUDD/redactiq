"""Check that published metrics and evidence are supported by actual observations."""
import json
import unittest
from pathlib import Path
from scripts.evaluate import evaluate
from pipeline import sha256
ROOT=Path(__file__).resolve().parents[1]

class RealFootageEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result=json.loads((ROOT/'web/dist/real/analysis.json').read_text())
        cls.truth=json.loads((ROOT/'reports/real_ground_truth.json').read_text())

    def test_metrics_recompute_from_frame_observations(self):
        for mode in ['baseline','temporal']:
            self.assertEqual(evaluate(self.result,self.truth,mode),self.result['evaluation'][mode])

    def test_recovered_exposures_are_real_flow_observations(self):
        r=self.result
        event=next(e for e in r['events'] if e['id']==r['featured_event_id'])
        for i in event['frames']:
            self.assertTrue(any(a['flagged'] and a['source']=='optical_flow' for a in r['frames'][i]['temporal']))
        self.assertGreater(r['evaluation']['temporal']['missed_object_frames'],0)

    def test_media_hashes_match_analyzed_inputs(self):
        for name in ['original','redacted']:
            self.assertEqual(sha256(ROOT/'web/dist'/self.result['media'][name]),self.result['inputs'][name+'_sha256'])

    def test_all_evidence_crops_exist(self):
        for event in self.result['events']:
            for path in event['focus'].values():
                self.assertTrue((ROOT/'web/dist'/path).is_file())
