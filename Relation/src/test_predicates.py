"""Local unit tests on synthetic observations."""
import unittest
import predicates as e
import run
import tempfile
from pathlib import Path


class Predicates(unittest.TestCase):
    def test_demo_decision_after_evidence(self):
        rows, times = run.demo()
        result = e.segments(rows, times)
        hit, = [x for x in result if x["predicate"] == "holding"]
        self.assertEqual((hit["evidence_start_ms"], hit["start_ms"]), (0, 320))
        self.assertEqual(hit["scope"], "candidate")
        self.assertIn("appears to be holding", hit["text_en"])

    def test_empty_output(self):
        with tempfile.TemporaryDirectory() as directory:
            report = run.output(Path(directory), [], [0], {})
            self.assertEqual(report["relations"], [])
            self.assertEqual(report["empty_reason"], "no_supported_pairs")

    def test_lost_tip_is_unknown(self):
        obs = {"scene":{"pen":{"page":[0,0,10,10]}}, "tips":{"0":[2,2]},
               "drink":{"times":[0,40]}}
        rows = []
        e.tip_pairs(rows,obs,[{"body_scale_px":80}]*2)
        self.assertEqual([r["status"] for r in rows if r["predicate"]=="inside_region"],[e.T,e.U])

    def test_finger_uncertainty(self):
        for args, expected in [((None,0,0),e.U), ((.15,0,0),e.T), ((.2,1,2),e.U),
                               ((.2,0,2),e.F), ((.35,2,2),e.T), ((.36,2,2),e.F)]:
            self.assertEqual(e.near_hand(*args)[0], expected)

    def test_distance(self):
        self.assertEqual(e.change_tests(-.06), (e.T,e.F))
        self.assertEqual(e.change_tests(.06), (e.F,e.T))
        self.assertEqual(e.change_tests(.01), (e.F,e.F))

    def test_motion_and_assignment(self):
        for speed, assigned, expected in [(0,True,e.U), (1,False,e.U), (1,True,e.T)]:
            history, rows = [], []
            for i in range(9):
                sample = dict(i=i,t=i*40,center=(i*speed,20),point=(i*speed,22),s=80,
                              near=e.T, reason="test", selected=assigned, facts={})
                e.measure_pair(rows,history,sample,"hand","obj","wrist","center",True)
            self.assertEqual(rows[-1]["predicate"], "holding")
            self.assertEqual(rows[-1]["status"],expected)

    def test_no_bridge(self):
        history = []
        for i in range(9):
            e.window(history,dict(i=i,t=i*40,near=e.U if i==4 else e.T))
        self.assertEqual(e.persistent(history),e.U)
        self.assertFalse(e.window(history,dict(i=10,t=400,near=e.T)))
        rows = []
        for i, state in enumerate([e.T,e.U,e.T,e.F,e.T]):
            e.add(rows,i,"hand","bottle","near",state,"test")
        result = e.segments(rows,[0,40,80,120,160])
        self.assertEqual([r["start_frame"] for r in result],[0,2,4])

    def test_catalog(self):
        self.assertEqual(len(e.RULES),11)
        for k,spec in e.RULES.items():
            a,b = spec["example"]
            self.assertTrue(spec["template_en"].format(a=a,b=b).isascii())
            self.assertTrue(spec["phrase_en"].isascii())
            self.assertTrue(k.islower())
