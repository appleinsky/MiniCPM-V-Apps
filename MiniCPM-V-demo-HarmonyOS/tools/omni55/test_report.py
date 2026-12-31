"""Tests for separating stage RTF from end-to-end replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import report

class TestReport(unittest.TestCase):
    def summary(self, text):
        with TemporaryDirectory() as work:
            p=Path(work)/'trace.txt'
            p.write_text(text,encoding="utf8")
            return report.summary(p)

    def test_queue_drain(self):
        r=self.summary("""unit=0 audio=140
talker=0 elapsed=100
window=0 pcm=24000 at=1200.0 sr=24000
window=1 pcm=24000 at=1700.0 sr=24000
t2w_wall=1800.0 samples=48000
done""")
        self.assertAlmostEqual(r['t2w_rtf'],.9)
        self.assertNotIn('input_rtf',r)

    def test_incomplete(self):
        for s in ('unit=0 audio=20','error o5\ndone','frame=1 audio=40'):
            with self.assertRaises(ValueError):
                self.summary(s)

    def test_full(self):
        text="""frame=0 audio=90 prefill=980 decode=20 listen=0 at=1090 text=test
synth=0 samples=12000
complete units=1 ms=1400 first_pcm=1150 samples=12000 open_turn=0
done"""
        r=self.summary(text)
        self.assertAlmostEqual(r['input_rtf'],1.4)
        self.assertEqual(r['pcm_seconds'],.5)
        self.assertNotIn('t2w_rtf',r)
        with self.assertRaises(ValueError):
            self.summary(text.replace("synth=0 samples=12000","synth=0 samples=10"))

    def test_graph_profile(self):
        text="""pf=0 dense=10 gdn=6 attn=9 moe=42 other=8 head=0 barrier=15 outside=2
frame=0 audio=12 prefill=77 decode=30 listen=0 at=150 text=test
synth=0 samples=240
complete units=1 ms=180 first_pcm=178 samples=240 open_turn=0
done"""
        r=self.summary(text)
        self.assertEqual(r['pf_ms']['dense']['p95'],10)
        self.assertEqual(r['prefill_ms']['mean'],77)
        for bad in (text.replace('pf=0','pf=1'),text.replace('gdn=6',''),text.replace('attn=9','attn=-1')):
            with self.assertRaises(ValueError):
                self.summary(bad)

    def test_moe_accounting(self):
        text="""moe=0 hits=2 unique=5 routes=10 total=16 waves=1 stage=4 exec=3
io=0 requested_mib=4.5 calls=3 slow10=0
frame=0 audio=12 prefill=100 decode=30 listen=0 final=1 at=150 text=ok
synth=0 samples=240
complete units=1 ms=180 first_pcm=178 samples=240 open_turn=0
done"""
        r=self.summary(text)
        self.assertEqual(r['mean_k'],5)
        self.assertEqual(r['reuse_pct'],40)
        self.assertEqual(r['turn_ends'],[0])
        listen=text.replace('decode=30 listen=0 final=1','decode=0 listen=1 final=0').replace('exec=3','exec=3 tail=2')
        self.assertEqual(self.summary(listen)['listen_tail_ms']['mean'],2)
        self.assertNotIn('listen_tail_ms',self.summary(text.replace('exec=3','exec=3 tail=2')))
        for bad in ['moe=2','hits=8','routes=17','waves=0']:
            with self.assertRaises(ValueError):
                self.summary(text.replace(dict(moe='moe=0',hits='hits=2',routes='routes=10',waves='waves=1')[bad.split('=')[0]],bad))

if __name__=='__main__':
    unittest.main()