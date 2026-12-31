"""Regression checks using redacted on-device duplex telemetry."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from live_report import check

def paths(chip,tag='m2'):
    root=Path(__file__).resolve().parent/'results'
    return [root/f'{chip}-{tag}-{name}.txt' for name in ('trace','throughput','cue')]

class TestLive(unittest.TestCase):
    def test_both_directions(self):
        for chip in ('9035','x90'):
            with self.subTest(chip=chip):
                s=check(*paths(chip))
                self.assertGreater(s['wall_rtf'],1)
                self.assertLess(s['active_rtf'],s['wall_rtf'])
                self.assertEqual(s['unpaced_rtf']<1,chip=='x90')
                self.assertTrue(s['same_boundaries_and_length'])
                self.assertEqual(s['render_seconds'],s['overlap_seconds'])
                self.assertEqual(s['cancelled_samples'],0)

    def test_live_prefix(self):
        from report import rows
        for chip in ('9035','x90'):
            files=paths(chip,'m3')
            s=check(*files)
            self.assertEqual(len(s['after_decision_ms']),3)
            self.assertTrue(s['same_boundaries_and_length'])
            self.assertEqual(s['render_seconds'],s['overlap_seconds'])
            self.assertEqual(s['cancelled_samples'],0)
            second=files[1].read_text(encoding='utf8').splitlines()
            restored,=rows(second,'prefix_restore=')
            self.assertEqual(restored['prefix_restore'],113)

    def test_repeat_after_live(self):
        import sustained
        root=paths('9035')[0].parent
        for chip in ('9035','x90'):
            series=[sustained.validate([root/f'{chip}-{tag}{i}-trace.txt' for i in (1,2,3)])
                    for tag in ('cold3r','warm3r')]
            for trial in series:
                self.assertTrue(trial['same_text'] and trial['same_speaking_frames'])
                self.assertEqual(len(trial['transitions_ms']),2)
            self.assertEqual(series[0]['rounds'][0]['text'],series[1]['rounds'][0]['text'])

    def test_prefix_reuse(self):
        import report
        import sustained
        for chip in ('9035','x90'):
            root=paths(chip)[0].parent
            logs=[root/f'{chip}-cold3r{i}-trace.txt' for i in (1,2,3)]
            result=sustained.validate(logs)
            self.assertTrue(result['same_turn_boundaries'] and result['same_text'])
            first=logs[0].read_text(encoding='utf8').splitlines()
            init,=report.rows(first,'prefix_bytes=')
            self.assertGreater(init['prefix_bytes'],0)
            self.assertEqual(init['tokens'],113)
            baseline=report.summary(root/f'{chip}-micbase-trace.txt')
            for path in logs:
                r=report.summary(path)
                self.assertEqual(baseline['speaking_frames'],r['speaking_frames'])
                self.assertEqual(baseline['pcm_seconds'],r['pcm_seconds'])
                if path!=logs[0]:
                    restored,=report.rows(path.read_text(encoding='utf8').splitlines(),'prefix_restore=')
                    self.assertEqual(restored['prefix_restore'],init['tokens'])

    def test_bad_traces(self):
        for index,old,new in [(0,'callbacks=3002','callbacks=0'),(0,'live_start=1','live_start=0'),
                              (0,'overflow=0','overflow=1'),(2,'underflow=0','underflow=1'),
                              (0,'busy_ms=','excluded='),(0,'mic=4 ','mic=0 '),
                              (0,'text=','text=private'),(1,'pass=1','pass=0'),
                              (2,'render=1296000','render=1200000')]:
            with self.subTest(field=old),TemporaryDirectory() as tmp:
                p=paths('x90')
                text=p[index].read_text(encoding='utf8')
                self.assertIn(old,text)
                p[index]=Path(tmp)/'bad.txt'
                p[index].write_text(text.replace(old,new,1),encoding='utf8')
                with self.assertRaises(ValueError):
                    check(*p)

if __name__=='__main__':
    unittest.main()
