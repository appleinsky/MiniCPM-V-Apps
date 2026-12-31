"""Regression checks for the packed expert and acoustic worker changes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import live_report
import report
import sustained

ROOT=Path(__file__).resolve().parent/'results'

def logs(chip,tag):
    return [ROOT/f'{chip}-{tag}{i}-trace.txt' for i in (1,2,3)]

def live(chip):
    return [ROOT/f'{chip}-m5-{part}.txt' for part in ('trace','throughput','cue')]

class TestStream(unittest.TestCase):
    def test_repacked(self):
        for chip in ('9035','x90'):
            baseline=sustained.validate(logs(chip,'cold3r'))
            for tag in ('cold4r','cold5r'):
                paths=logs(chip,tag)
                run=sustained.validate(paths)
                self.assertTrue(run['same_text'] and run['same_speaking_frames'])
                self.assertEqual(len(run['transitions_ms']),2)
                for a,b in zip(baseline['rounds'],run['rounds']):
                    for key in ('text','speaking','turn_ends','pcm_seconds'):
                        self.assertEqual(a[key],b[key])
                first=paths[0].read_text(encoding='utf8').splitlines()
                self.assertEqual(len(list(report.rows(first,'packed='))),40)
                self.assertEqual(next(report.rows(first,'direct_pack='))['direct_pack'],chip=='9035')
                for p in paths:
                    lines=p.read_text(encoding='utf8').splitlines()
                    get=lambda k:list(report.rows(lines,k+'='))
                    mel=get('mel')
                    self.assertTrue(mel)
                    # M4 counted 128-row CPU chunks. M5 counts GGML calls.
                    self.assertTrue(all(a['cpu_dit']>0 for a in mel))
                    self.assertEqual(mel[0]['cpu_dit'],552 if tag=='cold5r' else 584)
                    for a in get('io'):
                        self.assertGreaterEqual(a['limited'],0)
                        if chip=='x90':
                            self.assertEqual(a['limited'],0)
                    self.assertEqual(get('pf')[0]['nodes'],1724 if chip=='x90' else 1844)
                    calls=sum(a['calls']for a in get('pf')+get('ar'))
                    self.assertEqual(sum(a['shared']for a in get('moe')),40*calls if chip=='x90' else 0)
                    self.assertEqual(sum(a['gpu_convs']for a in get('synth'))>0,chip=='x90')

    def test_acoustic_measurements(self):
        for chip in ('9035','x90'):
            s=live_report.check(*live(chip))
            self.assertEqual(len(s['estimated_reply_ms']),3)
            self.assertGreater(min(s['estimated_reply_ms']),0)
            self.assertTrue(s['same_boundaries_and_length'])
            self.assertEqual(s['cancelled_samples'],0)

    def test_voice_warmup(self):
        files=[ROOT/f'9035-m6-{part}.txt' for part in ('trace','throughput','cue')]
        check=live_report.check(*files)
        self.assertEqual(len(check['estimated_reply_ms']),3)
        for path in files[:2]:
            lines=path.read_text(encoding='utf8').splitlines()
            warms=list(report.rows(lines,'voice_warm='))
            self.assertEqual([r['voice_warm'] for r in warms],check['turn_starts'])
            self.assertTrue(all(r['ms']>=0 and r['mib']>0 for r in warms))
            for mel in report.rows(lines,'mel='):
                self.assertGreater(mel['inline'],0)
                self.assertEqual(mel['cpu_dit'],mel['inline'])

    def test_stage_measurements(self):
        from diagnose import measure
        for chip in ('9035','x90'):
            for tag in ('cold4r','cold5r','warm6r'):
                data=measure(logs(chip,tag))
                self.assertGreater(data['mean_decision_to_pcm_ms'],0)
                for a in data['rounds']:
                    self.assertEqual(len(a['decision_to_pcm_ms']),2)
                    self.assertGreater(a['mel_total_ms'],0)
                    self.assertGreater(a['hift_total_ms'],0)
                    self.assertGreaterEqual(a['limited_layers'],0)

    def test_reject_missing_onset(self):
        a,b,c=live('9035')
        with TemporaryDirectory() as temp:
            path=Path(temp)/'missing.txt'
            path.write_text(a.read_text(encoding='utf8').replace('replies=3','replies=2',1),encoding='utf8')
            with self.assertRaises(ValueError):
                live_report.check(path,b,c)

if __name__=='__main__':
    unittest.main()
