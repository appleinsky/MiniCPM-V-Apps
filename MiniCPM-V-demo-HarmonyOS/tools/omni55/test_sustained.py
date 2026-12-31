from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sustained

class SoakTest(unittest.TestCase):
    def check(self, *, elapsed=36000, pid=17, end=0, prime=None, defer=()):
        with TemporaryDirectory() as out:
            traces=[]
            for i in range(2):
                path=Path(out)/str(i)
                lines=[('start pid=17' if not i else f'start pass=1 pid={pid}')]
                if i and prime is not None:
                    lines.append(f"prime={prime}")
                for t in range(36):
                    lines.append(f"frame={t} audio=90 prefill=770 decode=20 listen={int(t!=5)} final={int(t==5)} at={920*(t+1)} text=test")
                    if t in defer:
                        lines[-1]=lines[-1].replace(" at="," deferred=1 margin=0.5 at=")
                lines+=["synth=5 samples=240 rms=0.1",
                        f"complete units=36 ms={elapsed} first_pcm=6500 samples=240 open_turn={end}",
                        "done"]
                path.write_text('\n'.join(lines),encoding='utf8')
                traces.append(path)
            return sustained.validate(traces)

    def test_strict_threshold(self):
        self.assertFalse(self.check()['throughput_pass'])
        self.assertTrue(self.check(elapsed=35999)['throughput_pass'])

    def test_transition_and_boundaries(self):
        self.assertIsNone(self.check()['rtf_with_reprime'])
        r=self.check(elapsed=35000,prime=5600)
        self.assertTrue(r['throughput_pass'])
        self.assertEqual(r['rtf_with_reprime'],1.05)
        self.assertTrue(r['same_turn_boundaries'])
        self.assertEqual(r['rounds'][0]['turn_starts'],[5])

    def test_onset(self):
        self.assertEqual(self.check(defer=(2,))['rounds'][0]['deferred'],[2])
        for frames in [(5,), (1,2)]:
            with self.assertRaises(ValueError):
                self.check(defer=frames)

    def test_inconsistent_time(self):
        with self.assertRaises(ValueError):
            self.check(elapsed=30000)

    def test_no_restart(self):
        with self.assertRaises(ValueError):
            self.check(pid=18)

    def test_no_partial_answer(self):
        with self.assertRaises(ValueError):
            self.check(end=1)

class ReplayRegression(unittest.TestCase):
    def test_profiles(self):
        from replay_profile import profile
        for chip in ('9035','x90'):
            opts=profile(chip,True)
            self.assertIn('repeat',opts)
            self.assertNotIn('repeat',profile(chip))
            root=Path(__file__).resolve().parent/'results'
            for i in range(1,4):
                path=root/f'{chip}-chip16r{i}-trace.txt'
                lines=path.read_text(encoding='utf8').splitlines()
                rows=sustained.report.rows
                calls=sum(r['calls'] for k in ('pf=','ar=') for r in rows(lines,k))
                self.assertEqual(sum(r['shared'] for r in rows(lines,'moe=')),40*calls if 'share' in opts else 0)
                self.assertEqual(sum(r['gpu_convs'] for r in rows(lines,'synth='))>0,'q1' in opts)
                self.assertGreater(sum(r['cpu_dit'] for r in rows(lines,'mel=')),0)
                self.assertGreater(list(rows(lines,'synth='))[-1]['rms'],.001)

    def test_shared_graph(self):
        root=Path(__file__).resolve().parent/'results'
        for chip in ('9035','x90'):
            def run(tag):
                return sustained.validate([root/f'{chip}-{tag}{i}-trace.txt' for i in (1,2,3)])
            a,b=run('hs15r'),run('hs16r')
            self.assertTrue(a['throughput_pass'])
            for ref,cur in zip(a['rounds'],b['rounds']):
                for attr in ('turn_starts','turn_ends','text','pcm_seconds'):
                    self.assertEqual(ref[attr],cur[attr])
                rows=sustained.report.rows
                lines=(root/cur['run']).read_text(encoding='utf8').splitlines()
                calls=sum(r['calls'] for k in ('pf=','ar=') for r in rows(lines,k))
                self.assertEqual(sum(r['shared'] for r in rows(lines,'moe=')),40*calls)
                self.assertGreater(sum(r['cpu_dit'] for r in rows(lines,'mel=')),0)
                gpu=sum(r['gpu_convs'] for r in rows(lines,'synth='))
                self.assertEqual(gpu>0,chip=='x90')

    def test_onset_pair(self):
        # Fixture annotation belongs here, never in the inference policy.
        # The radio between the two requests should not start another turn.
        root=Path(__file__).resolve().parent/'results'
        for chip in ('9035','x90'):
            def series(tag):
                return sustained.validate([root/f'{chip}-{tag}{i}-trace.txt' for i in (1,2,3)])
            before=series('av10s')
            after=series('av11s')
            self.assertTrue(after['same_text'] and after['same_turn_boundaries'])
            for ref,actual in zip(before['rounds'],after['rounds']):
                self.assertEqual(actual['turn_starts'], [ref['turn_starts'][0],ref['turn_starts'][-1]])
                self.assertEqual(len(actual['turn_ends']),2)
                self.assertEqual(actual['deferred'],ref['turn_starts'][1:-1])

if __name__=='__main__':
    unittest.main()
