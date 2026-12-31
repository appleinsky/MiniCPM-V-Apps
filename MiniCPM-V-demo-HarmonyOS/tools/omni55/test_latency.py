"""Timing, failure and equivalence checks for the two acoustic profiles."""
from pathlib import Path
import unittest

import latency
import report
import sustained

ROOT = Path(__file__).resolve().parent / 'results'


def paths(chip, tag):
    return [ROOT / f'{chip}-{tag}-{k}.txt' for k in ('trace', 'throughput', 'cue')]


class TestLatency(unittest.TestCase):
    def test_replay(self):
        for chip in ('9035', 'x90'):
            def series(tag):
                return sustained.validate([ROOT / f'{chip}-{tag}{i}-trace.txt' for i in (1, 2, 3)])
            base = series('cold5r')
            for tag in ('cold7r', 'warm8r', 'plain8r'):
                new = series(tag)
                self.assertTrue(new['same_text'] and new['same_speaking_frames'])
                for a, b in zip(base['rounds'], new['rounds'], strict=True):
                    for k in ('text', 'speaking', 'turn_ends', 'pcm_seconds'):
                        self.assertEqual(a[k], b[k])
                    lines = (ROOT / b['run']).read_text(encoding='utf8').splitlines()
                    if tag != 'cold7r':
                        enc = list(report.rows(lines, 'encoder='))
                        self.assertEqual([r['encoder'] for r in enc], list(range(36)))
                        self.assertTrue(all(r['parallel'] == (chip == 'x90' or tag == 'warm8r')
                                            for r in enc))
                first = new['rounds'][0]
                lines = (ROOT / first['run']).read_text(encoding='utf8').splitlines()
                flags, = report.rows(lines, 'voice_onset=')
                self.assertEqual(flags['async_down'], chip == 'x90' and tag != 'plain8r')
                self.assertEqual(flags['voice_onset'], chip == '9035')
                self.assertFalse(flags['short_mel'])
                warm = list(report.rows(lines, 'voice_warm='))
                if chip == '9035':
                    self.assertLess(warm[0]['voice_warm'], first['turn_starts'][0])
                else:
                    self.assertFalse(warm)
                    self.assertGreater(sum(r['gpu_convs'] for r in report.rows(lines, 'synth=')), 0)

    def test_timing(self):
        for chip, tag in (('9035', 'm5'), ('x90', 'm5'), ('x90', 'm7'),
                          ('9035', 'm8'), ('x90', 'm8')):
            s = latency.turns(*paths(chip, tag))
            self.assertEqual(len(s['turns']), 3)
            for t, packet in zip(s['turns'], s['playout'], strict=True):
                self.assertGreater(packet['first_packet_ms'], 0)
                self.assertLessEqual(packet['max_gap_ms'], t['late_production_ms'])
                total = sum(t[k] for k in ('input_to_decision_ms', 'first_text_block_ms',
                                           'text_to_pcm_ms', 'pcm_to_onset_ms'))
                self.assertAlmostEqual(total, t['estimated_reply_ms'], delta=.05)
                self.assertGreaterEqual(t['late_production_ms'], 0)

    def test_short_window(self):
        for chip in ('9035', 'x90'):
            files = paths(chip, 'm9')
            if chip == 'x90':
                with self.assertRaisesRegex(ValueError, 'before a measured dependency'):
                    latency.turns(*files)
                s = latency.live_report.check(*files)
                self.assertEqual(len(s['turn_ends']), 3)
            else:
                s = latency.turns(*files)
                self.assertEqual(len(s['playout']), 3)
                self.assertEqual(s['playout'][0]['first_packet_ms'], 280)
            lines = files[0].read_text(encoding='utf8').splitlines()
            config, = report.rows(lines, 'voice_onset=')
            self.assertTrue(config['short_mel'])
            enc = list(report.rows(lines, 'encoder='))
            self.assertEqual(len(enc), 60)
            self.assertTrue(all(r['parallel'] == (chip == 'x90') for r in enc))

    def test_missing_reply(self):
        with self.assertRaisesRegex(ValueError, 'missing stimulus or reply window'):
            latency.turns(*paths('9035', 'm7'))

    def test_missing_thresholds(self):
        with self.assertRaises(ValueError):
            latency.turns(*paths('x90', 'm3'))


if __name__ == '__main__':
    unittest.main()
