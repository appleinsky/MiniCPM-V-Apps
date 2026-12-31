"""Summarize end-to-end and overlapping stage measurements for fixed-input passes."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import report
import sustained


def measure(paths, pcm=None, baseline=None):
    result = sustained.validate(paths, pcm)
    if baseline is not None:
        if not pcm:
            raise ValueError('provide --pcm to compare a baseline')
        digest = hashlib.sha256(baseline.read_bytes()).hexdigest()
        result['all_match_baseline'] = all(r['pcm_sha256'] == digest for r in result['rounds'])
    for path, trial in zip(paths, result['rounds']):
        lines = path.read_text(encoding='utf8').splitlines()

        def entries(name):
            return list(report.rows(lines, name+'='))

        frames, synth = entries('frame'), entries('synth')
        pf, io, moe = entries('pf'), entries('io'), entries('moe')
        if not all(len(group) == len(frames) for group in (pf, io, moe)):
            raise ValueError('missing stage profile')
        gaps = []
        for begin, end in zip(trial['turn_starts'], trial['turn_ends'], strict=True):
            first = next((w for w in synth if begin <= w['synth'] <= end and w['samples'] > 0), None)
            if first is None or first['at'] < frames[begin]['at']:
                raise ValueError('missing or early synthesized response')
            gaps.append(round(first['at']-frames[begin]['at'], 2))
        trial.update(
            gdn_ms=report.stats(v['gdn'] for v in pf),
            moe_ms=report.stats(v['moe'] for v in pf),
            preparation_ms=report.stats(v['stage'] for v in moe),
            cpu_tail_ms=report.stats(v['tail'] for v in moe),
            limited_layers=int(sum(v.get('limited', 0) for v in io)),
            mel_total_ms=round(sum(v['ms'] for v in entries('mel')), 2),
            hift_total_ms=round(sum(v['ms'] for v in synth), 2),
            decision_to_pcm_ms=gaps,
        )
    result['mean_decision_to_pcm_ms'] = round(statistics.mean(
        ms for trial in result['rounds'] for ms in trial['decision_to_pcm_ms']), 2)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('traces', type=Path, nargs='+')
    parser.add_argument('--pcm', type=Path, nargs='+')
    parser.add_argument('--baseline-pcm', type=Path)
    args = parser.parse_args()
    data = measure(args.traces, args.pcm, args.baseline_pcm)
    print(json.dumps(data, indent=2, ensure_ascii=False))
    raise SystemExit(0 if data['throughput_pass'] and data.get('all_match_baseline', True) else 1)
