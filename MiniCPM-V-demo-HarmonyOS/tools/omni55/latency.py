"""Extract turn timings from the paired acoustic experiment.

The acoustic thresholds locate an estimated prompt end and reply onset in
the device callback clock. No microphone or generated waveform is needed.
"""
import argparse
import json
from pathlib import Path
import live_report
import report


def turns(trace, replay, cue):
    stats=live_report.check(trace,replay,cue)
    lines=trace.read_text(encoding='utf8').splitlines()
    frames=list(report.rows(lines,'frame='))
    prompts=list(report.rows(lines,'prompt='))
    windows=list(report.rows(lines,'synth='))
    if len(prompts)!=3:
        raise ValueError('trace has no microphone thresholds')
    if stats['cancelled_samples']:
        raise ValueError('interrupted output is not a continuous playback trial')
    if [f['frame'] for f in frames] != list(range(len(frames))):
        raise ValueError('inconsistent block order')
    if any(b['at'] < a['at'] for a, b in zip(windows, windows[1:])):
        raise ValueError('non-monotonic synthesis clock')
    if sum(w['samples'] for w in windows) != round(stats['render_seconds'] * 24000):
        raise ValueError('incomplete synthesis record')
    playout=[]
    result=[]
    for i,(start,end) in enumerate(zip(stats['turn_starts'],stats['turn_ends'],strict=True)):
        packet=[w for w in windows if start<=w['synth']<=end and w['samples']>0]
        row=frames[start]
        prompt=prompts[i]['end_est']
        ready=row['at']-row['decode']
        text=row['at']
        pcm=packet[0]['at']
        onset=prompts[i]['onset_ms']
        if min(ready-prompt,text-ready,pcm-text,onset-pcm)<-1:
            raise ValueError('response starts before a measured dependency')
        # A conservative indicator of late packet production. The device
        # may buffer audio, so these are not hardware underflow counts.
        gaps=[]
        deadline=pcm
        for w in packet:
            gaps.append(max(0,w['at']-deadline))
            deadline=max(deadline,w['at'])+w['samples']/24
        playout.append(dict(first_packet_ms=round(packet[0]['samples']/24,2),
                            max_gap_ms=round(max(gaps),2), packets=len(packet)))
        result.append(dict(turn=i+1,first_block=start,
            input_to_decision_ms=round(ready-prompt,2),
            first_text_block_ms=round(text-ready,2),
            text_to_pcm_ms=round(pcm-text,2),
            pcm_to_onset_ms=round(onset-pcm,2),
            estimated_reply_ms=round(onset-prompt,2),
            late_production_ms=round(sum(gaps),2)))
    stats['turns']=result
    stats['playout']=playout
    return stats


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('trace','replay','cue'):
        ap.add_argument(name,type=Path)
    print(json.dumps(turns(**vars(ap.parse_args())),indent=2))
