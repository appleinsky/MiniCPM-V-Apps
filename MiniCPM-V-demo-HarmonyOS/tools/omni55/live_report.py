"""Validate microphone + acoustic peer + in-memory throughput traces.
No transcript or microphone PCM is required.
"""
import argparse
import json
from pathlib import Path
from report import rows, summary, stats

def check(live_path, replay_path, cue_path):
    live=summary(live_path)
    replay=summary(replay_path)
    lines, replay_lines, cue=(p.read_text(encoding="utf8").splitlines()
                              for p in (live_path,replay_path,cue_path))
    start,=rows(lines,'start ')
    second,=rows(replay_lines,'start ')
    if second.get('pass')!=1 or start['pid']!=second['pid']:
        raise ValueError('missing in-process replay')
    peer,=rows(cue,'start ')
    if cue[-1]!='done' or peer['pid']<1 or any(line.startswith('error ') for line in cue):
        raise ValueError('incomplete peer playback')
    src,=rows(cue,'cue_start=')
    played,=rows(cue,'render=')
    if src['cue_start']!=54*24000 or played['render']!=src['cue_start'] or played['underflow']!=0:
        raise ValueError('invalid acoustic stimulus')
    config,=rows(lines,'live_start=')
    cap,=rows(lines,'capture=')
    out,=rows(lines,'render=')
    total,=rows(lines,'complete ')
    paced,=rows(lines,'paced_ms=')
    mic=list(rows(lines,'mic='))
    frames=list(rows(lines,'frame='))
    n=int(config['units'])
    if config.get('live_start')!=1 or n!=60 or len(frames)!=n or config['rate']!=16000 or cap['capture']!=16000*n+480:
        raise ValueError('incomplete audio input')
    if cap['callbacks']<=0 or cap['overflow']!=0 or out['underflow']!=0:
        raise ValueError('capture or output xrun')
    if [m['mic'] for m in mic]!=list(range(n)) or not 59000<cap['end_ms']<62000:
        raise ValueError('capture length or clock')
    if total['ms']<cap['end_ms'] or not (0<=out['first_ms']<=out['last_ms']<=paced['drain_ms']) or abs(paced['paced_ms']-total['ms'])>.2:
        raise ValueError('render or synthesis clock')
    if any(f['at']<m['at'] for f,m in zip(frames,mic)) or paced['drain_ms']<max(total['ms'],out['last_ms']):
        raise ValueError('invalid timing')
    if out['render']+out['cancelled']!=total['samples'] or not 0<out['overlap']<=out['render']:
        raise ValueError('missing full-duplex playback')
    if live['open_turn'] or replay['open_turn'] or not live['turn_ends']:
        raise ValueError('unclosed turn')
    if len(list(rows(replay_lines,'frame=')))!=n or list(rows(replay_lines,'live_start=')) or list(rows(replay_lines,'mic=')):
        raise ValueError('invalid throughput run')
    match=all(live[k]==replay[k] for k in ('turn_ends','speaking_frames','pcm_seconds'))
    active=list(rows(lines,'busy_ms='))
    if len(active)!=1:
        raise ValueError('missing activity measurement')
    work=active[0]['busy_ms']/(n*1000)
    if not 0<work<=live['input_rtf'] or abs(work-active[0]['active_rtf'])>.00002:
        raise ValueError('invalid activity interval')
    starts=[i for i,r in enumerate(frames) if not r['listen'] and
            (i==0 or frames[i-1]['listen'] or frames[i-1]['final'])]
    peaks=[max(m['peak'] for m in mic[a:a+8]) for a in (0,20,40)]
    if not all(peaks) or len(starts)!=3 or len(live['turn_ends'])!=3 or any(
            not a<=s<=e<a+20 for a,s,e in zip((0,20,40),starts,live['turn_ends'])):
        raise ValueError('missing stimulus or reply window')
    if any(s.split(' text=',1)[-1] for s in lines+replay_lines if s.startswith('frame=')):
        raise ValueError('unredacted live trace')
    windows=list(rows(lines,'synth='))
    first_pcm=[]
    for a,b in zip(starts,live['turn_ends']):
        found=[w['at'] for w in windows if a<=w['synth']<=b and w['samples']>0 and w['rms']>0]
        if not found or found[0]<frames[a]['at']:
            raise ValueError('missing reply audio')
        first_pcm.append(found[0])
    marks=list(rows(lines,'prompt='))
    delays=[]
    if marks:
        if [v['prompt'] for v in marks]!=[0,1,2]:
            raise ValueError('invalid prompt sequence')
        for i,v in enumerate(marks):
            if v['replies']!=3 or not 20000*i<v['end_est']<=20000*i+7500 or not (
                    v['end_est']<v['onset_ms']<20000*(i+1)):
                raise ValueError('incomplete response timing')
            delays.append(round(v['onset_ms']-v['end_est'],2))
    lag=stats(max(0,f['at']-(f['frame']+1)*1000-30) for f in frames)
    return dict(pid=int(start['pid']),units=n,overflow=cap['overflow'],underflow=out['underflow'],
        callbacks=int(cap['callbacks']),capture_ms=cap['end_ms'],callback_gap_ms=cap['gap_ms'],
        active_rtf=round(work,5),wall_rtf=round(live['input_rtf'],5),
        drain_rtf=round(paced['drain_ms']/(n*1000),5),unpaced_rtf=round(replay['input_rtf'],5),
        render_seconds=out['render']/24000,overlap_seconds=out['overlap']/24000,
        first_render_ms=out['first_ms'],last_render_ms=out['last_ms'],cancelled_samples=out['cancelled'],
        turn_starts=starts,turn_ends=live['turn_ends'],same_boundaries_and_length=match,
        input_peaks=peaks,turn_pcm_ms=first_pcm,estimated_reply_ms=delays,
        after_decision_ms=[round(t-frames[i]['at'],2) for t,i in zip(first_pcm,starts)],
        end_backlog_ms=round(total['ms']-cap['end_ms'],2),
        lag_ms=lag,prefill_ms=live['prefill_ms'],reads_over_10ms=live['reads_over_10ms'],
        requested_gib=live['requested_gib'],gdn_ms=live['pf_ms']['gdn']['mean'])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('live','throughput','peer'):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    print(json.dumps(check(args.live,args.throughput,args.peer),indent=2))

