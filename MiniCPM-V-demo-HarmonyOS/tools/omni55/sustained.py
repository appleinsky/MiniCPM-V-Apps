"""Check repeated duplex runs. Only return success when all passes meet throughput.
Speech content needs separate review, even with a passing throughput result.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import statistics
import report

def validate(traces, pcm=None):
    if len(traces)<2 or (pcm is not None and len(pcm)!=len(traces)):
        raise ValueError("provide a series of traces and matching PCM files")
    pids=set()
    rates=[]
    rounds=[]
    runtime_ms=0.0
    transitions=[]
    for i,path in enumerate(traces):
        s=report.summary(path)
        lines=path.read_text(encoding='utf8').splitlines()
        start=re.fullmatch(r'start(?: pass=(\d+))? pid=(\d+)',lines[0])
        if not start or int(start[1] or 0)!=i:
            raise ValueError("unexpected pass order")
        pids.add(start[2])
        if len(pids)!=1:
            raise ValueError("process restarted")
        if s.get("kind")!="duplex" or s['open_turn'] or not s['turn_ends'] or s['first_pcm_ms']<0:
            raise ValueError("missing or incomplete reply")
        frames=list(report.rows(lines,"frame="))
        if len(frames)!=36 or any(a['at']>=b['at'] for a,b in zip(frames,frames[1:])):
            raise ValueError("expected 36 ordered frames")
        total,=report.rows(lines,'complete ')
        if min(total['ms'],s['first_pcm_ms'])<0 or max(s['first_pcm_ms'],frames[-1]['at'])>total['ms']+.1:
            raise ValueError("inconsistent end-to-end timing")
        if not s['pcm_seconds'] or not any(r.get('rms',0)>0 for r in report.rows(lines,"synth=")):
            raise ValueError("empty or silent output")
        audio={}
        if pcm is not None:
            import numpy as np
            a=np.fromfile(pcm[i],dtype="<f4")
            n=round(s["pcm_seconds"]*24000)
            if pcm[i].stat().st_size!=4*n or not np.isfinite(a).all() or not np.any(a):
                raise ValueError("invalid PCM")
            # A non-silent first reply can mask a silent follow-up. Report
            # tail energy separately without rejecting natural pauses.
            audio=dict(pcm_sha256=hashlib.sha256(a).hexdigest(),
                       last_second_rms=round(float(np.sqrt(np.mean(a[-24000:].astype(float)**2))),7))
        if i:
            prime=[l for l in lines if l.startswith('prime=')]
            if len(prime)==1:
                transitions.append(float(prime[0].split('=')[1]))
        runtime_ms+=total["ms"]
        rates.append(s["input_rtf"])
        deferred=[j for j,r in enumerate(frames) if r.get('deferred')]
        if any(not frames[j]['listen'] or frames[j].get('margin',0)<=0 or
               (j>0 and frames[j-1].get('deferred')) for j in deferred):
            raise ValueError("invalid onset deferral")
        starts=[]
        for j,frame in enumerate(frames):
            if not frame['listen'] and (j==0 or frames[j-1]['listen'] or frames[j-1].get('final')):
                starts.append(j)
        answer="".join(l.split(" text=",1)[1] for l in lines if l.startswith("frame="))
        rounds.append(dict(run=path.name,rtf=round(rates[-1],4),first_pcm_ms=s['first_pcm_ms'],
                           pcm_seconds=s['pcm_seconds'],prefill_ms=s['prefill_ms'],speaking=s['speaking_frames'],
                           deferred=deferred,turn_starts=starts,turn_ends=s['turn_ends'],max_backlog_ms=round(s['max_backlog_ms'],2),
                           reads_over_10ms=s.get('reads_over_10ms'),text=answer,requested_gib=s.get("requested_gib"),**audio))
    with_reset=None
    if len(transitions)==len(rates)-1:
        with_reset=round((runtime_ms+sum(transitions))/(36000*len(rates)),4)
    same_pcm=None if pcm is None else len({r['pcm_sha256'] for r in rounds})==1
    return dict(same_pcm=same_pcm,rtf_with_reprime=with_reset,pid=next(iter(pids)),mean_rtf=round(statistics.mean(rates),4),
                worst_rtf=round(max(rates),4),throughput_pass=max(rates)<1,
                transitions_ms=transitions,
                same_turn_boundaries=len({(tuple(r['turn_starts']),tuple(r['turn_ends'])) for r in rounds})==1,
                same_text=len({r['text'] for r in rounds})==1,
                same_speaking_frames=len({tuple(r['speaking']) for r in rounds})==1,
                rounds=rounds)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('traces',type=Path,nargs='+')
    ap.add_argument('--pcm',type=Path,nargs='+')
    args=ap.parse_args()
    result=validate(args.traces,args.pcm)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if result["throughput_pass"] else 1)
