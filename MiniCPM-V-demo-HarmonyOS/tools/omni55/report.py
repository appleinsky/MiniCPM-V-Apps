"""Separate throughput of an audio fixture, a wave fixture and the full replay."""
import argparse, json, math, re, statistics
from pathlib import Path

def rows(lines, prefix):
    for line in lines:
        if line.startswith(prefix):
            yield {k:float(v) for k,v in re.findall(r'(\w+)=(-?[\d.]+)',line.split(" text=")[0])}

def stats(values):
    a=sorted(values)
    if not a or not all(math.isfinite(t) and t>=0 for t in a):
        raise ValueError("missing or invalid measurement")
    return dict(n=len(a),mean=round(statistics.mean(a),3),p95=a[math.ceil(len(a)*.95)-1],maximum=a[-1])

def summary(path):
    lines=path.read_text(encoding='utf8',errors='replace').splitlines()
    if not lines or lines[-1]!='done' or any(s.startswith(('error ','pipeline error','ggml abort')) for s in lines):
        raise ValueError('incomplete trace '+str(path))
    out={'run':path.name}
    frames=list(rows(lines,'frame='))
    if frames:
        complete,=rows(lines,'complete ')
        if [r['frame'] for r in frames]!=list(range(int(complete['units']))):
            raise ValueError('missing frames')
        wave=list(rows(lines,'synth='))
        if sum(w['samples'] for w in wave)!=complete['samples']:
            raise ValueError('PCM length mismatch')
        out.update(kind='duplex',input_rtf=complete['ms']/(1000*len(frames)),
                   pcm_seconds=complete['samples']/24000,first_pcm_ms=complete['first_pcm'],
                   open_turn=bool(complete['open_turn']),speaking=sum(1 for r in frames if not r['listen']),
                   prefill_ms=stats(r['prefill'] for r in frames),decode_ms=stats(r['decode'] for r in frames),
                   encoder_ms=stats(r['audio'] for r in frames))
        io=list(rows(lines,'io='))
        if io:
            out.update(requested_gib=round(sum(r['requested_mib'] for r in io)/1024,3),
                       direct_gib=round(sum(r.get('direct_mib',0) for r in io)/1024,3),
                       read_calls=int(sum(r['calls'] for r in io)),
                       reads_over_10ms=int(sum(r['slow10'] for r in io)))
        moe=list(rows(lines,'moe='))
        if moe:
            if [r['moe'] for r in moe]!=list(range(len(frames))) or len(io)!=len(moe):
                raise ValueError('missing MoE counters')
            if any(not (0<=r['hits']<=r['unique']<=r['routes']<=r['total'] and r['waves']>0 and r['total']>0)
                   for r in moe):
                raise ValueError('invalid MoE counters')
            total=lambda k:sum(r[k] for r in moe)
            out.update(mean_k=round(8*total('routes')/total('total'),3),
                       reuse_pct=round(100*total('hits')/total('unique'),2),
                       waves=int(total('waves')),stage_ms=stats(r['stage'] for r in moe),
                       moe_npu_ms=stats(r['exec'] for r in moe))
            if any('tail' in r for r in moe):
                if any('tail' not in r for r in moe):
                    raise ValueError('missing CPU tail')
                out['moe_tail_ms']=stats(r['tail'] for r in moe)
            # Exclude AR work when comparing the same listening workload.
            idle=[m for m,f in zip(moe,frames) if f['listen'] and f['decode']<.1]
            if idle and 'moe_tail_ms' in out:
                out['listen_tail_ms']=stats(m['tail'] for m in idle)
                out['listen_stage_ms']=stats(m['stage'] for m in idle)
        pf=list(rows(lines,'pf='))
        if pf:
            if [r['pf'] for r in pf]!=list(range(len(frames))):
                raise ValueError('missing graph profiles')
            # Per-node times already include the worker-zero barrier.
            fields=('dense','gdn','attn','moe','other','head','barrier','outside')
            if any(not all(k in r for k in fields) for r in pf):
                raise ValueError('missing graph timings')
            out['pf_ms']={k:stats(r[k] for r in pf) for k in fields}
        out['speaking_frames']=[int(r['frame']) for r in frames if not r['listen']]
        out['turn_ends']=[int(r['frame']) for r in frames if r.get('final')]
        out['max_backlog_ms']=max(0,max(r['at']-1000*(1+r['frame']) for r in frames))
        return out
    audio=list(rows(lines,'unit='))
    out.update(kind='fixture',encoder_ms=stats(r['audio'] for r in audio))
    windows=list(rows(lines,'window='))
    if windows:
        end=list(rows(lines,'t2w_wall='))
        samples=sum(r['pcm'] for r in windows)
        if not samples or any(r['sr']!=24000 or r['pcm']!=24000 for r in windows):
            raise ValueError('unexpected audio rate or length')
        if end and (len(end)!=1 or samples!=end[0]['samples']):
            raise ValueError('PCM length mismatch')
        times=[r['at']-(windows[i-1]['at'] if i else 0) if end else r['elapsed'] for i,r in enumerate(windows)]
        ms=end[0]['t2w_wall'] if end else sum(times)
        out.update(t2w_rtf=round(ms*24/samples,5),wave_interval_ms=stats(times),
                   talker_ms=stats(r['elapsed'] for r in rows(lines,'talker=')))
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('traces',type=Path,nargs='+')
    for path in ap.parse_args().traces:
        print(json.dumps(summary(path),ensure_ascii=False))