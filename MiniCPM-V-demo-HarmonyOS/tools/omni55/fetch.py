"""Download pinned official GGUF modules, with resumable, checked HTTP ranges."""
import argparse, concurrent.futures, hashlib, json, pathlib, subprocess, time
from urllib.parse import quote

def fetch(out, rev, item, workers, modelscope=False):
    name, size = item['rfilename'], item['size']
    dest = out / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    url = f'https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf/resolve/{rev}/{quote(name)}'
    if modelscope:
        url = f'https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-gguf/resolve/master/{quote(name)}'
    def verify(path):
        with path.open('rb') as f:
            h = hashlib.sha256()
            for buf in iter(lambda:f.read(1<<20), b''):
                h.update(buf)
            return h.hexdigest() == item['lfs']['sha256']
    if dest.exists():
        if verify(dest): return
        raise ValueError(f'Unrecognized file {dest}')
    folder = dest.with_suffix('.parts')
    folder.mkdir(exist_ok=True)
    def part(bounds):
        pos, end = bounds
        p = folder / str(pos)
        if p.exists() and p.stat().st_size == end-pos: return p
        for retry in range(6):
            hdr = p.with_suffix('.hdr')
            ret = subprocess.run(['curl','-fsSL','--connect-timeout','10','--max-time','160',
                '-D',str(hdr),'-r',f'{pos}-{end-1}',url,'-o',str(p)+'.tmp'])
            tmp = p.with_suffix('.tmp')
            if (ret.returncode==0 and tmp.stat().st_size==end-pos and
                (end-pos==size or f'bytes {pos}-{end-1}/{size}' in hdr.read_text(errors='replace'))):
                tmp.replace(p)
                hdr.unlink()
                return p
            hdr.unlink(missing_ok=True)
            time.sleep(1+retry)
        raise IOError(f'{name} offset {pos}')
    step=(32 if name.startswith("LCO-") else 8)<<20
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        pieces=list(pool.map(part,[(i,min(i+step,size)) for i in range(0,size,step)]))
    merged=dest.with_suffix('.partial')
    with merged.open('wb') as f:
        for p in pieces: f.write(p.read_bytes())
    if not verify(merged): raise ValueError(f'bad hash: {name}')
    merged.replace(dest)
    for p in pieces:p.unlink()
    print('verified',name,size,flush=True)

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('manifest',type=pathlib.Path)
    ap.add_argument('output',type=pathlib.Path)
    ap.add_argument('modules',nargs='+')
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument("--modelscope", action="store_true", help="use ModelScope, retaining the pinned SHA-256 checks")
    args=ap.parse_args()
    meta=json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    assert meta['id'].lower()=='openbmb/minicpm-o-5_5-gguf'
    for pattern in args.modules:
        matches=[i for i in meta['siblings'] if pattern in i['rfilename'] and i['rfilename'].endswith('.gguf')]
        if not matches: raise ValueError(pattern)
        for item in matches: fetch(args.output,meta['sha'],item,args.workers,args.modelscope)
