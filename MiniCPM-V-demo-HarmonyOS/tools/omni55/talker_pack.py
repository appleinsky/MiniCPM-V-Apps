"""Stream the official MiniCPM-o 5.5 F16 speech tower into a row-wise Q8 cache."""
import argparse
from pathlib import Path
import gguf
import numpy as np

def pack(path,out):
    g=gguf.GGUFReader(path)
    t={i.name:i.data for i in g.tensors}
    with out.open('wb') as f:
        f.write(b'O55T0001')
        def mat(names):
            w=np.concatenate([t[p+'.weight'] for p in names]).astype('f')
            n,k=w.shape
            sc=np.maximum(abs(w).max(1),1e-9)/127
            np.array([n,k],dtype='<i4').tofile(f)
            sc.astype('<f4').tofile(f)
            np.rint(w/sc[:,None]).clip(-127,127).astype('i1').tofile(f)
        for j in range(20):
            p=f'blk.{j}.'
            for name in ['attn_norm','ffn_norm']: t[p+name+'.weight'].astype('<f4').tofile(f)
            mat([p+'attn_'+n for n in 'qkv'])
            mat([p+'attn_output'])
            mat([p+'ffn_gate',p+'ffn_up'])
            mat([p+'ffn_down'])
        t['output_norm.weight'].astype('<f4').tofile(f)
        mat(['head_code.0'])
        t['emb_code.0.weight'].reshape(6562,768).astype('<f2').tofile(f)
        t['emb_text.weight'].reshape(248144,768).astype('<f2',copy=False).tofile(f)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('gguf',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    pack(args.gguf,args.out)