"""Build O55 W4A8 grouped SiLU MoE for the two pinned Kirin variants."""
from pathlib import Path
import os, re, sys
from gen_ascend import once

def generate(root, dst, chip, k32=False):
    base=root/'ascendc'/('kirin'+chip)
    out=dst/('qwen4_'+chip)
    out.mkdir(exist_ok=True,parents=True)
    stem='qwen4_moe_lut24_grp_'+chip
    for name in [stem+'.cpp',stem+'.py','host_'+chip+'_ops.cpp','gen_'+chip+'_onnx.py','build_'+chip+'_ops.sh']:
        s=(base/name).read_text(encoding='utf8')
        if name==stem+'.cpp':
            s=once(s,'kGuExpBytes  = 524288ULL','kGuExpBytes  = 1048576ULL')
            s=once(s,'kGuTileBytes = 65536ULL','kGuTileBytes = 131072ULL')
            # Both projections now use the same pair of ping-pong buffers.
            # Release MTE2 only after the vector gather has consumed the I4 tile.
            s=re.sub(r'^.*(?:constexpr uint32_t kQ2HalfSz|LocalTensor<\w+>\s+i4Mid).*?\n','',s,flags=re.M)
            start=s.index('                    GatherByteToU16',s.index('DataCopy(q2Nxt'))
            end=s.index('                    SetFlag<HardEvent::V_MTE3>',start)
            gather=next(l for l in s[start:end].splitlines() if 'i8UbU16' in l)
            s=s[:start]+'''                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
'''+gather.replace('i4MidU8','q2Cur')+'''
                    SetFlag<HardEvent::V_MTE2>(curEvt);
'''+s[end:]
            s=s.replace('kQ2HalfSz','kI4HalfSz')
            if k32:
                # The converter already interleaves K32 blocks in Cube order.
                # One contiguous UB-to-L1 copy replaces 4 or 8 strided copies.
                a=s.index('    DataCopyParams splitP',s.index('inline void SplitI8ToL1FractalMoe'))
                b=s.index('\n}',a)
                s=s[:a]+'    DataCopy(dstL1, srcUbI8, kL0bSz);'+s[b:]
        if name.startswith('gen_'):
            s=once(s,'"wGuQ2",     TensorProto.INT8,  [32, 524288]', '"wGuQ2",     TensorProto.INT8,  [32, 1048576]')
        if name.startswith('build_'):
            s=s.replace('src="$WFP_ROOT/qwen4_', 'src="$O55_ROOT/qwen4_').replace('omg_root="$WFP_ROOT/qwen4_9050/omg"','omg_root="$O55_ROOT/omg"')
            s=s[:s.index('    build_one moe_grp 1056')]+'fi\n'
            s=once(s,'wGuQ2:32,524288','wGuQ2:32,1048576')
        def rename(t):
            return t.replace('Qwen4MoeLut24Grp','O55MoeK32Grp' if k32 else 'O55MoeW4Grp').replace('qwen4_moe_lut24_grp','o55_moe_k32_grp' if k32 else 'o55_moe_w4_grp').replace('wGuQ2','wGuI4')
        (out/rename(name)).write_bytes(rename(s).encode())

if __name__=='__main__':
    for chip in ['9035','x90']: generate(Path(os.environ['QWEN4_ROOT']),Path(sys.argv[1]),chip,'--k32' in sys.argv[2:])
