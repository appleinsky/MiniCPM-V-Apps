"""Generate the two device-specific AscendC O55 audio operators from the pinned Kirin source."""
from pathlib import Path
import os, sys

# Reuse the validated 9035 direct FIX path and the X90 L1 staging path.
# Replace only the audio tile geometry and the fused epilogue.
def once(s,old,new):
    if s.count(old)!=1: raise ValueError(old)
    return s.replace(old,new)

def generate(root, dst, chip):
    base=root/'ascendc'/('kirin'+chip)
    out=dst/('qwen4_'+chip)
    out.mkdir(exist_ok=True,parents=True)
    stem='qwen4_vision_s8s8_'+chip
    for name in [stem+'.cpp',stem+'.py','host_'+chip+'_ops.cpp','gen_'+chip+'_onnx.py','build_'+chip+'_ops.sh']:
        s=(base/name).read_text(encoding='utf8').replace('Qwen4VisionS8S8','O55AudioS8').replace('qwen4_vision_s8s8','o55_audio_s8')
        if name==stem+'.cpp':
            s=once(s,'bool hasBias)','bool hasBias, bool gelu)')
            s=once(s,'curM, hasBias);','curM, hasBias, gelu);')
            s=once(s,'bool     hasBias','bool gelu = mUb.GetValue(4) == 1;\n    bool     hasBias')
            # Sigmoid form of tanh-GELU. Keep both 64-wide lanes in registers.
            start=s.index('        __VEC_SCOPE__',s.index('if (hasBias)'))
            end=s.index('    } else {',start)
            body=s[start:end]
            epilogue='                Reg::RegTensor<float> t;\n'
            for x in ['vf0','vf1']:
                epilogue+=f'''                Reg::Mul(t, {x}, {x}, m32);
                Reg::Muls(t, t, -0.071354816f, m32);
                Reg::Adds(t, t, -1.59576912f, m32);
                Reg::Mul(t, t, {x}, m32);
                Reg::Exp(t, t, m32);
                Reg::Adds(t, t, 1.0f, m32);
                Reg::Div({x}, {x}, t, m32);
'''
            fused=once(body,'                Reg::StoreAlign(fPtr + off,      vf0, m32);',epilogue+'                Reg::StoreAlign(fPtr + off,      vf0, m32);')
            s=s[:start]+'        if (gelu) {\n'+fused+'        } else {\n'+body+'        }\n'+s[end:]
            s=s.replace('4608','4096')
        if name.startswith('gen_'):
            a=s.index('elif op_kind == "vision"')
            s=s[:a]+s[a:].replace('10616832','4194304').replace('4608','4096')
        if name.startswith('build_'):
            s=s.replace('src="$WFP_ROOT/qwen4_', 'src="$O55_ROOT/qwen4_').replace('omg_root="$WFP_ROOT/qwen4_9050/omg"','omg_root="$O55_ROOT/omg"')
            a=s.index('    build_one vision')
            s=s[:a]+s[a:].replace('10616832','4194304').replace('4608','4096')
        (out/name.replace('qwen4_vision_s8s8','o55_audio_s8')).write_bytes(s.encode())

if __name__=='__main__':
    for chip in ['9035','x90']: generate(Path(os.environ['QWEN4_ROOT']),Path(sys.argv[1]),chip)
