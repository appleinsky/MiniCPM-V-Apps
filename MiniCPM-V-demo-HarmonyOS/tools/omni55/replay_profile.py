"""Configure only the standalone replay's marker files. Leaves model files intact."""
import argparse
import subprocess

BASE="w4 top2 compact reuse dense k32 lean sparse guard overlap light warm context brief onset adaptive sample ditcpu".split()
ALL=BASE+" q1 share repeat mic source arm hot inline-dit warm-voice voice-onset down-async short-mel mid-mel stage-audio pair-cpu fast-threads lut24 dual-npu talker-q4 talker-lut24 head-q4 dense-w4 ar-top4 mel-steps3 mel-steps4 stream-talk fast-onset early-flush dialog audible spoken voice concise".split()

def profile(chip,repeat=False):
    if chip not in ('9035','x90'):
        raise ValueError(chip)
    return BASE+(['q1','share'] if chip=='x90' else ['hot'])+(['repeat'] if repeat else [])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('hdc')
    parser.add_argument('device')
    parser.add_argument('chip',choices=('9035','x90','clear'))
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--repeat',action='store_true')
    mode.add_argument('--mic',action='store_true')
    mode.add_argument('--source',action='store_true')
    parser.add_argument('--inline-dit',action='store_true',help='run acoustic SMMLA on GGML workers')
    parser.add_argument('--warm-voice',action='store_true',help='prefault voice weights on a 9035 reply')
    parser.add_argument('--voice-onset',action='store_true',help='prefetch after detected input energy')
    parser.add_argument('--down-async',action='store_true',help='overlap shared down with routed experts')
    parser.add_argument('--share',action='store_true',help='overlap shared gate/up with routed experts on 9035')
    parser.add_argument('--short-mel',action='store_true',help='try 14-code opening speech window')
    parser.add_argument('--stage-audio',action='store_true',help='share encoder staging and quantization workers')
    parser.add_argument('--q1',action='store_true',help='enable Maleoon GPU HiFT convolutions on receiver')
    parser.add_argument('--pair-cpu',action='store_true',help='offload resident n==2 experts to CPU pairExpert on X90')
    parser.add_argument('--fast-threads',action='store_true',help='use expanded Thinker/Token2Mel worker threads')
    parser.add_argument('--lut24',action='store_true',help='use 2-bit LUT Gate/Up + 4-bit Down MoE superkernel')
    parser.add_argument('--dual-npu',action='store_true',help='enable dual-stream OH_NNExecutor_RunAsync MoE pipelining')
    parser.add_argument('--talker-q4',action='store_true',help='quantize Talker blocks to Q4_0 group-32 INT4')
    parser.add_argument('--talker-lut24',action='store_true',help='quantize Talker FFN up to Qwen4 2-bit LUT + Q4_0 rest')
    parser.add_argument('--head-q4',action='store_true',help='use mmapped Q4Block4 LM Head (-132 MB page cache)')
    parser.add_argument('--mel-steps4',action='store_true',help='use 4-step Token2Mel Euler ODE')
    parser.add_argument('--mel-steps3',action='store_true',help='use 3-step Token2Mel Cosine ODE')
    parser.add_argument('--stream-talk',action='store_true',help='stream Thinker AR tokens directly into Talker')
    parser.add_argument('--dense-w4',action='store_true',help='quantize Thinker Q4_K dense projections to 4-bit SMMLA/SDOT')
    parser.add_argument('--ar-top4',action='store_true',help='use top-4 (mass>=0.80) MoE routing during AR decode')
    parser.add_argument('--mid-mel',action='store_true',help='use 18-code audible opening speech window')
    parser.add_argument('--fast-onset',action='store_true',help='lower onset deferral threshold to 0.35')
    parser.add_argument('--early-flush',action='store_true',help='VAD-triggered sub-second trailing-silence flush')
    parser.add_argument('--bundle',default='com.huawei.canndemo')
    args=parser.parse_args()
    if args.chip=='clear' and (args.mic or args.source or args.repeat):
        parser.error('clear does not take a test mode')
    files=[] if args.chip=='clear' else profile(args.chip,args.repeat)
    if args.voice_onset and not args.warm_voice:
        parser.error('--voice-onset needs --warm-voice')
    if args.down_async and (args.chip=='clear' or args.source):
        parser.error('--down-async needs a receiver')
    if args.share:
        if args.source or args.chip=='clear':
            parser.error('--share needs a receiver')
        if 'share' not in files:
            files.append('share')
    if args.stage_audio:
        if args.source or args.chip=='clear':
            parser.error('--stage-audio needs a receiver')
        files.append('stage-audio')
    if args.q1:
        if args.source or args.chip=='clear':
            parser.error('--q1 needs a receiver')
        if 'q1' not in files:
            files.append('q1')
    if args.pair_cpu:
        if args.chip!='x90' or args.source:
            parser.error('--pair-cpu needs an X90 receiver')
        files.append('pair-cpu')
    if args.fast_threads:
        if args.source or args.chip=='clear':
            parser.error('--fast-threads needs a receiver')
        files.append('fast-threads')
    for flag,name in ((args.lut24,'lut24'),(args.dual_npu,'dual-npu'),(args.talker_q4,'talker-q4'),(args.talker_lut24,'talker-lut24'),
                      (args.head_q4,'head-q4'),(args.mel_steps4,'mel-steps4'),
                      (args.mel_steps3,'mel-steps3'),(args.stream_talk,'stream-talk'),(args.dense_w4,'dense-w4'),
                      (args.ar_top4,'ar-top4'),(args.mid_mel,'mid-mel'),(args.fast_onset,'fast-onset'),
                      (args.early_flush,'early-flush')):
        if flag:
            if args.source or args.chip=='clear':
                parser.error(f'--{name} needs a receiver')
            files.append(name)
    if args.short_mel and (args.chip=='clear' or args.source):
        parser.error('--short-mel needs a receiver')
    if args.short_mel:
        files.append('short-mel')
    if args.down_async:
        files.append('down-async')
    if args.voice_onset:
        files.append('voice-onset')
    if args.warm_voice:
        if args.source or args.chip!='9035':
            parser.error('--warm-voice needs a 9035 receiver')
        files.append('warm-voice')
    if args.inline_dit:
        if args.source or args.chip=='clear':
            parser.error('--inline-dit needs a model on the receiving device')
        files.append('inline-dit')
    if args.mic:
        files.append('mic')
    if args.source:
        files=['source']
    ops=['cd data/storage/el2/base/haps/entry/files/o55']
    if args.source:
        ops.append('test -s cue.pcm')
    elif files:
        req=['audio.omc','verified.sha256','index.w4','thinker.gguf']
        req.append('moe-lut24.omc' if 'lut24' in files else 'moe-k32.omc')
        ops.extend('test -s '+name for name in req)
    ops.append('rm -f '+' '.join(ALL))
    ops.extend('echo 1 > '+name for name in files)
    ops.extend('test -s '+name for name in files)
    ops.append('echo profile_ok')
    cmd=[args.hdc,'-t',args.device,'shell','-b',args.bundle,' && '.join(ops)]
    out=subprocess.check_output(cmd,timeout=30).decode(errors='replace').strip()
    if out!='profile_ok':
        raise RuntimeError('Check the bundle, device and staged model files. '+out)
    print(args.chip,*files)

if __name__=='__main__':
    main()
