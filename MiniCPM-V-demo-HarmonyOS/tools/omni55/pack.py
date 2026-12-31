"""Pack the official Whisper and speech projector GGUFs for the Kirin streaming path."""
from pathlib import Path
import argparse, wave
import numpy as np
import gguf

def pack(folder, samples, out):
    audio=gguf.GGUFReader(next(folder.glob('audio/*-audio-F16.gguf')))
    tts=gguf.GGUFReader(next(folder.glob('tts/*-projector-F16.gguf')))
    w={t.name:t.data for t in audio.tensors}
    assert len(w)==371 and w['encoder.positional_embedding'].shape==(1500,1024)
    # Same orthonormal transform on both operands preserves their dot product.
    def linear(f,*names):
        mats=[w[n+'.weight'] for n in names]
        b=np.concatenate([w.get(n+'.bias',np.zeros(t.shape[0],np.float32)).reshape(-1)
                          for t,n in zip(mats,names)])
        x=np.concatenate(mats).astype(np.float32)
        if x.ndim==3:
            x=x.transpose(0,2,1).reshape(len(x),-1)
            if x.shape[1]==240:x=np.pad(x,((0,0),(0,16)))
        n,k=x.shape
        assert n%128==k%128==0 and k*n<=4194304 and n<=4096 and k<=4096
        if k%512==0:
            for bit in range(9):
                a=x.reshape(-1,2,1<<bit)
                low=a[:,0,:].copy()
                a[:,0,:]+=a[:,1,:]
                a[:,1,:]=low-a[:,1,:]
            x*=np.float32(1/np.sqrt(512))
        scale=np.maximum(np.max(np.abs(x),axis=1),1e-12)/127
        q=np.rint(x/scale[:,None]).clip(-127,127).astype(np.int8)
        np.array([k,n],dtype='<u4').tofile(f)
        q.reshape(n//128,128,k//128,4,32).transpose(0,2,3,1,4).copy().tofile(f)
        scale.astype('<f4').tofile(f)
        b.astype('<f4').tofile(f)
    def norm(f,name):
        for suffix in ['.weight','.bias']:w[name+suffix].astype('<f4').tofile(f)
    with (out/'whisper.s8').open('wb') as f:
        f.write(b'O55A0001')
        filters=audio.fields['filters']
        np.asarray([filters.parts[i][0] for i in filters.data],dtype='<f4').reshape(80,201).tofile(f)
        w['encoder.positional_embedding'].astype('<f4').tofile(f)
        linear(f,'encoder.conv1')
        linear(f,'encoder.conv2')
        for layer in range(24):
            prefix=f'encoder.blocks.{layer}.'
            norm(f,prefix+'attn_ln')
            linear(f,*[prefix+'attn.'+p for p in ['query','key','value']])
            linear(f,prefix+'attn.out')
            norm(f,prefix+'mlp_ln')
            linear(f,prefix+'mlp.0')
            linear(f,prefix+'mlp.2')
        norm(f,'encoder.ln_post')
        for idx in (1,2):linear(f,'audio_projector.linear'+str(idx))
    with (out/'projector.f16').open('wb') as f:
        w={t.name:t.data for t in tts.tensors}
        for i,k in ((1,2048),(2,768)):
            w[f'linear{i}.weight'].reshape(768,k).astype('<f2').tofile(f)
            w[f'linear{i}.bias'].astype('<f4').tofile(f)
    with (out/'duplex.pcm').open('wb') as f:
        for path in sorted(samples.glob('*.wav')):
            with wave.open(str(path)) as a:
                assert (a.getnchannels(),a.getsampwidth(),a.getframerate())==(1,2,16000)
                f.write(a.readframes(a.getnframes()))
    np.array([9419,11,411,369,264,1228,314,279,7455,1785,13,2885,
              488,6512,821,7497,30,5044,3184,728,1092,488,1683,13],dtype='<i4').tofile(out/'input.ids')
    reference=samples.parent.parent/'default_ref_audio/default_ref_audio.wav'
    with wave.open(str(reference)) as a:
        assert (a.getnchannels(),a.getsampwidth(),a.getframerate())==(1,2,16000)
        (out/'reference.pcm').write_bytes(a.readframes(a.getnframes()))
    print('packed', (out/'whisper.s8').stat().st_size, (out/'duplex.pcm').stat().st_size//32000,'seconds')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ['models','samples','out']:parser.add_argument(k,type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    pack(args.models,args.samples,args.out)
