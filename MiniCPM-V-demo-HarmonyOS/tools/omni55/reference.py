"""Independent CPU float32 reference for real PCM chunks; also checks GPU projector."""
import argparse
from pathlib import Path
import numpy as np
import gguf

def run(models, folder, count):
    audio=gguf.GGUFReader(next(models.glob('audio/*-audio-F16.gguf')))
    weights={t.name:t.data.astype(np.float32) for t in audio.tensors}
    f=audio.fields['filters']
    bands=np.array([f.parts[i][0] for i in f.data],np.float32).reshape(80,201)
    pcm=np.fromfile(folder/'duplex.pcm','<i2').astype('f')/32768
    def linear(x,name):
        return x@weights[name+'.weight'].T+weights.get(name+'.bias',0)
    def ln(x,name):
        return ((x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1e-5)
                *weights[name+'.weight']+weights[name+'.bias'])
    def gelu(x):
        return x*(1+np.tanh(0.79788456*x*(1+0.044715*x*x)))/2
    def conv(x,i):
        w=weights[f'encoder.conv{i}.weight'].transpose(0,2,1).reshape(1024,-1)
        a=np.pad(x,((1,1),(0,0)))
        return gelu(np.concatenate((a[:-2],a[1:-1],a[2:]),1)[::i]@w.T+weights[f'encoder.conv{i}.bias'].reshape(-1))
    past={}
    peak=-10.
    for j in range(count):
        start=max(0,j*100-2)
        samples=pcm[np.abs(np.arange(start,j*100+102)[:,None]*160+np.arange(-200,200))]
        spectrum=np.abs(np.fft.rfft(samples*np.hanning(401)[:-1]))**2
        mel=np.log10(np.maximum(spectrum@bands.T,1e-10))
        peak=max(peak,mel.max())
        a=((np.maximum(mel,-10. if j<4 else peak-8.)+4.)*.25).astype('f')
        pos=50*(j%30)
        x=conv(conv(a,1),2)[int(j>0):][:50]+weights['encoder.positional_embedding'][pos:pos+50]
        for layer in range(24):
            pre=f'encoder.blocks.{layer}.'
            z=ln(x,pre+'attn_ln')
            q,k,v=[linear(z,pre+'attn.'+t).reshape(50,16,64).transpose(1,0,2) for t in ('query','key','value')]
            if pos: k,v=[np.concatenate((a,b),axis=1) for a,b in zip(past[layer],[k,v])]
            past[layer]=(k,v)
            logits=(q@k.transpose(0,2,1))*.125
            p=np.exp(logits-logits.max(2,keepdims=True))
            y=((p/p.sum(2,keepdims=True))@v).transpose(1,0,2).reshape(50,-1)
            x=x+linear(y,pre+'attn.out')
            x=x+linear(gelu(linear(ln(x,pre+'mlp_ln'),pre+'mlp.0')),pre+'mlp.2')
        x=linear(np.maximum(0,linear(ln(x,'encoder.ln_post'),'audio_projector.linear1')),'audio_projector.linear2')
        x.reshape(10,5,2048).mean(1).tofile(folder/f'ref{j}.f32')
    print('reference frames', count)

def compare(models, folder, output):
    gg=gguf.GGUFReader(next(models.glob('tts/*projector*.gguf')))
    w={t.name:t.data.astype('f') for t in gg.tensors}
    x=np.fromfile(output,'<f4').reshape(-1,10,2048+768)
    def cos(a,b):
        return np.sum(a*b,axis=-1)/np.maximum(1e-12,np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
    for j,row in enumerate(x):
        a,b=row.reshape(-1)[:20480].reshape(10,-1),row.reshape(-1)[20480:].reshape(10,-1)
        ref=np.fromfile(folder/f'ref{j}.f32','<f4').reshape(10,-1)
        z=np.maximum(a@w['linear1.weight'].T+w['linear1.bias'],0)@w['linear2.weight'].T+w['linear2.bias']
        print(j,'audio mean/min %.6f %.6f projector min %.7f'%(cos(a,ref).mean(),cos(a,ref).min(),cos(b,z).min()))
        assert np.isfinite(row).all() and cos(a,ref).min()>.90 and cos(b,z).min()>.999

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('models',type=Path)
    ap.add_argument('folder',type=Path)
    ap.add_argument('--count',type=int,default=4)
    ap.add_argument('--compare',type=Path)
    args=ap.parse_args()
    if args.compare: compare(args.models,args.folder,args.compare)
    else:run(args.models,args.folder,args.count)
