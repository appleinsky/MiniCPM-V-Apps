"""Combine three mono 16-bit WAV prompts into a 54-second acoustic test cue."""
import argparse
from pathlib import Path
import wave

import numpy as np


def cue(paths):
    out=np.zeros(54*24000,dtype='<i2')
    for path,t in zip(paths,(1,21,41)):
        with wave.open(str(path),'rb') as w:
            if w.getnchannels()!=1 or w.getsampwidth()!=2 or not 0<w.getnframes()<=7*w.getframerate():
                raise ValueError("expected mono PCM16 up to seven seconds")
            x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(float)
            y=np.interp(np.arange(round(len(x)*24000/w.getframerate()))*w.getframerate()/24000,
                        np.arange(len(x)),x)
            peak=np.max(np.abs(y))
            if not peak:
                raise ValueError('empty prompt')
            out[t*24000:t*24000+len(y)]=y*(20000/peak)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('prompts',type=Path,nargs=3)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    cue(args.prompts).tofile(args.output)
