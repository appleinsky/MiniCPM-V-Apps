"""Release an already running and authorized pair of standalone test apps."""
import argparse
import subprocess
import time

def start_pair(hdc, mic, source, bundle):
    if mic == source:
        raise ValueError('need two devices')
    def run(device, command):
        path='data/storage/el2/base/haps/entry/files/o55'
        return subprocess.check_output([hdc,'-t',device,'shell','-b',bundle,'cd '+path+' && '+command],
            timeout=10).decode(errors='replace').strip()
    for device,role in ((mic,'mic'),(source,'source')):
        line=run(device,'test -s '+role+' && tail -1 trace.txt')
        if line!='waiting_for_arm':
            raise RuntimeError('expected '+role+' waiting for arm, got '+line)
    run(mic,'echo 1 > arm')
    start=time.monotonic()
    while time.monotonic()-start<5:
        if 'live_start=1' in run(mic,'tail -6 trace.txt'):
            run(source,'echo 1 > arm')
            print('Peer playback triggered after %.3f s'%(time.monotonic()-start))
            return
        time.sleep(.1)
    raise RuntimeError('mic not ready, playback cancelled')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('hdc')
    p.add_argument('mic')
    p.add_argument('source')
    p.add_argument('--bundle',default='com.huawei.canndemo')
    start_pair(**vars(p.parse_args()))
