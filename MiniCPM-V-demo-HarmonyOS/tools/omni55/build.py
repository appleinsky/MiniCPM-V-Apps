"""Build an isolated replay HAP using the app's existing signing configuration."""
import argparse, hashlib, os, shutil, subprocess, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CPP = ROOT / 'entry/src/main/cpp'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('output', type=Path, help='New signed test HAP outside the source tree')
    args = ap.parse_args()
    dest = args.output.resolve()
    if dest.exists() or ROOT in dest.parents:
        raise ValueError("choose a new HAP path outside the app")
    for key in ('O55_SRC', 'QWEN4_ROOT'):
        if key not in os.environ or not Path(os.environ[key]).is_dir():
            raise RuntimeError('Set ' + key)
    hvigor = shutil.which("hvigorw.bat") or shutil.which("hvigorw")
    if not hvigor:
        raise RuntimeError("add the DevEco Studio hvigor bin directory to PATH")
    index = ROOT/'entry/src/main/ets/pages/Index.ets'
    cm = CPP/'CMakeLists.txt'
    dt = CPP/'types/libentry/Index.d.ts'
    hap = ROOT/'entry/build/default/outputs/default/entry-default-signed.hap'
    previous = {p:p.read_bytes() for p in [index,cm,dt]}
    old_hap = hap.read_bytes() if hap.exists() else None
    try:
        shutil.copyfile(HERE/'standalone.cmake',cm)
        shutil.copyfile(HERE/'AudioBench.ets',index)
        dt.write_bytes(previous[dt]+b'\nexport const runAudio55: (filesDir: string) => void;\n')
        hap.unlink(missing_ok=True)
        subprocess.run([hvigor,'--mode','module','-p','product=default','-p','module=entry@default',
                        '-p','buildMode=release','assembleHap','--no-daemon'],cwd=ROOT,check=True)
        with zipfile.ZipFile(hap) as archive:
            so = archive.read("libs/arm64-v8a/libentry.so")
            if b"runAudio55" not in so:
                raise RuntimeError("unexpected native library")
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(hap,dest)
        print('libentry.so SHA256',hashlib.sha256(so).hexdigest())
    finally:
        for path, data in previous.items():
            path.write_bytes(data)
        if old_hap is not None:
            hap.write_bytes(old_hap)
        else:
            hap.unlink(missing_ok=True)

if __name__ == '__main__':
    main()
