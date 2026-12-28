"""Compare native mHC injection and chronological GDN replay with per-token execution.
Usage: python3 check_qwen4_replay.py <overlay-or-src> clang++ qemu-aarch64
"""
from pathlib import Path
import subprocess
import sys
import tempfile

engine = (Path(sys.argv[1]) / 'ggml_qwen4_35b_bench.cpp').read_text('utf8')


def fn(signature):
    pos = engine.index(signature)
    return engine[pos:engine.index('\n}', pos)+2] + '\n'


start = engine.index('                    // The serial kernel rounds')
loop = engine[start:engine.index('                }, 1);',start)]
code = r"""
#include <arm_neon.h>
#include <stddef.h>
namespace std {
    int max(int a,int b){return a>b?a:b;}
    int min(int a,int b){return a<b?a:b;}
}
struct ThreadPool {
    template<class F> void parallelFor(int n, F f, int grain) {
        for(int j=0;j<n;j+=grain)f(j,std::min(n,j+grain));
    }
};
static unsigned seed=15991;
static float sample() {
    seed = seed*1664525U+1013904223U;
    return (int(seed>>16)-32768)*.000017f;
}
""" + fn('static inline void matvecF32(') + fn('static void matmulF32Batch(') + r"""
alignas(64) static float X[16*8192],W[4*8192],Y[16*4+1],ref[16*4+1];
static uint16_t state[32*16384],correct[32*16384];
static uint16_t key[15*16*128],delta[15*32*128];
static float decay[15*32];
static void replay(int h0,int h1,int replaySteps) {
    uint16_t *rStateAll=state;
    const uint16_t *kAll=key,*dAll=delta;
    const float *gAll=decay;
""" + loop + r"""
}
static void sequential(int h,int u) {
    const float16x8_t d = vdupq_n_f16((__fp16)decay[u*32+h]);
    for(int k=0;k<128;++k) {
        auto a = vdupq_n_f16(((__fp16*)key)[(u*16+h/2)*128+k]);
        for(int v=0;v<128;v+=8) {
            auto *p=(__fp16*)correct+(h*128+k)*128+v;
            auto z=vld1q_f16((__fp16*)delta+(u*32+h)*128+v);
            vst1q_f16(p,vfmaq_f16(vmulq_f16(vld1q_f16(p),d),a,z));
        }
    }
}
static int test() {
    ThreadPool pool;
    for(auto &x:X)x=sample();
    for(auto &w:W)w=sample();
    for(int s=1;s<=16;++s) {
        for(int t=0;t<s;++t)matvecF32(W,X+t*8192,ref+t*4,4,8192);
        Y[s*4]=3.0f;
        matmulF32Batch(pool,W,X,Y,s,4,8192);
        if(Y[s*4]!=3.0f)return 51;
        for(int j=0;j<s*4;++j)if(Y[j]!=ref[j])return 52;
    }
    for(int j=0;j<15*16*128;++j)((__fp16*)key)[j]=sample();
    for(int j=0;j<15*32*128;++j)((__fp16*)delta)[j]=sample();
    for(auto &g:decay)g=.84f+.24f*sample();
    for(int steps=1;steps<=15;++steps) {
        for(int i=0;i<32*16384;++i)((__fp16*)state)[i]=((__fp16*)correct)[i]=sample();
        for(int u=0;u<steps;++u)for(int h=0;h<32;++h)sequential(h,u);
        replay(0,7,steps);replay(7,21,steps);replay(21,32,steps);
        for(int i=0;i<32*16384;++i)if(state[i]!=correct[i])return 60+steps;
    }
    return 0;
}
extern "C" void _start() {
    register long status asm("x0")=test();
    register long nr asm("x8")=93;
    asm volatile("svc 0" :: "r"(status),"r"(nr):"memory");
    __builtin_unreachable();
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp)/'replay'
    def run(source):
        subprocess.run([sys.argv[2],'-std=c++17','-target','aarch64-linux-gnu',
            '-march=armv8.6-a+fp16+i8mm','-O3','-fuse-ld=lld','-ffreestanding',
            '-nostdlib','-fno-stack-protector','-static','-x','c++','-','-o',str(exe)],
            input=source,text=True,check=True)
        return subprocess.run([sys.argv[3],'-cpu','max',str(exe)],timeout=60).returncode
    assert run(code)==0
    negative = code.replace('vmulq_f16(a0,dec)','a0')
    assert negative!=code and run(negative)==61
print('AArch64: 16 injection widths, 15 GDN replay lengths and a skipped-decay negative control passed')
