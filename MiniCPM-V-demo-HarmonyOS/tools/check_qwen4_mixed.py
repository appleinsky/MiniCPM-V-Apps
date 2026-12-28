"""Compare the tiled mixed-expert path with separate multi/single dispatch on AArch64.
Usage: python3 check_qwen4_mixed.py <source-directory> clang++ qemu-aarch64
"""
from pathlib import Path
import sys
import subprocess
import tempfile

source = Path(sys.argv[1])
weights = (source / 'kirin_superkernels.hpp').read_text(encoding='utf8')
repack = (source / 'kirin_repack.hpp').read_text(encoding='utf8')


def method(name):
    start = weights.index(name)
    end = weights.index('\n    }', start)
    return weights[start:end+6] + '\n'


q = repack.index('static inline void quantizeVecToI8_NEON(')
quantize = repack[q:repack.index('\n}', q)+2]
lo = weights.index('    template <int NPairs>\n    static inline void computeLut24GuTilesSmmla')
hi = weights.index('\n#endif', weights.index('    static inline void computeLut24ExpertsMultiTokFlatParallel_NEON', lo))
multi = weights[lo:hi]
single = method('    template <typename ParForFn>\n    static inline void computeLut24ExpertsMultiTokS1FlatParallel_NEON')
# Freestanding binary for hosts without an ARM sysroot. Only the container
# implementation is replaced. Calls use one worker and reversed tile order.
code = r"""
#include <arm_neon.h>
#include <stddef.h>
#define thread_local static
#define lrintf __builtin_lrintf
#define fabsf __builtin_fabsf
extern "C" void *memcpy(void *d,const void *s,size_t n) {
    for(size_t i=0;i<n;++i) ((volatile char*)d)[i]=((const char*)s)[i];
    return d;
}
extern "C" void *memset(void *d,int v,size_t n) {
    for(size_t i=0;i<n;++i) ((volatile char*)d)[i]=(char)v;
    return d;
}
namespace std {
template<class T> inline T min(T x,T y) {return x<y?x:y;}
template<class T> inline T max(T x,T y) {return x>y?x:y;}
template<class T> struct vector {
    alignas(64) T items[262144/sizeof(T)];
    size_t used;
    T *data(){return items;}
    size_t size()const{return used;}
    void resize(size_t n){if(n>262144/sizeof(T))__builtin_trap();used=n;}
};
}
constexpr size_t kGuQ2Bytes=524288, kGuRowDBytes=4096, kDnI4Bytes=524288,
                 kDnQ3Bytes=393216, kDnQ2Bytes=262144, stride=1060864;
""" + quantize + '\n' + ''.join(method('    static inline '+name+'(') for name in [
    'int32_t preDeintLut2bX_NEON','int32_t preDeintI4H_NEON','void matvecDnQ2One_NEON',
    'void matvecLut2b16x64_NEON','void matvecI416x64One_NEON','void matvecDnQ3One_NEON',
    'float32x4_t fastSigmoid4_SK']) + multi + '\n' + single + r"""
static unsigned seed=312;
static unsigned randomByte(){seed=seed*1664525u+1013904223u;return seed>>24;}
alignas(64) static uint8_t blobs[3][stride];
alignas(64) static int8_t x[12*2048];
alignas(64) static float expected[48*2048+32], got[48*2048+32];
static int check() {
    for(auto &v:x)v=(int8_t)(randomByte()%255-127);
    for(int t=0;t<3;++t){
        auto *b=blobs[t];
        for(size_t k=0;k<stride;++k)b[k]=randomByte();
        auto *g=(float*)(b+kGuQ2Bytes);
        auto *d=(float*)(b+kGuQ2Bytes+kGuRowDBytes+(t==2?kDnQ2Bytes:(t==1?kDnQ3Bytes:kDnI4Bytes)));
        for(int i=0;i<1024;++i)g[i]=(1+i%7)*.00025f;
        for(int i=0;i<2048;++i)d[i]=(1+i%9)*.000125f;
    }
    auto serial=[](int n,auto &&f,int){f(0,n);};
    auto reverse=[](int n,auto &&f,int){for(int i=n;i>0;--i)f(i-1,i);};
    float sc[12]={.012f,.020f,.008f,.014f,.016f,.015f,.009f,.018f,.013f,.005f,.025f,.01f};
    for(int S=2;S<=12;++S) for(int tier=0;tier<3;++tier) for(int wave=0;wave<3;++wave){
        int nm=wave+1, ns=wave==0?1:wave==1?5:9;
        MultiTokExpDesc desc[16]={};
        const uint8_t *ptrs[16];uint8_t tiers[16];float wts[16];int tids[16];
        int offset=0;
        for(int i=0;i<nm+ns;++i){
            auto &d=desc[i];d.tierType=(tier+i)%3;d.blob=blobs[d.tierType];
            d.cnt=i<nm?std::max(2,S-i):1;d.outBase=offset;offset+=d.cnt;
            for(int j=0;j<d.cnt;++j){d.toks[j]=(i+j)%S;d.wts[j]=.03125f*(j+1+i);}
            if(i>=nm){int k=i-nm;ptrs[k]=d.blob;tiers[k]=d.tierType;tids[k]=d.toks[0];wts[k]=d.wts[0];}
        }
        for(int i=0;i<48*2048+32;++i)expected[i]=got[i]=-997.f;
        computeLut24ExpertsMultiTokFlatParallel_NEON(desc,nm,x,sc,S,expected+16,serial);
        computeLut24ExpertsMultiTokS1FlatParallel_NEON(ptrs,tiers,wts,tids,ns,x,sc,S,
            expected+16+desc[nm].outBase*2048,serial);
        computeLut24ExpertsMultiTokFlatParallel_NEON(desc,nm+ns,x,sc,S,got+16,reverse);
        for(int i=0;i<48*2048+32;++i){
            if(__builtin_bit_cast(uint32_t,expected[i])!=__builtin_bit_cast(uint32_t,got[i]))return 10*S+3*tier+wave;
            if(i<16||i>=16+2048*offset){ if(got[i]!=-997.f)return 71; }
            else if(got[i]==-997.f || !__builtin_isfinite(got[i])) return 72;
        }
    }
    return 0;
}
extern "C" __attribute__((noreturn)) void _start(){
    register long result asm("x0")=check();
    register long nr asm("x8")=93;
    asm volatile("svc 0" :: "r"(result),"r"(nr):"memory");
    __builtin_unreachable();
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / 'mixed'
    subprocess.run([sys.argv[2], '-std=c++17', '-target', 'aarch64-linux-gnu',
                    '-march=armv8.6-a+fp16+i8mm', '-O3', '-ffreestanding', '-nostdlib',
                    '-fuse-ld=lld', '-fno-stack-protector', '-static', '-x', 'c++', '-', '-o', str(exe)],
                   input=code, text=True, check=True)
    subprocess.run([sys.argv[3], '-cpu', 'max', str(exe)], check=True, timeout=90)
print('99 mixed MoE cases passed: SDOT/SMMLA, S=2..12, I4/Q3/Q2, reversed tiles and output guards')
