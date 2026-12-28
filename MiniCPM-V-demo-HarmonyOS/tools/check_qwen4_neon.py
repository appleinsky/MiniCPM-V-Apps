"""Run the production Q4/Q8 SMMLA loops against SDOT on AArch64 Linux.
Usage: python3 check_qwen4_neon.py <source> <clang++> <qemu-aarch64>
"""
from pathlib import Path
import subprocess
import sys
import tempfile

src = (Path(sys.argv[1])/'ggml_qwen4_35b_bench.cpp').read_text('utf8')


weights = (Path(sys.argv[1])/'kirin_superkernels.hpp').read_text('utf8')
unpack = weights[weights.index('    static inline void decompressDnQ2ToDnI4_NEON('):]
unpack = unpack[:unpack.index('\nprivate:')]


def function(mark):
    i=src.index(mark)
    return src[i:src.index('\n}',i)+2]+'\n'


def kernel(bits):
    return (function(f'static inline void matmulQ{bits}x4StripsS1(')
            +'template <int NPairs>\n'+function(f'static inline void matmulQ{bits}x4StripsSmmla('))


pack = src[src.index('        auto packTiles ='):src.index('        if (pool && nTiles >= 8')]
code = r"""
#include <arm_neon.h>
#include <stddef.h>
namespace std { inline int min(int a,int b){return a<b?a:b;} }
template<class T, int N> struct Array {T v[N];const T* data()const{return v;}};
struct ActQ8 {Array<int8_t,8192> q;Array<float,128> scales;Array<int32_t,128> sum8;};
static ActQ8 xs[12];
alignas(64) static uint8_t weights[4*128*264+1024];
alignas(64) static int8_t qPtr[6*128*128];
alignas(64) static float scPtr[6*128*4];
alignas(64) static int32_t sum8Ptr[6*128*4];
static float y[13*24], ref[13*24];
static unsigned seed=123;
static unsigned rnd(){seed=seed*1664525+1013904223;return seed>>16;}
""" + kernel(8)+kernel(4)+unpack +r"""
static uint8_t packed[393216], full[524288], split[524288+2];
static bool checkSplit(int tier){
    for(auto &u:packed)u=uint8_t(rnd());
    split[0]=0x9a;split[524289]=0x5c;
    if(tier==1)decompressDnQ3ToDnI4_NEON(packed,full);
    else decompressDnQ2ToDnI4_NEON(packed,full);
    for(int h=1;h>=0;--h) {
        uint8_t *dst=split+1+h*262144;
        if(tier==1)decompressDnQ3ToDnI4_NEON(packed+h*196608,dst,8192);
        else decompressDnQ2ToDnI4_NEON(packed+h*131072,dst,8192);
    }
    if(split[0]!=0x9a || split[524289]!=0x5c)return false;
    for(int i=0;i<524288;++i)if(full[i]!=split[i+1])return false;
    return true;
}
template<int P> static bool compare(int S, int nb, int bits) {
    const int maxTilePairs=6, nPairs=P;
""" + pack +r"""
    packTiles(0,1);
    int block=bits==4?128:256;
    size_t stride=nb*(block+8);
    for(int i=0;i<13*24;i++)y[i]=ref[i]=-90001.f;
    for(int j=0;j<4;++j) {
        auto *w=weights+j*stride;
        for(int i=0;i<nb*block;++i)w[i]=rnd();
        for(int i=0;i<nb*4;++i)((__fp16*)(w+nb*block))[i]=((int)(rnd()%8191)-4096)*0.00001f;
    }
    for(int t=0;t<S;++t) {
        if(bits==4)matmulQ4x4StripsS1(weights,xs[t],ref+t*24,0,4,nb,stride);
        else matmulQ8x4StripsS1(weights,xs[t],ref+t*24,0,4,nb,stride);
    }
    if(bits==4)matmulQ4x4StripsSmmla<P>(weights,qPtr,scPtr,sum8Ptr,y,0,4,24,nb,stride,S);
    else matmulQ8x4StripsSmmla<P>(weights,qPtr,scPtr,y,0,4,24,nb,stride,S);
    for(int i=0;i<13*24;++i)if(y[i]!=ref[i])return false;
    return true;
}
int run() {
    for (int t=0;t<12;++t) for(int b=0;b<128;++b) {
        int sum=0;
        for(int j=0;j<64;++j)sum+=(xs[t].q.v[b*64+j]=(int)(rnd()%255)-127);
        xs[t].sum8.v[b]=sum*8;xs[t].scales.v[b]=((rnd()%4096)+1)*0.00003f;
    }
    const int lengths[]={4,8,32,128};
    for(int bits=4;bits<=8;bits+=4) for(int nb:lengths) for(int s=2;s<=12;++s) {
        bool ok=false;
#define TEST(p) case p:ok=compare<p>(s,nb,bits);break;
        switch((s+1)/2){TEST(1) TEST(2) TEST(3) TEST(4) TEST(5) TEST(6)}
        if(!ok)return bits*16+s;
    }
    if(!checkSplit(1)||!checkSplit(2))return 201;
    return 0;
}
extern "C" __attribute__((noreturn)) void _start(){
    register long exitcode asm("x0")=run();
    register long exitno asm("x8")=93;
    asm volatile("svc 0" :: "r"(exitcode), "r"(exitno):"memory");
    __builtin_unreachable();
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe=Path(tmp)/'compare'
    subprocess.run([sys.argv[2],'-std=c++17','-target','aarch64-linux-gnu','-march=armv8.6-a+fp16+i8mm','-O3',
                    '-fuse-ld=lld','-ffreestanding','-nostdlib','-fno-stack-protector','-static','-x','c++','-','-o',str(exe)],
                   input=code,text=True,check=True)
    subprocess.run([sys.argv[3],'-cpu','max',str(exe)],check=True,timeout=40)
print('88 Q4/Q8 cases passed: rows 2..12, K=256/512/2048/8192, padded stride and output guards')

print("Full and split Q2/Q3 NEON decompression and output guards passed")
