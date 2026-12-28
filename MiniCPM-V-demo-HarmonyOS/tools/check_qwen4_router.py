"""Run the production FP16 prompt and target routers against a serial AArch64 oracle."""
import sys,subprocess,tempfile
from pathlib import Path
src=(Path(sys.argv[1])/'ggml_qwen4_35b_bench.cpp').read_text('utf8')
a=src.index('    if (S>=96 && K==2048 && N==256) {',src.index('static void matmulFp16Batch('))
body=src[a:src.index('\n#else',a)]
prog=r"""
#include <arm_neon.h>
#include <stddef.h>
struct Pool{template<class F> void parallelFor(int n,F f,int step){for(int i=n-1;i>=0;--i)f(i,i+1);}};
namespace std{
template<class T,T v> struct integral_constant{static constexpr T value=v;};
inline int min(int a,int b){return a<b?a:b;}
}
static constexpr int K=2048,N=256;
alignas(64) static __fp16 x[102*2048],w[K*N];
static float y[102*N+8];
static void run(int S){
 const __fp16 *W=w,*x16Ptr=x;float *Y=y;
 Pool pool;
""" + body + r"""
}
static unsigned seed=237;
static float rnd(){seed=seed*1664525+1013904223;return (int(seed>>16)-32768)*0.00001f;}
static int test(){
 for(auto &v:x)v=(__fp16)rnd();
 for(auto &v:w)v=(__fp16)rnd();
 const int lengths[]={1,2,3,4,96,97,98,99,100,101};
 for(int S:lengths){
  for(auto &v:y)v=10101.f;
  run(S);
  for(int i=S*N;i<102*N+8;++i)if(y[i]!=10101.f)return 3;
  for(int t=0;t<S;++t)for(int e=0;e<N;++e){
   auto result=vdupq_n_f32(0);
   for(int b=0;b<K;b+=128){
    auto acc=vdupq_n_f16(0);
    for(int k=0;k<128;k+=8)
     acc=vfmaq_f16(acc,vld1q_f16(w+e*K+b+k),vld1q_f16(x+t*K+b+k));
    result=vaddq_f32(result,vaddq_f32(vcvt_f32_f16(vget_low_f16(acc)),vcvt_f32_f16(vget_high_f16(acc))));
   }
   if(y[t*N+e]!=vaddvq_f32(result))return 4;
  }
 }
 return 0;
}
extern "C" __attribute__((noreturn)) void _start(){
 register long exitcode asm("x0")=test();
 register long exitno asm("x8")=93;
 asm volatile("svc 0" :: "r"(exitcode),"r"(exitno):"memory");
 __builtin_unreachable();
}
"""
with tempfile.TemporaryDirectory() as tmp:
 exe=Path(tmp)/'router'
 subprocess.run([sys.argv[2],'-std=c++17','-target','aarch64-linux-gnu','-march=armv8.6-a+fp16+i8mm','-O3',
                 '-fuse-ld=lld','-ffreestanding','-nostdlib','-fno-stack-protector','-static','-x','c++','-','-o',str(exe)],input=prog,text=True,check=True)
 subprocess.run([sys.argv[3],'-cpu','max',str(exe)],check=True,timeout=90)
print("153856 router logits and output guards passed on AArch64 for widths 1-4 and 96-101")
