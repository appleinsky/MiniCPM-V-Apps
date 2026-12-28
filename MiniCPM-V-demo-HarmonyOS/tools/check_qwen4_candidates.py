"""Exercise production filtered selector with simulated dot scores and a full-sort oracle."""
from pathlib import Path
import tempfile, subprocess, sys
src=(Path(sys.argv[1])/'ggml_qwen4_35b_bench.cpp').read_text('utf8')
begin=src.index('static void matmulQ4x4Top16BatchFiltered(')
body=src[begin:src.index('\n}',begin)+2]
extra='4096,' if 'int vLim' in body else ''
code=r"""
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <random>
struct ActQ8 {std::vector<int8_t> q;std::vector<float> scales;};
struct ThreadPool {
 template<class F> void parallelFor(int n,F fn,int){
  for(int i=n;i>0;--i)fn(i-1,i);
 }
};
struct DraftVocabFilter {
 static constexpr int kDraftLim=4096;
 bool ready=true;
 struct StripRun{int st0,count;};
 std::vector<StripRun> runs;
 uint8_t baseRowMask[4100]{},ctxInRing[4100]{};
 int ctxCount=1,ctxRing[1]={4096};
};
size_t q4x4StripBytes(int){return 1;}
float dotQ4x4Row(const uint8_t*,int e,const int8_t*,const float* sc,int){return sc[e];}
""" + body + r"""
int main(){
 std::mt19937 rng(23);
 ThreadPool p;
 std::vector<ActQ8> q(16);
 uint8_t data[4096]{};
 for(int trial=0;trial<160;++trial){
  DraftVocabFilter f;
  int S=1+trial%16;
  int32_t ids[16][16],first[34]{},sp[]={4097,4096};
  float vals[16][16],score[34]{};
  std::vector<int> corpus;
  f.ctxInRing[4096]=1;
  for(int st=0;st<990;) {
   int n=1+rng()%24;
   f.runs.push_back({st,n});
   for(int j=st*4;j<(st+n)*4;++j){corpus.push_back(j);f.baseRowMask[j]=1;}
   st+=n+1;
  }
  corpus.push_back(4096);corpus.push_back(4097);
  for(int i=0;i<S;++i){
   auto &x=q[i].scales;
   x.resize(4100);
   for(float &v:x) v=trial%5==0 ? int(rng()%7) : int(rng()%200000)-100000;
   if(i==0 && trial%2==0)for(int j=0;j<64;++j)x[corpus[j]]=200000+j;
  }
  first[0]=first[33]=-23;
  matmulQ4x4Top16BatchFiltered(p,data,q,ids,vals,S,f,"""+extra+r"""64,sp,2,4100,first+1,score+1);
  assert(first[0]==-23 && first[33]==-23);
  for(int i=0;i<S;++i){
   auto gold=corpus;auto &x=q[i].scales;
   std::stable_sort(gold.begin(),gold.end(),[&](int a,int b){return x[a]>x[b];});
   for(int j=0;j<(i?16:32);++j){
    assert((i?ids[i][j]:first[1+j])==gold[j]);
    assert((i?vals[i][j]:score[1+j])==x[gold[j]]);
   }
  }
 }
 puts("160 mixed-width blocks and 1360 selector positions matched exhaustive stable sort");
}
"""
with tempfile.TemporaryDirectory() as root:
 exe=Path(root)/'check'
 subprocess.run([sys.argv[2],'-std=c++17','-O2','-x','c++','-','-o',str(exe)],input=code,text=True,check=True)
 subprocess.run([exe],check=True,timeout=40)
