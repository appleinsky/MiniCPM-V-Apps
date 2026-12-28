"""Test the production OMOK turn loop with a deterministic target, then check
the actual joined gate code on AArch64. No model or device is required.
Usage: python3 check_qwen4_omok.py <CMake-overlay> clang++ qemu-aarch64
"""
import subprocess
import sys
import tempfile
from pathlib import Path

engine = (Path(sys.argv[1]) / "ggml_qwen4_35b_bench.cpp").read_text("utf8")


def span(start, end):
    i = engine.index(start)
    return engine[i:engine.index(end, i)]


worker = span("class OmokLmWorker {", "static bool runQwenLm(")
loop = span("        const int dfMaxB = (effMode == 3) ? 8 : 12;", "\n    }\n\n    double finalHitPct")
gates = span("static inline void projectDecodeGateRows(", "static void matmulQ4x4BatchStrided(")
if "omok.target(" not in loop or "propose(afterTok, left)" not in loop:
    raise RuntimeError("Missing in-plan proposal chain")

host = r"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
#define GGML_ASSERT assert
""" + worker + r"""
static int eosPos, eosId, pattern, stopRound, launches, mode;
static bool usePlan;
static int winner(int pos) { return pos==eosPos ? eosId : pos+100; }
struct Kirin9050DenseExecutor {};
struct Kirin9050MoeLut24GrpExecutor {};
struct Timers { double df5LMs=0,dfLmMs=0,dfCbMs=0,moeNpuMs=0; };
struct BenchOut {
    Timers timers;
    int expHits=1,expMisses=0;
    std::vector<int32_t> top1PerTok;
};
struct Qwen4Engine {
    int totalSeen=0, taps=0;
    std::vector<int32_t> activeHistoryToks;
    std::vector<float> dfTapsOut;
    Timers timers;
    struct Tok { int eosId()const{return 99;} int imEndId()const{return 98;} int imStartId()const{return 97;} } tok;
    struct Snap { int seen; };
    using VerifySnap=Snap;
    Snap *activeSnap=nullptr;
    void *activeRepPen=nullptr;
    float lmLastTop1Prob=0;
    struct AdaptiveDflashCtrl {
        float emaAcc=1;
        int step=0;
        bool wantPureAr(){return ((pattern+step)%7)==3;}
        int chooseDraftBlock(int B,float){return 2+(pattern+step)%(B-1);}
        int chooseVerifyK(float*,int n,float){return (pattern+step)%(n+1);}
        void onArStep(float){++step;}
        void onVerifyResult(int,int){++step;}
    };
    struct DraftFeedback {
        void observe(int32_t*,int32_t*,int,int,int){}
        void auditCut(int32_t*,int32_t*,int sent,int available,int hits,bool,int,int){
            assert(sent>0 && sent<=available && hits>=0 && hits<=sent);
        }
        int choose(int n,float*,int,float,float){return n;}
    };
    struct Experts { float recentMissRate(){return .1f;} } experts;
    struct History {
        int n=0;
        void prepareBatch(int32_t *x,int len){assert(x[0]==winner(n)&&len>=1&&len<=12);}
        void pushToken(int t){assert(t==winner(n++));}
        bool isSlot0HardBanned(int){return false;}
        void noteToken(int t){pushToken(t);}
        void append(int t){pushToken(t);}
        int sufCooldown=0;
        void onVerifyResult(bool,int){}
        int propose(int anchor,int k,int32_t *out,int *len,bool *cursor,int,int,int){
            assert(anchor==winner(n));
            if ((pattern+n)%5!=0) return 0;
            *len=6;*cursor=true;
            for(int j=0;j<k;++j)out[j]=winner(n+j+1)+int(j>=pattern%8);
            return k;
        }
    } repPenBuf,draftVocab,suffixDrafter;
    void proposeDflash2Block(int anchor,int pos,int32_t *out,int,int B,float*,DraftFeedback*){
        assert(pos==totalSeen&&pos==taps&&anchor==winner(pos));
        for(int j=0;j<B-1;++j) out[j]=winner(pos+1+j)+int(j==(pattern+pos)%12);
    }
    void captureVerifySnap(Snap &s){s.seen=totalSeen;}
    void commitOrRollbackVerifySnap(Snap &s,int32_t*,int count,int S,bool){
        assert(!activeSnap&&s.seen+S==totalSeen&&count>=1&&count<=S);
        totalSeen=s.seen+count;
    }
    void appendDflashContext(float*,int pos,int n){assert(pos==taps);taps+=n;assert(taps==totalSeen);}
};
static BenchOut oracle(Qwen4Engine &e,const int32_t *x,int S) {
    assert(S>0&&S<=(mode==3?8:12)&&x[0]==winner(e.totalSeen));
    assert((e.activeSnap!=nullptr)==(S>1));
    BenchOut r;
    for(int j=0;j<S;++j)r.top1PerTok.push_back(winner(++e.totalSeen));
    return r;
}
struct Qwen4OmokPlan {
    int backend=0,gateJoins=0,exports=0;
    Qwen4OmokPlan *plan=this;
    std::function<void(Kirin9050DenseExecutor*,Kirin9050MoeLut24GrpExecutor*)> launch;
    struct { int uses=0; } lmWorker;
    int32_t ids[12]={},result[16]={};
    int32_t *input(){return ids;}
    int32_t *output(){return result;}
    bool build(Qwen4Engine&,int,int){return usePlan;}
    void target(Qwen4Engine&e,void*,void*,const int32_t *x,int S,BenchOut &out){out=oracle(e,x,S);}
};
struct DecodeGraphBatch {
    bool build(Qwen4Engine&,int,int,int,bool){return pattern%2;}
    BenchOut step(Qwen4Engine&e,int,const std::vector<int32_t>&x,bool){return oracle(e,x.data(),x.size());}
};
static BenchOut run_40l_ggml(Qwen4Engine&e,int,const std::vector<int32_t>&x,bool,bool,bool,bool,bool){
    return oracle(e,x.data(),x.size());
}
static constexpr int GGML_STATUS_SUCCESS=0;
static int ggml_backend_graph_plan_compute(int,Qwen4OmokPlan* p){
    ++launches;
    p->launch(nullptr,nullptr);
    return 0;
}
static void emitEvt(int,int,const char*){assert(false);}
static double nowMs(){return 1;}
static int replay(int maxGen,int effMode) {
    Qwen4Engine eng;
    struct { std::atomic<bool> cancel{false}; int b_npu=1,schedNpu=1; } rt;
    Timers decT;
    int genToks=0,nextTok=winner(0),on_event=0,user_data=0;
    int dfFirstHits=0,dfAccepted=0,dfVerified=0,dfDrafted=0,dfAttempts=0,dfAnchorOnly=0;
    int omokLm=0,omokGates=0,omokExports=0,omokRounds=0,omokTail=0,omokChains=0;
    int arFallbackRounds=0,verifyRows=0,decRounds=0,sufRounds=0,sufToks=0,decHits=0,decMiss=0;
    double sumDraftMs=0,sumVerMs=0,sumRollMs=0,decNpuMs=0,tDecStart=0;
    Qwen4Engine::DraftFeedback dfFeedback;
    auto accumDecTimers=[&](BenchOut&){if(stopRound && decRounds+1==stopRound)rt.cancel=true;};
    auto emitTokenPiece=[&](int t,double,double,double){assert(t==winner(genToks)&&genToks<eosPos);};
    launches=0;
    {
""" + loop + r"""
    }
    assert(eng.activeSnap==nullptr && eng.totalSeen==eng.taps);
    assert(eng.activeHistoryToks.size()==(size_t)eng.totalSeen);
    for(int i=0;i<eng.totalSeen;++i)assert(eng.activeHistoryToks[i]==winner(i));
    if(!rt.cancel) {
        assert(genToks==std::min(eosPos,maxGen));
        assert(eng.totalSeen==genToks+int(eosPos<=maxGen));
    }
    assert(eng.totalSeen==genToks||eng.totalSeen==genToks+1);
    assert(launches==omokRounds+omokTail && omokRounds==(usePlan?decRounds:0));
    assert(omokChains==std::max(0,omokRounds-1));
    assert(dfAttempts+arFallbackRounds+sufRounds==decRounds);
    assert(dfAccepted<=dfVerified&&dfVerified<=dfDrafted&&dfFirstHits<=dfAccepted);
    return genToks;
}
int main() {
    int cases=0;
    for(mode=2;mode<=4;++mode)for(pattern=0;pattern<18;++pattern)
    for(eosId=98;eosId<=99;++eosId)for(eosPos=0;eosPos<=20;++eosPos)for(stopRound=0;stopRound<=3;++stopRound)
    for(int budget:{1,4,8,12,25}){
        usePlan=false;int ref=replay(budget,mode);
        usePlan=true;assert(replay(budget,mode)==ref);
        ++cases;
    }
    OmokLmWorker w;
    int result=0;
    for(int i=1;i<=4096;++i) {
        auto task=[&]{result=i;};
        w.start(task);
        w.finish();
        assert(result==i);
    }
    std::cout<<cases<<" paired turn replays and "<<w.uses<<" LM handoffs passed\n";
}
"""

quant = span("struct ActQ8 {", "\n};") + "\n};"
sigmoid = span("static inline float32x4_t fastSigmoid4(", "\n}") + "\n}"
hc = span("    void runCpuMhc(", "    void runSharedExpertCpu(")
mixer = hc[hc.rindex("        pool->parallelFor(S,"):].rsplit("\n    }",1)[0]
if "if (exportAct) actA[t].quantize(ox, kHidden);" not in mixer:
    raise RuntimeError("No inline producer quantization")

arm = r"""
#include <arm_neon.h>
#include <stddef.h>
namespace std {
template<class T> T min(T a,T b){return a<b?a:b;}
template<class T> T max(T a,T b){return a>b?a:b;}
}
constexpr int kHidden=2048;
struct ThreadPool {
    int size;
    template<class F> void parallelFor(int n,F f,int c) {
        if(size)c=size;
        for(int i=n;i>0;i-=c)f(std::max(0,i-c),i);
    }
};
// Stand-in for std::vector in a freestanding AArch64 binary.
namespace std {
template<class T> struct vector {
    T v[2048];
    int len;
    int size() const {return len;}
    T *data(){return v;}
    T &operator[](int i){return v[i];}
    void resize(int n){len=n;}
};
}
""" + gates + quant + sigmoid + r"""
constexpr int kHcHidden = 8192;
struct HC {float x[12*kHcHidden]; float* data(){return x;}};
static HC normed,mixHi;
static float oldX[12*kHidden],newX[12*kHidden];
static ActQ8 before[12],after[12];
void mix(ThreadPool *pool, int S, ActQ8 *actA, float *outX, bool exportAct) {
""" + mixer + r"""
}
int checkExport() {
    for(int i=0;i<12*kHcHidden;++i){
        normed.x[i]=(i%199-95)*0.0123f;
        mixHi.x[i]=(i%67-35)*0.1089f;
        if(i%kHidden<64)normed.x[i]=0;
    }
    ThreadPool pool{1};
    for(int S=12;S>=1;--S){
        mix(&pool,S,before,oldX,false);
        for(int i=0;i<S;++i)before[i].quantize(oldX+i*kHidden,kHidden);
        for(int i=0;i<S;++i)after[i].q[5]=123;
        mix(&pool,S,after,newX,true);
        for(int i=0;i<S;++i){
            for(int j=0;j<kHidden;++j){
                if(oldX[i*kHidden+j]!=newX[i*kHidden+j])return 20;
                if(before[i].q[j]!=after[i].q[j])return 21;
            }
            for(int j=0;j<kHidden/64;++j){
                if(before[i].scales[j]!=after[i].scales[j])return 22;
                if(before[i].sum8[j]!=after[i].sum8[j])return 23;
            }
        }
    }
    return 0;
}
static float wa[32*kHidden], wb[32*kHidden], x[12*kHidden];
static float a[385],b[385],p[385],q[385];
constexpr int steps[]={0,1,7,16,32,53,128,512,3200};
int run(){
    for(int i=0;i<32*kHidden;i++){
        wa[i]=(i%91-45)*0.00029f;
        wb[i]=(i%53-25)*0.00062f;
        if(i<12*kHidden)x[i]=(i%37-18)*0.015f;
    }
    for(int S=1;S<=12;++S){
        projectDecodeGateRows(wa,wb,x,p,q,S,0,32);
        for(int step:steps){
            ThreadPool pool{step};
            for(int i=0;i<385;++i)a[i]=b[i]=99;
            volatile int hits[3072];
            for(int i=0;i<3072;++i)hits[i]=0;
            OmokGates g{wa,wb,x,a,b,S};
            runProjectionStrips(pool,&g,3072,[&](int l,int h){
                for(int j=l;j<h;++j)++hits[j];
            },16);
            for(int i=0;i<3072;++i)if(hits[i]!=1)return 1;
            for(int i=0;i<S*32;++i)if(a[i]!=p[i]||b[i]!=q[i])return S+2;
            if(a[S*32]!=99||b[S*32]!=99)return 16;
        }
    }
    return checkExport();
}
extern "C" __attribute__((noreturn)) void _start(){
    register long code asm("x0")=run();
    register long call asm("x8")=93;
    asm volatile("svc 0" :: "r"(code),"r"(call):"memory");
    __builtin_unreachable();
}
"""

with tempfile.TemporaryDirectory() as tmp:
    out = str(Path(tmp) / 'test')
    for source, flags, cmd in [
        (host, ['-pthread'], [out]),
        (arm, ['-target','aarch64-linux-gnu','-march=armv8.6-a+fp16+i8mm','-fuse-ld=lld',
               '-ffreestanding','-nostdlib','-fno-stack-protector','-static'], [sys.argv[3],'-cpu','max',out])
    ]:
        subprocess.run([sys.argv[2],'-std=c++17','-O2',*flags,'-x','c++','-','-o',out],
                       input=source, text=True, check=True)
        subprocess.run(cmd,check=True,timeout=60)
print('108 AArch64 joined gate checks passed, including coalesced ranges and guards')

print('12 AArch64 mHC export checks passed for output, Q8, scales and sum8')
