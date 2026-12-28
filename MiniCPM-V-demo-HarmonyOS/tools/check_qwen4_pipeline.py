"""Exercise the Qwen4 overlay's completion queue, expert staging and verification policy.

Use a POSIX host with a C++17 compiler. Extract the implementation from the
CMake overlay to test exactly the code included by the HarmonyOS build.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile


def span(source, start, stop):
    begin = source.index(start)
    return source[begin:source.index(stop, begin)]


def build(src):
    engine = (src / 'ggml_qwen4_35b_bench.cpp').read_text(encoding='utf8')
    kernels = (src / 'kirin_superkernels.hpp').read_text(encoding='utf8')
    collect = span(engine, '    int collectReadyCold(', '    void waitColdFetch(')
    publish = span(engine, '                    mColdReadyFlags[idx] = 1;\n                    if (++', '\n                }')
    publish = publish.split('                    if (--mDemandLeft')[0]
    gather = span(kernels, '        auto gather = [&](int begin, int end)', '        // 3) Fill expMeta')
    unpack = span(kernels, '    static inline void decompressDnQ2ToDnI4_NEON(', '\nprivate:')
    # Compile the actual target comparison and emission accounting together.
    loop = engine[engine.index('            curK = std::min(curK, remaining - 1);'):]
    compare = span(loop, '            int nAcc = 0;', '            double tr0 = nowMs();')
    counters = span(loop, '                if (!usedSuffix) {', '                if (dfAdaptive && !usedSuffix)')
    groups = span(engine, '            struct ExpGroup {', '            groups.reserve(eids.size());')
    feedback = span(engine, '    struct DraftFeedback {', '    void proposeDflash2Block(')
    reduce_rows = span(engine, '            if (stableRows) {\n                for (const auto & g : groups)', '                timers.moeCpuMs +=')
    sum_rows = span(engine, '        if (stableRows) {\n            const double tr', '            timers.moeCpuMs += nowMs() - tr;')
    select = span(engine, "    static int selectAdaptiveDraftK(", "\n    };")
    return r"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <vector>
using std::vector;
struct Completion {
    std::mutex mColdMu;
    std::condition_variable mColdDoneCv;
    std::atomic<bool> mColdBusy{true};
    vector<uint8_t> mColdReadyFlags;
    int mReadyCount = 0, mWakeAt = 0;
    void publish(int idx) {
        std::lock_guard<std::mutex> lk(mColdMu);
""" + publish + '\n    }\n' + collect + r"""
};
void checkReady(int size, int batch) {
    Completion q;
    q.mColdReadyFlags.resize(size);
    vector<int> data(size, -1), seen(size);
    auto load = [&](int i) { data[i] = i; q.publish(i); };
    const int hot = size / 4;
    for (int i=0; i<hot; ++i) load(i);
    std::thread io([&] {
        vector<std::thread> workers;
        for (int w=0; w<8; ++w) workers.emplace_back([&,w] {
            for (int i=hot+w; i<size; i+=8) {
                std::this_thread::yield();
                load(i);
            }
        });
        for (auto & t : workers) t.join();
        std::lock_guard<std::mutex> lk(q.mColdMu);
        q.mColdBusy.store(false);
        q.mColdDoneCv.notify_all();
    });
    vector<int> ready;
    while (q.collectReadyCold(ready, batch)) {
        assert(std::is_sorted(ready.begin(),ready.end()));
        for (int i : ready) {assert(data[i]==i); assert(++seen[i]==1);}
    }
    io.join();
    for (int n : seen) assert(n==1);
}

constexpr size_t kGuQ2Bytes=524288, kGuRowDBytes=4096, kDnI4Bytes=524288, kDnRowDBytes=8192;
#define memcpyNtArm64 std::memcpy
""" + unpack + r"""
void checkStage(int nExp, int totalRows, bool useDec272, bool mixed) {
    vector<vector<uint8_t>> weight(nExp);
    vector<const uint8_t *> expBlobs(nExp);
    vector<uint8_t> tiers(nExp);
    const uint8_t *expIsQ25 = mixed ? tiers.data() : nullptr;
    for (int e=0; e<nExp; ++e) {
        int t=tiers[e]=mixed?e%3:0;
        size_t down=kDnI4Bytes*(4-t)/4;
        auto &w=weight[e];
        w.resize(kGuQ2Bytes+kGuRowDBytes+down+kDnRowDBytes);
        expBlobs[e]=w.data();
        for(size_t j=0;j<w.size();++j) w[j]=uint8_t(e+j*19+j/37+j/4093);
    }
    vector<uint8_t> g(nExp*kGuQ2Bytes), gs(nExp*kGuRowDBytes), d(nExp*kDnI4Bytes), ds(nExp*kDnRowDBytes);
    struct {uint8_t *pGuQ2,*pGuD,*pDnI4,*pDnD;} sc{g.data(),gs.data(),d.data(),ds.data()};
    vector<int> packedTokIdx(totalRows);
    vector<float> xSc(97), packedRw(totalRows), dstXSc(totalRows), dstRW(totalRows);
    vector<int8_t> x(97*2048), y(totalRows*2048+1,-1);
    auto *dstX=y.data(); auto *xWhtI8=x.data();
    for (int t=0;t<97;++t) {std::memset(x.data()+t*2048,t,2048);xSc[t]=t+0.25f;}
    for (int p=0;p<totalRows;++p) {packedTokIdx[p]=p*11%97;packedRw[p]=p+0.5f;}
    auto parFor=[](int n, auto fn) {
        vector<int> ids(n); std::iota(ids.begin(),ids.end(),0);
        std::shuffle(ids.begin(),ids.end(),std::mt19937(42));
        for(int i:ids)fn(i,i+1);
    };
""" + gather + r"""
    for (int e=0;e<nExp;++e) {
        const int t=tiers[e]; auto *w=expBlobs[e];
        assert(!std::memcmp(g.data()+e*kGuQ2Bytes,w,kGuQ2Bytes));
        assert(!std::memcmp(gs.data()+e*kGuRowDBytes,w+kGuQ2Bytes,kGuRowDBytes));
        auto *down=w+kGuQ2Bytes+kGuRowDBytes;
        assert(!std::memcmp(ds.data()+e*kDnRowDBytes,down+kDnI4Bytes*(4-t)/4,kDnRowDBytes));
        if (!t) assert(!std::memcmp(d.data()+e*kDnI4Bytes,down,kDnI4Bytes));
        else {
            vector<uint8_t> expect(kDnI4Bytes);
            if (t==1) decompressDnQ3ToDnI4_NEON(down,expect.data());
            else decompressDnQ2ToDnI4_NEON(down,expect.data());
            assert(!std::memcmp(expect.data(),d.data()+e*kDnI4Bytes,kDnI4Bytes));
        }
    }
    for(int p=0;p<totalRows;++p) {
        int t=packedTokIdx[p];
        assert(!std::memcmp(dstX+2048*p,xWhtI8+2048*t,2048));
        assert(dstXSc[p]==xSc[t] && dstRW[p]==packedRw[p]);
    }
    assert(y.back()==-1);
}
struct Engine {
""" + select + r"""
    };
};
static void checkWorkerStorage() {
""" + groups + r"""
    groups.emplace_back();
    groups.back().cnt=3;
    const auto *owner=&groups;
    std::thread worker([&] {
        assert(&groups==owner && groups.size()==1 && groups.front().cnt==3);
    });
    worker.join();
    groups.clear();
    std::cout<<"Expert scratch shared with worker passed\n";
}
void checkCommits() {
    struct { struct Tokenizer { int eosId()const{return 99;} int imEndId()const{return 98;} } tok; } eng;
    for(int curK=0;curK<12;++curK) for(int matches=0;matches<=curK;++matches)
    for(int end=-1;end<=curK;++end) for(bool usedSuffix:{false,true}) {
        int dfAttempts=0,dfAnchorOnly=0,dfDrafted=0,dfVerified=0,dfAccepted=0,dfFirstHits=0;
        const int maxGen=13,genToks=0,draftP=11;
        int32_t blk[12]={42},draftBuf[11]={};
        struct { int32_t top1PerTok[12]; } vOut{};
        for(int j=0;j<curK;++j){
            draftBuf[j]=blk[j+1]=end==j?98+(j&1):j;
            vOut.top1PerTok[j]=j<matches?draftBuf[j]:50+j;
        }
        vOut.top1PerTok[curK]=50+curK;
""" + compare + counters + r"""
        bool stops=end>=0 && end<matches;
        int accepted=stops?end:matches;
        assert(nCommit==1+accepted+int(stops));
        assert(hitEos==stops);
        if(!hitEos)assert(afterTok==50+matches);
        assert(dfAttempts==!usedSuffix);
        assert(dfAnchorOnly==(!usedSuffix && curK==0));
        assert(dfAccepted==(usedSuffix?0:accepted));
        assert(dfVerified==(usedSuffix?0:curK));
        assert(dfFirstHits==(!usedSuffix && accepted!=0));
        assert(dfDrafted==(usedSuffix?0:draftP));
    }
    std::cout<<"DFlash target comparisons, suffix exclusion, EOS and commit counts passed\n";
}
void checkPolicy() {
    std::mt19937 gen(42);
    Engine::AdaptiveDflashCtrl ctrl;
    float probs[11];
    for(int trial=0;trial<10000;++trial) {
        const int n=4+int(gen()%8);
        const float rate=(8+gen()%28)/100.f;
        const float alpha=0.055f+0.085f*std::min(1.0f,(rate-0.07f)/0.13f);
        float best=1.f, surv=1.f, expected=1.f;
        int fullScan=0;
        for(int k=1;k<=n;++k) {
            probs[k-1]=(gen()%101)/100.f;
            surv*=probs[k-1];
            expected+=surv;
            const float score=expected/(1.f+alpha*k);
            if(score>best) {best=score;fullScan=k;}
        }
        assert(ctrl.chooseVerifyK(probs,n,rate)==fullScan);
    }
    std::fill_n(probs,11,1.f);
    assert(ctrl.chooseVerifyK(probs,11,0.25f)==11);
    probs[0]=0.01f;
    assert(ctrl.chooseVerifyK(probs,11,0.25f)==0);
    assert(ctrl.chooseVerifyK(probs,11,0.f)>=4);
    assert(ctrl.chooseVerifyK(probs,0,0.25f)==0);
    Engine::AdaptiveDflashCtrl prose;
    for(int i=0;i<40;++i) {
        prose.onVerifyResult(2,2);
        assert(!prose.wantPureAr());
    }
    assert(prose.chooseDraftBlock(12,.09f)==4);
    prose.onVerifyResult(1,3);
    assert(!prose.wantPureAr());
    prose.onVerifyResult(1,2);
    assert(!prose.wantPureAr() && prose.chooseDraftBlock(12,.04f)==2);
    prose.onVerifyResult(1,2);
    assert(!prose.wantPureAr());
    prose.onVerifyResult(1,2);
    assert(prose.wantPureAr());
    prose.onArStep(0.f);
    assert(!prose.wantPureAr());
    prose.onVerifyResult(1,2);
    prose.onVerifyResult(1,2);
    assert(prose.arCooldown==1);
    assert(prose.chooseDraftBlock(12,.08f)==2);
    assert(prose.chooseDraftBlock(12,.01f)==4);
    prose.onArStep(.9f);
    assert(!prose.wantPureAr());
    prose.onVerifyResult(2,3);
    assert(!prose.lowStreak && !prose.probeFailStreak);
    assert(prose.chooseVerifyK(probs,3,.1f)==0);
    probs[0]=.75f; probs[1]=.02f;
    assert(prose.chooseVerifyK(probs,3,.2f)==1);
    // Exercise recovery, repeated misses, and the warm and cold branches.
    int ar=0, last=0;
    for(int i=0;i<10000;++i) {
        if(prose.wantPureAr()){
            ++ar;assert(++last<=1);
            prose.onArStep((gen()%101)/100.f);continue;
        }
        last=0;
        float miss=(gen()%30)/100.f;
        int cap=2+gen()%11, b=prose.chooseDraftBlock(cap,miss);
        assert(2<=b && b<=cap);
        for(int k=0;k<b-1;++k)probs[k]=(gen()%101)/100.f;
        int k=prose.chooseVerifyK(probs,b-1,miss);
        assert(0<=k && k<b);
        int committed=1+gen()%(k+1);
        prose.onVerifyResult(committed,k+1);
        if(committed>1)assert(!prose.wantPureAr());
    }
    assert(ar>0);
    std::cout<<"10000 controller transitions, restart and partial-commit cases passed\n";
    std::cout<<"10000 comparisons against exhaustive prefix search and 4 policy edge cases passed\n";
}
""" + feedback + r"""
static void checkFeedback(){
    {
        DraftFeedback g;
        float base[6]={4.f,3.85f,1.f,.5f,.25f,.1f}, weak[6]={4.f,3.75f,1.f,0.f,0.f,0.f};
        float gain[6]={0.f,1.f}, peak[6]={-2.f,-.05f};
        assert(g.rankTransition(base,weak,gain,peak,0,6,0,.35f)==1);
        assert(g.rankTransition(base,weak,gain,peak,0,6,1,.45f)==1);
        assert(g.rankTransition(base,weak,gain,peak,0,6,0,.56f)==0);
        assert(g.rankTransition(base,weak,gain,peak,0,6,0,NAN)==0);
        assert(g.rankTransition(base,weak,gain,peak,9,6,0,.25f)==9);
        assert(g.rankTransition(base,weak,gain,peak,0,7,0,.25f)==0);
        gain[1]=NAN;
        assert(g.rankTransition(base,weak,gain,peak,0,6,0,.25f)==0);
        gain[1]=1e30f; base[1]=-1e30f;
        assert(g.rankTransition(base,weak,gain,peak,0,6,0,.25f)==0);
        int32_t t[5]={5,6,7,8,9}, d[5]={5,6,1,8,9};
        g.lookOld[0]=9;g.lookNew[0]=5;
        g.lookOld[2]=7;g.lookNew[2]=1;
        g.lookOld[3]=0;g.lookNew[3]=8;
        g.observe(t,d,5,-1,-2);
        assert(g.lookAttempts==2 && g.lookGain==1 && g.lookLoss==1);
        assert(g.reachedLater==2 && g.acceptedLater==1);
        g.auditCut(t,d,5,5,2,false,-1,-2);
        g.auditCut(t,d,5,5,5,false,-1,-2);
        g.auditCut(t,d,3,5,2,false,-1,-2);
        g.auditCut(t,d,2,5,2,true,-1,-2);
        g.auditCut(t,d,2,5,2,false,7,-2);
        g.auditCut(t,d,0,5,0,false,-1,-2);
        assert(!g.unused);
        g.auditCut(t,d,1,5,1,false,-1,-2);
        g.auditCut(t,d,2,5,2,false,-1,-2);
        assert(g.unused==2 && g.unusedHit==1);
        DraftFeedback eos;
        eos.observe(t,t,5,6,7);
        assert(eos.reachedLater==1 && eos.acceptedLater==0);
        // Random ties, truncated lists, bans, extremes and confidence bypass.
        std::mt19937 rng(9050);
        for(int rep=0;rep<10000;++rep){
            int n=2+rng()%5, k=rng()%n, pos=rng()%10;
            for(int j=0;j<n;++j){
                base[j]=int(rng()%9)-4;weak[j]=int(rng()%9)-4;
                gain[j]=int(rng()%15)-7;peak[j]=int(rng()%13)-10;
            }
            auto eval=[&](int j){return !pos ? base[j]+.5f*std::clamp(gain[j],-2.f,2.f)
                 : base[j]+.15f*(base[j]-weak[j])+.25f*std::clamp(peak[j],-3.f,0.f);};
            int expected=k;
            for(int j=0;j<n;++j)if(eval(j)>eval(expected))expected=j;
            assert(g.rankTransition(base,weak,gain,peak,k,n,pos,.5f)==expected);
            assert(g.rankTransition(base,weak,gain,peak,k,n,pos,.95f)==k);
        }
        std::cout<<"10000 successor re-ranks, high-confidence bypass, bans, partial prefixes and EOS passed\n";
    }

    DraftFeedback f;
    assert(f.correction(123)==0);
    for (int n=0;n<30;++n) f.learn(123,1);
    assert(f.correction(123)>.7f && f.correction(123)<.73f);
    f.tick=49;
    assert(f.correction(123)==0);
    f.learn(123,-1);
    assert(f.correction(123)<0 && f.correction(124)==0);
    for(int i=0;i<2;++i) {
        f.alternate=7;f.reference=11;f.auditFirst(7);
        assert(f.net==i+1 && f.reference==-1 && f.alternate==-1);
    }
    f.alternate=7;f.reference=11;f.auditFirst(11);assert(f.net==1);
    f.auditFirst(11);assert(f.net==1);
    float warm[]={.8f,.7f,.75f};
    assert(f.choose(1,warm,3,1.6f,.045f)==2);
    assert(f.choose(1,warm,3,1.6f,.16f)==1);
    f=DraftFeedback{};
    int32_t y[]={11,22,33}, wrong[]={10,22,33}, right[]={11,22,33};
    {
        DraftFeedback ext;
        int32_t truth[]={73},draft[]={73};
        ext.candidates=32;ext.firstSet[31]=73;
        ext.observe(truth,draft,1,-1,-2);
        assert(ext.inSet==1 && ext.originalIn==0);
        ext.candidates=16;
        ext.observe(truth,draft,1,-1,-2);
        assert(ext.inSet==1 && ext.originalIn==0);
        ext.firstSet[15]=73;
        ext.observe(truth,draft,1,-1,-2);
        assert(ext.inSet==2 && ext.originalIn==1);
    }
    f.firstSet[1]=11;
    for(int t=0;t<3;++t){
        f.winners[t][0]=10*(t+1); f.winners[t][1]=y[t]; f.winners[t][2]=-1;
    }
    for(int trial=0;trial<3;++trial) f.observe(y,wrong,3,98,99);
    assert(f.mode(0)==1 && f.inSet==3 && f.mode(1)==0 && f.votes[1][1]==0);
    f.observe(y,right,3,98,99);
    assert(f.gained==3 && !f.lost && f.votes[1][1]==2);
    int32_t other[]={10,22,33};
    f.observe(other,right,3,98,99);
    assert(f.lost==1 && f.mode(0)==1);
    f.observe(other,right,3,98,99);
    assert(f.lost==2 && f.mode(0)==0);
    f.observe(y,right,3,11,99);
    assert(f.inSet==5 && f.gained==3 && f.lost==2);
    float prob[12]={.2f,.2f,1.f};
    assert(f.choose(3,prob,3,4,.05f)==1);
    assert(f.choose(0,prob,0,4,.05f)==0);
    std::mt19937 gen(3521);
    for(int test=0;test<10000;++test){
        for(float &v:prob)v=(gen()%1001)*.001f;
        int n=1+gen()%11, k=gen()%(n+1);
        int kept=f.choose(k,prob,n,(gen()%70)*.1f,(gen()%50)*.01f);
        assert(kept>=int(k>0) && kept<=n);
    }
    std::cout<<"Feedback prefix, EOS, per-turn modes and 10000 bounds passed\n";
}
static void checkReduction(){
    constexpr int kHidden=32,kTopK=8;
    std::mt19937 rng(2026);
    struct Row{int expert,cnt,outBase;int toks[128];};
    for(int S=1;S<=128;S++)for(int trial=0;trial<100;++trial){
        int rowKeys[128][kTopK],rowCounts[128]={};
        const bool stableRows=true;
        int waveBase=0;
        vector<float> moeTaskOut(S*kTopK*kHidden), expected(S*kHidden,.33f), dst=expected;
        float *outF32=dst.data();
        auto nowMs=[](){return 0.;};
        vector<int> order(8);std::iota(order.begin(),order.end(),0);
        std::shuffle(order.begin(),order.end(),rng);
        for(int offset=0;offset<8;){
            int step=std::min(8-offset,1+int(rng()%4));vector<Row> groups;
            for(int a=0;a<step;++a){
                Row r{};r.cnt=S;r.outBase=a*S;r.expert=order[offset+a];
                for(int j=0;j<S;++j){
                    r.toks[j]=j;
                    for(int d=0;d<kHidden;++d)
                       moeTaskOut[(waveBase+a*S+j)*kHidden+d]=float((r.expert+1)*(d+2)+j)*.011f;
                }
                groups.push_back(r);
            }
            int totalPairs=S*step;
""" + reduce_rows + r"""
            }
            offset+=step;
        }
""" + sum_rows + r"""
        }
        for(int t=0;t<S;t++)for(int e=0;e<8;e++)for(int d=0;d<kHidden;d++)
            expected[t*kHidden+d]+=float((e+1)*(d+2)+t)*.011f;
        assert(dst==expected);
    }
    std::cout<<"12800 shuffled CPU reduction waves passed\n";
}
int main(){
    checkFeedback();checkReduction();
    checkCommits();
    checkWorkerStorage();
    checkPolicy();
    for(int n:{0,1,2,7,8,9,31,32,33,80,255,256})
        for(int batch:{1,3,8,32})checkReady(n,batch);
    for(bool mixed:{false,true}){
        checkStage(1,1,true,mixed);
        checkStage(8,128,true,mixed);
        checkStage(15,129,true,mixed);
        checkStage(17,257,false,mixed);
        checkStage(32,1024,false,mixed);
    }
    std::cout<<"48 completion cases and 10 staging cases passed\n";
}
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path, help='qwen4-9050 build directory or ggml-kirin-npu/src')
    parser.add_argument('--cxx', default='c++')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/'pipeline'
        subprocess.run([args.cxx, '-std=c++17', '-O2', '-pthread', '-x', 'c++', '-', '-o', str(exe)],
                       input=build(args.src), text=True, check=True)
        subprocess.run([str(exe)], check=True, timeout=45)
