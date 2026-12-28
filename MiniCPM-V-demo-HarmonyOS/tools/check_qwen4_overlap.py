"""Exercise production cold I/O queue, wave ownership and prefill grouping.
python3 tools/check_qwen4_overlap.py <overlay-or-src> clang++
"""
from pathlib import Path
import subprocess
import sys
import tempfile

engine=(Path(sys.argv[1])/'ggml_qwen4_35b_bench.cpp').read_text('utf8')


def section(a,b):
    start=engine.index(a)
    return engine[start:engine.index(b,start)]


def function(sig):
    return section(sig,'\n    }')+'\n    }\n'


code=r"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace kirin_npu { void pinThreadToKirinEffCores() {} }
struct Queue {
    using SlabPtr=int;
    static constexpr int kColdThreads=8;
    std::mutex mPrefMu;
    std::condition_variable mPrefCv;
""" + section('    std::mutex mColdMu;', '    std::atomic<int> mColdNext') + r"""
    std::atomic<int> mColdNext{0},mColdWorkersRem{0};
    int fail=-1;
    int getExpert(int L, int e, bool, bool, bool) {
        if ((e+L)%7==2) std::this_thread::yield();
        return fail==e ? 0 : L*256+e+1;
    }
""" + function('    void coldFetchLoop(') + function('    int collectReadyCold(') + function('    void waitColdFetch(') + function('    int readyBeforeCompute(') + r"""
    Queue() {
        for(int i=0;i<kColdThreads;++i)mColdWorkers.emplace_back([this,i]{coldFetchLoop(i);});
    }
    ~Queue() {
        {std::lock_guard<std::mutex> lock(mColdMu); mColdStop=true;}
        for(auto& cv:mColdCv)cv.notify_all();
        for(auto& worker:mColdWorkers)worker.join();
    }
    void submit(int layer, std::vector<int>& ids, std::vector<int>& data, bool bank, int missing=-1) {
        waitColdFetch();
        int count=int(ids.size());
        {
            std::lock_guard<std::mutex> lock(mColdMu);
            assert(!mColdBusy && !mReadyCount && !mWakeAt);
            mColdL=layer; mColdIntoPrefBank=bank; fail=missing;
            mColdOut=data.data();mColdEids=ids.data();
            mColdReadyFlags.assign(count,0);
            mColdMissIdx.resize(count);
            std::iota(mColdMissIdx.begin(),mColdMissIdx.end(),0);
            mColdActiveWorkers=std::min(8,count);
            mColdWorkersRem=mColdActiveWorkers;mColdNext=0;
            mDemandLeft=count;publishDemand(count,bank);
            ++mColdGen;
        }
        for(int i=0;i<mColdActiveWorkers;++i)mColdCv[i].notify_one();
    }
};


// Use the live vote loop with a hostile historical partner. It must
// not issue a read without a current row or manufacture a consensus.
struct Predictions {
    int partner=255;
    int getCoactPartners(int,int,int *ids,uint16_t *cnt) const {
        ids[0]=partner;cnt[0]=65000;return 1;
    }
};
static std::vector<int> rankExperts(const std::vector<float>& lesLogitsBuf,int queueMode,int partner) {
    constexpr int kNumExperts=256;
    const int targetL=7,lesS=int(lesLogitsBuf.size())/256,S=lesS;
    Predictions experts{partner};
""" + section('        int scores[kNumExperts] = {}, votes[kNumExperts] = {}, support','        return (nc > 0) ? experts.armDecodeLookahead') + r"""
    return std::vector<int>(fullPred,fullPred+nc);
}
static void testVotes() {
    for(int s=1;s<=16;++s) {
        std::vector<float> logits(s*256,-1000.f);
        for(int i=0;i<s;++i)
            for(int j=0;j<8;++j) logits[i*256+i*8+j]=float(8-j);
        for(int q=0;q<=2;++q) {
            for(int partner : {0,7,255}) {
                auto ids=rankExperts(logits,q,partner);
                assert(std::find(ids.begin(),ids.end(),255)==ids.end());
                if(s>=5 || (q!=2 && s>=3))assert(ids.empty());
                else assert(!ids.empty() && ids.front()%8==0);
            }
            if(s>1){
                auto both=logits;
                both[7]=1.5f;both[256+7]=1.5f;
                auto ids=rankExperts(both,q,15);
                assert(!ids.empty() && ids.front()==7);
            }
        }
    }
    puts("Current votes, strict consensus and historical tie breaks passed");
}

int main(){
    testVotes();
    Queue experts;
    for(int bank=0;bank<2;++bank)for(int n=0;n<256;++n){
        experts.publishDemand(n,bank);
        assert(experts.mColdBusy==(n!=0));
        assert(experts.mTailReaders==(!n ? 0 : bank ? (n<=5?2:0) : (n<=2?1:0)));
    }
    experts.publishDemand(0,false);
    std::mt19937 gen(507);
    for(int trial=0;trial<2400;++trial){
        const int L=1+trial%40;
        const bool bank=trial%2;
        const int kNumExperts=256;
        const bool wholePrompt=(trial%7!=0);
        const int pRowCap=(trial%3==0 ? 256 : 1024);
        const bool oversized=trial==2397;
        std::vector<int> coldExps,layerBufs(256),expertTokens[256],expected;
        const bool failure=trial==2399;
        for(int e=0;e<256;++e) {
            if(e>0 && gen()%4==0)continue;
            int count=1+int(gen()%((trial%5==0)?1:64));
            if(!e && oversized)count=pRowCap+1;
            expertTokens[e].resize(count);expected.push_back(e);
            if(failure || (trial%17!=0 && gen()%5<3)) coldExps.push_back(e);
            else layerBufs[e]=L*256+e+1;
        }
        std::shuffle(coldExps.begin(),coldExps.end(),gen);
        if(!bank && coldExps.size()>16)coldExps.resize(1+gen()%16);
        std::vector<int> coldBufs(coldExps.size());
        const bool hasCold=!coldExps.empty();
        experts.submit(L,coldExps,coldBufs,bank,failure?0:-1);
        if(!bank){
            std::vector<int> seen(256),indices;
            auto drain=[&](int want){
                if(!experts.collectReadyCold(indices,want))return false;
                for(auto i:indices) {
                    assert(coldBufs[i]==L*256+coldExps[i]+1);
                    assert(++seen[i]==1);
                }
                return true;
            };
            if(experts.readyBeforeCompute())assert(drain(1));
            while(drain(coldExps.size()>=6?2:1)){}
            experts.waitColdFetch();
            for(size_t i=0;i<coldExps.size();++i)assert(seen[i]==1);
            continue;
        }
        struct { double moeIoMs=0; } timers;
        auto nowMs=[](){return 0.;};
        std::vector<int> issued;
        auto submitExpertListNpu=[&](const std::vector<int>& group){
            assert(!group.empty() && group.size()<=32);
            int used=0;
            for(int id:group)if(expertTokens[id].size()>1)used+=int(expertTokens[id].size());
            if(wholePrompt)assert(used<=pRowCap);
            size_t next=issued.size()+group.size();
            if(next<expected.size() && group.size()<32 && wholePrompt)
                assert(used+int(expertTokens[expected[next]].size())>pRowCap);
            for(int id:group){
                assert(layerBufs[id]==L*256+id+1);
                issued.push_back(id);
            }
        };
""" + section('        std::vector<int> readyIdx, batchEids;\n        readyIdx.reserve', '        if (!complete) {') + r"""
        if(failure||oversized){assert(!complete && issued.empty());}
        else assert(complete && issued==expected);
    }
    puts("2400 cold generations, 512 admission cases, ordered waves, row caps, overflow and failed-read guards passed");
}
"""
with tempfile.TemporaryDirectory() as tmp:
    binary=Path(tmp)/'queue'
    subprocess.run([sys.argv[2],'-O2','-std=c++17','-pthread','-x','c++','-','-o',str(binary)],
                   input=code,text=True,check=True)
    subprocess.run([binary],timeout=40,check=True)
