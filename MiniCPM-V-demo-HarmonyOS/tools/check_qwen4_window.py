"""Replay the real layer-budget and eviction-mask logic with controlled pressure."""
import subprocess
import sys
import tempfile
from pathlib import Path
code = (Path(sys.argv[1])/'ggml_qwen4_35b_bench.cpp').read_text('utf8')


def section(a, b):
    i = code.index(a)
    return code[i:code.index(b, i)]


test = r"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <mutex>
#include <random>

struct Pool {
    struct SlabPtr {
        int value=0;
        SlabPtr()=default;
        SlabPtr(int v):value(v){}
        operator int() const {return value;}
    };
    static constexpr int kNumLayers=40, kStride=1060864;
    struct Layer {
        mutable std::mutex mu;
        int slotDelta=0;
        size_t bytesUsed=81ull*kStride;
        unsigned usedPrefetch=0;
        uint64_t predKeepMask[4]={},activeMask[4]={};
    };
    Layer mWins[kNumLayers];
    bool mEnableQ25Decode=false, pinned=false;
    std::atomic<bool> mDecodePhase{true};
    std::atomic<size_t> mCurByteCap{80ull*kStride};
    std::mutex mColdMu;
    int mReadyCount=0;
    int reclaimed=0;
    int pickVictimLocked(const Layer &, bool strict) { assert(!strict);return pinned ? -1:0; }
    SlabPtr evictLocked(Layer &w, int) {w.bytesUsed-=kStride;return 1;}
    void recycleSlab(SlabPtr p) {reclaimed+=p;}
""" + section('    int balanceRound = 0,','    int capacity() const') + section(
    '    void clearActiveBatchMask(int L)', '    // Prepare parity-indexed') + r"""
};
int main() {
    Pool p;
    std::mt19937 g(9050);
    p.mWins[0].predKeepMask[2]=1;
    p.mWins[0].activeMask[0]=7;
    p.mWins[1].predKeepMask[1]=1;
    p.clearActiveBatchMask(0);
    assert(!p.mWins[0].predKeepMask[2] && !p.mWins[0].activeMask[0]);
    assert(p.mWins[1].predKeepMask[1]==1);
    for(int trial=0;trial<2000;++trial) {
        int before=p.transferred;
        p.pinned=trial%13==0;
        for(int l=0;l<40;++l) {
            p.missed[l]=g()%120;
            p.routed[l]=800;
        }
        for(int j=0;j<16;++j)p.rebalanceRawSlots();
        if (p.pinned) assert(p.transferred==before);
        int delta=0;
        for(auto &w:p.mWins) {
            assert(w.slotDelta>=-8 && w.slotDelta<=8);
            delta+=w.slotDelta;
            const size_t budget=(81+w.slotDelta)*Pool::kStride;
            assert(w.bytesUsed<=budget);
            w.bytesUsed=budget;
        }
        assert(delta==0 && p.transferred==p.reclaimed);
    }
    assert(p.transferred>1000);
    p.mEnableQ25Decode=true;
    int old=p.balanceRound;
    p.rebalanceRawSlots();
    assert(old==p.balanceRound);
    p.mEnableQ25Decode=false;p.mDecodePhase=false;
    p.rebalanceRawSlots();
    assert(old==p.balanceRound);
    puts("2000 window transfers, byte bounds, mask lifetime, pinned victims and phase guards passed");
}
"""
with tempfile.TemporaryDirectory() as temp:
    exe = Path(temp) / 'window'
    subprocess.run(['clang++','-std=c++17','-O2','-pthread','-x','c++','-','-o',exe],
                   input=test, text=True, check=True)
    subprocess.run([exe],check=True,timeout=10)
