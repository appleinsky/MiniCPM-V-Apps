"""Check Qwen4 repeat guards against real BPE and replay a code assertion.
Pass a source directory, a local qwen4_vocab.bin, and optionally --negative-control.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("src", type=Path)
parser.add_argument("vocab", type=Path)
parser.add_argument("--negative-control", action="store_true")
parser.add_argument("--cycle-control", action="store_true")
args = parser.parse_args()
engine = (args.src / "ggml_qwen4_35b_bench.cpp").read_text(encoding="utf8")
start = engine.index("struct RepPenaltyState {")
state = engine[start:engine.index("\n};", start)+3]
if args.negative_control:
    needle = "if (ext >= 14 && numericListContext(blk, blkLen))"
    if state.count(needle) != 1:
        raise RuntimeError("missing guard")
    state = state.replace(needle, "if (false)")
if args.cycle_control:
    needle = "if (next == listStep) return;"
    assert state.count(needle) == 1
    state = state.replace(needle, "")
src = r"""
#include <cstdio>
#include <cassert>
#include <algorithm>
#include <iostream>
#include <cmath>
#include "kirin_qwen4_tok_ple.hpp"
using namespace qwen4_ggml;
static constexpr int kVocabSize = 248320;
""" + state + r"""
int main(int argc,char **argv) {
    Qwen4TokenizerCpp tok;
    if(argc<2 || !tok.load(argv[1])) return 2;
    // Score only transitions that actually belong to the repeated literal.
    // Replay each prefix with both scalar and verification-sized blocks.
    auto replay = [&](const std::string &prefix, const std::string &tail, int batch) {
        RepPenaltyState state;
        state.resetForTurn(tok,1.02f,.15f,.06f,true);
        std::vector<int32_t> ids;
        tok.encodePlain(prefix+tail,ids);
        int banned=0;
        size_t offset=0;
        for(int i=0;i<(int)ids.size();i+=batch) {
            const int n=std::min(batch,(int)ids.size()-i);
            state.prepareBatch(ids.data()+i,n);
            for(int j=0;j<n;++j) {
                offset+=tok.tokenBytes(ids[i+j]).size();
                if(offset<prefix.size() || i+j+1>=(int)ids.size())continue;
                const int32_t t=ids[i+j+1];
                for(int a=0;a<state.slotBanCount[j];++a) {
                    if(state.slotBans[j][a].tok==t && state.slotBans[j][a].sub>=5.f)++banned;
                }
            }
            for(int j=0;j<n;++j)state.pushToken(ids[i+j]);
        }
        return banned;
    };
    std::string literal="[3, -1, 3, -1, 5, -1, 3, 2]";
    std::string prefix="original = "+literal+"\nresult = unique_items(original)\nassert result == [3, -1, 5, 2]\nassert original == ";
    std::string prose="在阳台上摆一张旧木桌，留出一块可以放茶壶和两只杯子的地方。";
    std::string triple=prefix+literal+"\nassert copy == ";
    // The phone dropped the final ", 6" in the model's own assertion.
    std::string sample="[8, -2, 8, -2, 4, -2, 8, 6]";
    std::string original="    original = "+sample+"\n    expected = [8, -2, 4, 6]\n\n"
                         "    result = unique_items(original)\n\n    # 断言去重结果正确\n"
                         "    assert result == expected, f\"Expected {expected}, got {result}\"\n\n"
                         "    # 断言原列表未被修改\n    assert original == ";
    for(int n: {1,2,3,4,6,8,12}) {
        int a=replay(prefix,literal,n);
        int b=replay(prose+"接着再说一句。",prose,n);
        int c=replay(triple,literal,n);
        int d=replay(original,sample,n);
        int zeros=replay("assert move_zeros([1, 0, -3, 0, 5, 0, 0, -2]) == ","[1, -3, 5, -2, 0, 0, 0, 0]",n);
        int full=replay("assert move_zeros([1, 0, -3, 0, 5, 0, 0, -2]) == [1, -3, 5, -2, 0, 0, 0, 0]\n\n# 全零输入\nassert move_zeros(","[0, 0, 0]) == [0, 0, 0]",n);
        int sevens=replay("x = ","[7, 7, 7, 7, 7]",n);
        int cycle=replay("x = ","[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]",n);
        int words=replay("x = ","[cat, cat, cat, cat, cat, cat, cat]",n);
        int alternating=replay("x = ","[2, 3, 2, 3, 2, 3, 2, 3, 2, 3]",n);
        std::cout<<"zeros="<<zeros<<" allzero="<<full<<" sevens="<<sevens<<" cycle="<<cycle<<" words="<<words<<" alt="<<alternating<<" ";
        std::cout<<"batch="<<n<<" literal="<<a<<" prose="<<b<<" third="<<c<<" sample="<<d<<std::endl;
        if(a || !b || !c || d || zeros || full || sevens || !cycle || !words || !alternating)return 1;
    }
    return 0;
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "replay"
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", str(args.src),
                    "-x", "c++", "-", "-o", str(exe)], input=src, text=True, check=True)
    result = subprocess.run([str(exe), str(args.vocab)], capture_output=True, text=True, timeout=20)
    print(result.stdout, end="")
    if args.negative_control:
        assert result.returncode == 1 and "literal=" in result.stdout and "sample=" in result.stdout, result
        assert "literal=0 " not in result.stdout and "sample=0\n" not in result.stdout, result
        print("Negative control reproduced a false positive")
    elif args.cycle_control:
        assert result.returncode == 1 and "zeros=" in result.stdout and "zeros=0 " not in result.stdout, result
        print("Negative control reproduced a dropped numeric element")
    else:
        result.check_returncode()
