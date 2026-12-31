"""Stress the actual patched pool with simulated cgroups, without an NPU.

Run in a C++17 developer shell with QWEN4_ROOT pointing at the pinned checkout.
"""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "entry/src/main/cpp"
SRC = Path(os.environ.get("QWEN4_ROOT", ROOT / ".kirin-qwen4")).resolve() / "ggml-kirin-npu/src"

HARNESS = r'''
#include "kirin_chat_policy.hpp"
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace mock {
bool tablet;
const char *group;
unsigned allowed;
bool refuse;
int restores;
bool isKirinX90() { return tablet; }
const auto &deviceProfile() {
    using namespace kirin_npu;
    return profileFor(tablet ? KirinSocType::KIRIN_X90 : KirinSocType::KIRIN_9030_9035);
}
void pinThreadToKirinComputeCoreIdx(int index) {
    if (index == 0) ++restores;
}
int sched_getaffinity(int, size_t, unsigned *mask) {
    *mask = allowed;
    return 0;
}
int sched_setaffinity(int, size_t, const unsigned *mask) {
    assert((*mask & ~allowed) == 0 && *mask == 0xf0);
    if (refuse) return -1;
    allowed = *mask;
    return 0;
}
}

#undef CPU_ZERO
#undef CPU_CLR
#undef CPU_ISSET
#define CPU_ZERO(mask) (*(mask) = 0)
#define CPU_CLR(bit, mask) (*(mask) &= ~(1u << (bit)))
#define CPU_ISSET(bit, mask) ((*(mask) & (1u << (bit))) != 0)
'''

TEST = r'''
int main() {
    using namespace mock;
    const char *groups[] = {"5:cpu:/top-app", "5:cpu:/background",
        "5:cpu:/nap-background", "5:cpu:/nap-foreground", "5:cpu:/top-app"};
    for (bool x90 : {false, true}) {
        tablet = x90;
        ThreadPool pool(10);
        for (int i = 0; i < 200; ++i) {
            const int pos = i % 5;
            const bool bg = pos == 1 || pos == 2;
            group = groups[pos];
            const bool smaller = (i / 5) % 3 == 1;
            refuse = (i / 5) % 3 == 2;
            allowed = !bg ? 0xffff : !tablet ? 0xe : smaller ? 0x70 : 0xff;
            const bool mid = tablet && bg && !smaller && !refuse;
            const unsigned initial = allowed;
            const int before = restores;
            pool.checkScheduling(true);
            assert(pool.napBgSamples == (pos == 2));
            assert(pool.midSamples == int(mid));
            assert(pool.backgroundSamples == (pos == 1));
            assert(pool.napThreads == (bg ? (tablet ? 4 : 3) : pos == 3 ? 3 : 0));
            assert(allowed == (mid ? 0xf0 : initial));
            assert(restores == before + (tablet && pos == 4 && !smaller && !refuse));
            for (int chunk : {1, 2, 4, 7, 16, 32}) {
                const int n = 1 + (i * 47 + 71 * chunk) % 2048;
                std::atomic<int> seen[2048];
                for (int j = 0; j < n; ++j) seen[j] = 0;
                pool.parallelFor(n, [&](int j, int end) {
                    assert(j >= 0 && j < end && end <= n);
                    for (; j < end; ++j) ++seen[j];
                }, chunk);
                for (int j = 0; j < n; ++j) assert(seen[j] == 1);
            }
        }
    }
}
'''


def test_pool():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        source = tmp / "qwen4_chat_engine.cpp"
        source.write_bytes((SRC / "ggml_qwen4_35b_bench.cpp").read_bytes().replace(b"\r\n", b"\n"))
        subprocess.run(["git", "apply", "--no-index", "--include=qwen4_chat_engine.cpp",
                        str(CPP / "kirin_chat.patch")], cwd=tmp, check=True)
        src = source.read_text(encoding="utf-8")
        start = src.index("class ThreadPool {")
        pool = src[start:src.index("\n};", start) + 3]
        # Replace OS access and device queries only. Keep dispatch, wakeups,
        # mask calculations and foreground restoration as built on device.
        left = pool.index('int fd = open("/proc/self/cgroup"')
        right = pool.index("using kirin_chat::CpuGroup;", left)
        pool = pool[:left] + "std::memcpy(buf, mock::group, std::strlen(mock::group)+1);\n" + pool[right:]
        pool = pool.replace("#if defined(__linux__)", "#if 1").replace("kirin_npu::", "mock::")
        pool = pool.replace("cpu_set_t mask", "unsigned mask").replace("sched_getaffinity(", "mock::sched_getaffinity(")
        pool = pool.replace("sched_setaffinity(", "mock::sched_setaffinity(")
        (tmp / "pool.cpp").write_text(HARNESS + pool + TEST, encoding="utf-8")
        if os.name == "nt":
            cmd = ["cl", "/nologo", "/EHsc", "/std:c++17", "/O2", "/utf-8",
                   f"/I{SRC}", f"/I{CPP}", "pool.cpp", "/Fepool.exe"]
        else:
            cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-pthread",
                   f"-I{SRC}", f"-I{CPP}", "pool.cpp", "-o", "pool.exe"]
        subprocess.run(cmd, cwd=tmp, check=True)
        subprocess.run([str(tmp / "pool.exe")], cwd=tmp, timeout=60, check=True)
        print("PASS 400 group checks, 2400 jobs, each row computed exactly once")


if __name__ == "__main__":
    test_pool()
