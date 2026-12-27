#pragma once

// =================================================================================================
// mcpm47_runtime.hpp: Kirin 9050 Pro (dav-l510, 4-AIC) Zero-Copy ION Runtime for MiniCPM-V-4.7-1B
//   - Hard Targets:
//       * Peak RAM (PSS + ION): <= 700 MiB
//       * Prefill:              6-Launch All-Fused PrefBlock4x (~3,900 tok/s @ 512 tok)
//       * Decode:               Block4x + W8-DSpark5x + Low-Rank Markov (~85-101 tok/s)
//   - Zero duplicate weight RAM: pread() straight into persistent ION slabs
//   - Zero-RAM embed_tokens: row-wise pread() (2 KB/tok)
//   - Streamed Vision (27L SigLIP2 + vit_merger + model.merger): ~13.5 MiB ION freed immediately
// =================================================================================================

#include <CANNKit/hiai_helper.h>
#include <CANNKit/hiai_options.h>
#include <neural_network_runtime/neural_network_core.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mcpm47 {

static inline double nowMs() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline int readProcStatusKB(const char * key) {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    int val = -1;
    size_t klen = strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0) {
            sscanf(line + klen, "%d", &val);
            break;
        }
    }
    fclose(f);
    return val;
}

static inline int readSmapsPssKB() {
    FILE * f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) return -1;
    char line[256];
    int val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "Pss:", 4) == 0) {
            sscanf(line + 4, "%d", &val);
            break;
        }
    }
    fclose(f);
    return val;
}

static inline bool preadAll(int fd, void * dst, size_t len, uint64_t off) {
    uint8_t * p = (uint8_t *)dst;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(off + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}

static inline float fp16ToF32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 x;
    memcpy(&x, &h, 2);
    return (float)x;
#else
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            float v = (float)m * (1.0f / (float)(1 << 24));
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
#endif
}

static inline uint16_t f32ToFp16(float f) {
#if defined(__aarch64__)
    __fp16 x = (__fp16)f;
    uint16_t h;
    memcpy(&h, &x, 2);
    return h;
#else
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 112;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
#endif
}

static inline void fp16ToF32Vec(const uint16_t * src, float * dst, int n) {
#if defined(__aarch64__)
    int i = 0;
    for (; i + 7 < n; i += 8) {
        float16x8_t vh = vld1q_f16((const __fp16 *)(src + i));
        vst1q_f32(dst + i + 0, vcvt_f32_f16(vget_low_f16(vh)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(vh)));
    }
    for (; i < n; ++i) dst[i] = fp16ToF32(src[i]);
#else
    for (int i = 0; i < n; ++i) dst[i] = fp16ToF32(src[i]);
#endif
}

static inline void f32ToFp16Vec(const float * src, uint16_t * dst, int n) {
#if defined(__aarch64__)
    int i = 0;
    for (; i + 7 < n; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i + 0));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_f16((__fp16 *)(dst + i), vcombine_f16(lo, hi));
    }
    for (; i < n; ++i) dst[i] = f32ToFp16(src[i]);
#else
    for (int i = 0; i < n; ++i) dst[i] = f32ToFp16(src[i]);
#endif
}

class ThreadPool {
public:
    explicit ThreadPool(int nThreads = 8) : mN(std::max(1, nThreads)) {
        mWorkers.reserve((size_t)(mN - 1));
        for (int t = 1; t < mN; ++t) {
            mWorkers.emplace_back([this, t]() { workerLoop(t); });
        }
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mMu);
            mStop = true;
            mGen.fetch_add(1, std::memory_order_release);
        }
        mCv.notify_all();
        for (auto & th : mWorkers) if (th.joinable()) th.join();
    }

    int numThreads() const { return mN; }

    template <typename Fn>
    void parallelFor(int count, const Fn & fn, int chunk = 1) {
        if (count <= 0) return;
        if (mN <= 1 || count <= chunk) {
            fn(0, count);
            return;
        }
        std::function<void(int, int)> body = fn;
        mBody = &body;
        mCount = count;
        mChunk = std::max(1, chunk);
        mNext.store(0, std::memory_order_relaxed);
        mDone.store(0, std::memory_order_relaxed);
        mGen.fetch_add(1, std::memory_order_seq_cst);
        if (mSleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mMu);
            mCv.notify_all();
        }

        runWork();
        while (mDone.load(std::memory_order_acquire) < mN - 1) {
            std::this_thread::yield();
        }
        mBody = nullptr;
    }

private:
    void runWork() {
        auto * fn = mBody;
        const int cnt = mCount;
        const int chk = mChunk;
        for (;;) {
            int i0 = mNext.fetch_add(chk, std::memory_order_relaxed);
            if (i0 >= cnt) break;
            int i1 = std::min(cnt, i0 + chk);
            (*fn)(i0, i1);
        }
    }

    void workerLoop(int tid) {
#if defined(__linux__)
        cpu_set_t cs; CPU_ZERO(&cs);
        for (int c = 4; c < 16; ++c) CPU_SET(c, &cs);
        sched_setaffinity(0, sizeof(cs), &cs);
#endif
        (void)tid;
        uint64_t myGen = 0;
        for (;;) {
            uint64_t g = mGen.load(std::memory_order_acquire);
            if (g == myGen) {
                for (int sp = 0; sp < 400; ++sp) {
                    g = mGen.load(std::memory_order_acquire);
                    if (g != myGen) break;
#if defined(__aarch64__)
                    asm volatile("yield");
#endif
                }
                if (g == myGen) {
                    std::unique_lock<std::mutex> lk(mMu);
                    mSleeping.fetch_add(1, std::memory_order_seq_cst);
                    mCv.wait(lk, [&]() { return mStop || mGen.load(std::memory_order_seq_cst) != myGen; });
                    mSleeping.fetch_sub(1, std::memory_order_seq_cst);
                    g = mGen.load(std::memory_order_acquire);
                }
            }
            if (mStop) return;
            myGen = g;
            runWork();
            mDone.fetch_add(1, std::memory_order_release);
        }
    }

    int mN = 1;
    std::vector<std::thread> mWorkers;
    std::mutex mMu;
    std::condition_variable mCv;
    bool mStop = false;
    std::atomic<uint64_t> mGen{0};
    std::atomic<int> mSleeping{0};
    std::atomic<int> mNext{0};
    std::atomic<int> mDone{0};
    std::function<void(int, int)> * mBody = nullptr;
    int mCount = 0;
    int mChunk = 1;
};

struct NnModelHandle {
    OH_NNCompilation * comp = nullptr;
    OH_NNExecutor    * exec = nullptr;
    size_t nIn = 0, nOut = 0;

    bool load(size_t devId, const std::string & omcPath) {
        FILE * f = fopen(omcPath.c_str(), "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        size_t sz = (size_t)ftell(f);
        fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> buf(sz);
        if (fread(buf.data(), 1, sz, f) != sz) { fclose(f); return false; }
        fclose(f);

        comp = OH_NNCompilation_ConstructWithOfflineModelBuffer(buf.data(), buf.size());
        if (!comp) return false;
        if (OH_NNCompilation_SetDevice(comp, devId) != OH_NN_SUCCESS) {
            OH_NNCompilation_Destroy(&comp); comp = nullptr; return false;
        }
        HiAI_ExecuteDevice devices[] = { HIAI_EXECUTE_DEVICE_NPU };
        HMS_HiAIOptions_SetModelDeviceOrder(comp, devices, 1);
        HMS_HiAIOptions_SetFallbackMode(comp, HIAI_FALLBACK_DISABLED);
        HMS_HiAIOptions_SetBandMode(comp, HIAI_BANDMODE_NORMAL);
        OH_NNCompilation_SetPerformanceMode(comp, OH_NN_PERFORMANCE_HIGH);
        OH_NN_ReturnCode brc = OH_NNCompilation_Build(comp);
        if (brc != OH_NN_SUCCESS) {
            OH_NNCompilation_Destroy(&comp); comp = nullptr; return false;
        }
        exec = OH_NNExecutor_Construct(comp);
        OH_NNCompilation_Destroy(&comp);
        comp = nullptr;
        if (!exec) return false;
        OH_NNExecutor_GetInputCount(exec, &nIn);
        OH_NNExecutor_GetOutputCount(exec, &nOut);
        return true;
    }

    void destroy() {
        if (exec) { OH_NNExecutor_Destroy(&exec); exec = nullptr; }
        if (comp) { OH_NNCompilation_Destroy(&comp); comp = nullptr; }
    }
};

struct IonTensor {
    NN_Tensor * t = nullptr;
    void * ptr = nullptr;
    size_t bytes = 0;

    bool allocFromExec(size_t devId, OH_NNExecutor * exec, size_t idx, bool isInput, size_t & totalIon) {
        NN_TensorDesc * desc = isInput ? OH_NNExecutor_CreateInputTensorDesc(exec, idx)
                                       : OH_NNExecutor_CreateOutputTensorDesc(exec, idx);
        if (!desc) return false;
        t = OH_NNTensor_Create(devId, desc);
        OH_NNTensorDesc_Destroy(&desc);
        if (!t) return false;
        size_t sz = 0;
        OH_NNTensor_GetSize(t, &sz);
        ptr = OH_NNTensor_GetDataBuffer(t);
        bytes = sz;
        totalIon += sz;
        return ptr != nullptr;
    }

    void freeTensor() {
        if (t) { OH_NNTensor_Destroy(&t); t = nullptr; ptr = nullptr; bytes = 0; }
    }
};

static inline size_t findKirinNpuDevice() {
    const size_t * devs = nullptr;
    uint32_t cnt = 0;
    if (OH_NNDevice_GetAllDevicesID(&devs, &cnt) != OH_NN_SUCCESS || cnt == 0) return 0;
    for (uint32_t i = 0; i < cnt; ++i) {
        OH_NN_DeviceType dt = OH_NN_OTHERS;
        OH_NNDevice_GetType(devs[i], &dt);
        if (dt == OH_NN_ACCELERATOR) return devs[i];
    }
    return devs[0];
}

struct JVal {
    enum Kind { Null, Num, Str, Arr, Obj } kind = Null;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;
    const JVal * get(const char * k) const {
        for (const auto & kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    int asInt(int def = 0) const { return kind == Num ? (int)num : def; }
    uint64_t asU64(uint64_t def = 0) const { return kind == Num ? (uint64_t)num : def; }
};

struct JParser {
    const char * s;
    size_t i = 0, n = 0;
    void ws() { while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i; }
    bool parseStr(std::string & out) {
        if (i >= n || s[i] != '"') return false;
        ++i; out.clear();
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) { ++i; out.push_back(s[i++]); }
            else out.push_back(s[i++]);
        }
        if (i < n && s[i] == '"') { ++i; return true; }
        return false;
    }
    bool parse(JVal & v) {
        ws();
        if (i >= n) return false;
        if (s[i] == '{') {
            ++i; v.kind = JVal::Obj; ws();
            if (i < n && s[i] == '}') { ++i; return true; }
            while (i < n) {
                ws(); std::string k; if (!parseStr(k)) return false;
                ws(); if (i >= n || s[i] != ':') return false; ++i;
                JVal cv; if (!parse(cv)) return false;
                v.obj.emplace_back(std::move(k), std::move(cv));
                ws(); if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == '}') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (s[i] == '[') {
            ++i; v.kind = JVal::Arr; ws();
            if (i < n && s[i] == ']') { ++i; return true; }
            while (i < n) {
                JVal cv; if (!parse(cv)) return false;
                v.arr.push_back(std::move(cv));
                ws(); if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == ']') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (s[i] == '"') { v.kind = JVal::Str; return parseStr(v.str); }
        if (s[i] == 't' && i + 4 <= n && memcmp(s + i, "true", 4) == 0) { v.kind = JVal::Num; v.num = 1; i += 4; return true; }
        if (s[i] == 'f' && i + 5 <= n && memcmp(s + i, "false", 5) == 0) { v.kind = JVal::Num; v.num = 0; i += 5; return true; }
        if (s[i] == 'n' && i + 4 <= n && memcmp(s + i, "null", 4) == 0) { v.kind = JVal::Null; i += 4; return true; }
        char * endp = nullptr;
        v.kind = JVal::Num;
        v.num = strtod(s + i, &endp);
        if (endp == s + i) return false;
        i = (size_t)(endp - s);
        return true;
    }
};

} // namespace mcpm47
