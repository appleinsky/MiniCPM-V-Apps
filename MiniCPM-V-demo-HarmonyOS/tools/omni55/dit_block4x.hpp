#pragma once
#include "ascend.hpp"
#include "ggml.h"
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace o55 {

// 100% POD tensor registry populated during fm_loader_bind_all_weights (zero dynamic init!).
struct Dit4xBoundTensors {
    const ggml_tensor *teW0 = nullptr, *teB0 = nullptr, *teW2 = nullptr, *teB2 = nullptr;
    const ggml_tensor *inW = nullptr, *inB = nullptr;
    const ggml_tensor *finAdaW = nullptr, *finAdaB = nullptr, *finLinW = nullptr, *finLinB = nullptr;
    struct Layer {
        const ggml_tensor *wq = nullptr, *bq = nullptr, *wk = nullptr, *bk = nullptr, *wv = nullptr, *bv = nullptr;
        const ggml_tensor *wo = nullptr, *bo = nullptr;
        const ggml_tensor *wc1 = nullptr, *bc1 = nullptr, *wc2 = nullptr, *bc2 = nullptr;
        const ggml_tensor *wf1 = nullptr, *bf1 = nullptr, *wf2 = nullptr, *bf2 = nullptr;
        const ggml_tensor *qnw = nullptr, *qnb = nullptr, *knw = nullptr, *knb = nullptr;
        const ggml_tensor *clw = nullptr, *clb = nullptr, *adaw = nullptr, *adab = nullptr;
    } layers[16]{};
    bool valid = false;
};
inline Dit4xBoundTensors gDit4xBound{};

// Kirin 9050 (dav-l510 4-AIC) 4-Layer All-Fused Token2Mel Causal DiT SuperKernel Runtime:
//   - Executes ALL 16 DiT blocks as 4 superblock launches/step (20 NPU launches total for 5 Euler steps!)
//   - All 4 superblocks' W4 s8s4 weights (4 x 9.0 MB = 36 MB) stay permanently resident in ION
//     (zero per-step weight copy; zero CPU attention / elementwise / matmul contention with Thinker!).
//   - Precomputes all 5 cosine Euler steps' timestep + 16x adaLN + final_layer modulation vectors ONCE!
struct DitBlock4xNpu {
    static constexpr int kDepth       = 16;
    static constexpr int kBlocks      = 4;
    static constexpr int kLocLayers   = 4;
    static constexpr int kH           = 512;
    static constexpr int kQkv         = 1536;
    static constexpr int kConvK       = 1536;
    static constexpr int kMlp         = 2048;
    static constexpr int kHeads       = 8;
    static constexpr int kHeadD       = 64;
    static constexpr int kMaxT        = 56;
    static constexpr int kMaxKv       = 640;
    static constexpr int kMelC        = 80;
    static constexpr int kInCatC      = 320; // x(80) + mu(80) + spk(80) + cond(80)

    static constexpr size_t kWLayerBytes = 2359296u;
    static constexpr size_t kWBlkBytes   = 4u * kWLayerBytes; // 9,437,184 B
    static constexpr size_t kSLayerElems = 5632u;
    static constexpr size_t kSBlkElems   = 4u * kSLayerElems; // 22,528
    static constexpr size_t kBLayerElems = 7168u;
    static constexpr size_t kBBlkElems   = 4u * kBLayerElems; // 28,672
    static constexpr size_t kAdaLayerF32 = 2u * 9u * 512u;    // 9,216
    static constexpr size_t kAdaBlkF32   = 4u * kAdaLayerF32; // 36,864

    static constexpr size_t kOffWQkv = 0u;
    static constexpr size_t kOffWO   = 393216u;
    static constexpr size_t kOffWC1  = 524288u;
    static constexpr size_t kOffWC2  = 917504u;
    static constexpr size_t kOffWF1  = 1310720u;
    static constexpr size_t kOffWF2  = 1835008u;

    static constexpr size_t kOffSQkv   = 0u;
    static constexpr size_t kOffSO     = 1536u;
    static constexpr size_t kOffSC1    = 2048u;
    static constexpr size_t kOffSC2    = 2560u;
    static constexpr size_t kOffSF1    = 3072u;
    static constexpr size_t kOffSF2    = 5120u;
    static constexpr size_t kOffQNormW = 5632u;
    static constexpr size_t kOffQNormB = 5696u;
    static constexpr size_t kOffKNormW = 5760u;
    static constexpr size_t kOffKNormB = 5824u;
    static constexpr size_t kOffCLnW   = 5888u;
    static constexpr size_t kOffCLnB   = 6400u;

    OH_NNExecutor *ex = nullptr;
    size_t devId = 0;

    // Shared dynamic I/O tensors for O55DitBlock4x (2-slot ping-pong for Ada/AttK/AttV/Cnn/Meta!)
    NN_Tensor *tXIn = nullptr;
    NN_Tensor *tAda[2]{};
    NN_Tensor *tAttK[2]{};
    NN_Tensor *tAttV[2]{};
    NN_Tensor *tCnn[2]{};
    NN_Tensor *tScratch = nullptr;
    NN_Tensor *tMeta[2]{};
    NN_Tensor *tXOut = nullptr;

    // 4 persistent ION weight/scale/bias superblock handles (indices 1, 2, 3) -> ZERO per-step copy!
    NN_Tensor *tWBlk[kBlocks]{};
    NN_Tensor *tSBlk[kBlocks]{};
    NN_Tensor *tBBlk[kBlocks]{};

    __fp16  *pXIn = nullptr, *pXOut = nullptr;
    float   *pAda[2]{};
    __fp16  *pAttK[2]{}, *pAttV[2]{}, *pCnn[2]{};
    int32_t *pScratch = nullptr, *pMeta[2]{};

    // Dedicated async NPU worker thread for zero-bubble ping-pong (stage blk+1 behind NPU blk!)
    std::thread npuWorker;
    std::mutex npuMu;
    std::condition_variable npuCv;
    bool npuStop = false, npuHasJob = false, npuDone = true;
    int  npuJobSlot = 0, npuJobBlk = 0;
    OH_NN_ReturnCode npuJobRc = OH_NN_SUCCESS;
    double npuJobMs = 0.0;

    // Persistent pre-split FP16 KV + CNN shadow cache (eliminates 259 MB FP32<->FP16 conversion/chunk!)
    //   promptK/promptV: [steps * kDepth * 16 * promptFrames * 64] (populated ONCE per speaker!)
    //   histK/histV:     [steps * kDepth * 16 * keepHist * 64]     (updated directly in FP16!)
    //   cnnShadow:       [steps * kDepth * 2 * 2 * 2 * 512]        (updated directly in FP16!)
    int      shSteps = 0, shPrompt = 0, shKeepHist = 0, shHistLen = 0;
    uint64_t shPromptFp = 0;
    std::vector<__fp16> shPromptK, shPromptV, shHistK, shHistV, shCnn;

    uint8_t *pWBlk[kBlocks]{};
    float   *pSBlk[kBlocks]{};
    float   *pBBlk[kBlocks]{};

    // Host FP32 weights for tiny boundary projections (t_embedder, in_proj, 16x adaLN, final_layer)
    int freqDim = 256;
    std::vector<float> teW0, teB0, teW2, teB2;
    std::vector<float> inProjW, inProjB;
    std::vector<float> finAdaW, finAdaB, finLinW, finLinB;
    std::vector<float> blkAdaW[kDepth], blkAdaB[kDepth];

    // Precomputed adaLN cache for fixed Euler step counts (steps=5 default, plus any dynamic step count)
    int cachedSteps = 0;
    std::vector<std::vector<float>> preAda[kBlocks]; // [step][kAdaBlkF32]
    std::vector<std::vector<float>> preFinShift;     // [step][512]
    std::vector<std::vector<float>> preFinScale;     // [step][512]

    // Layer 0..3 host copies kept ONLY during verify() then freed immediately
    bool omcLoaded = false;
    bool weightsBound = false;
    bool ready = false;
    double ionMb = 0.0;
    double verifyCos = 0.0;
    double verifyRelL2 = 0.0;
    double verifyMs = 0.0;

    // Per-chunk runtime telemetry
    double lastNpuMs = 0.0, lastIoMs = 0.0, lastTotalMs = 0.0;
    unsigned launches = 0;
    std::mutex mu;
    Team pool{4, false, true}; // Non-spinning, pinned to Kirin compute cores (c4..c15)

    ~DitBlock4xNpu() { reset(); }

    void reset() {
        if (npuWorker.joinable()) {
            { std::lock_guard<std::mutex> g(npuMu); npuStop = true; }
            npuCv.notify_all();
            npuWorker.join();
        }
        npuStop = false; npuHasJob = false; npuDone = true;
        auto killT = [](NN_Tensor *&t) { if (t) OH_NNTensor_Destroy(&t); t = nullptr; };
        killT(tXIn); killT(tScratch); killT(tXOut);
        for (int s = 0; s < 2; ++s) {
            killT(tAda[s]); killT(tAttK[s]); killT(tAttV[s]); killT(tCnn[s]); killT(tMeta[s]);
            pAda[s] = nullptr; pAttK[s] = pAttV[s] = pCnn[s] = nullptr; pMeta[s] = nullptr;
        }
        for (int b = 0; b < kBlocks; ++b) {
            killT(tWBlk[b]); killT(tSBlk[b]); killT(tBBlk[b]);
            pWBlk[b] = nullptr; pSBlk[b] = nullptr; pBBlk[b] = nullptr;
        }
        if (ex) { OH_NNExecutor_Destroy(&ex); ex = nullptr; }
        pXIn = pXOut = nullptr;
        pScratch = nullptr;
        shSteps = shPrompt = shKeepHist = shHistLen = 0; shPromptFp = 0;
        shPromptK.clear(); shPromptV.clear(); shHistK.clear(); shHistV.clear(); shCnn.clear();
        omcLoaded = weightsBound = ready = false;
    }

    void submitBlockAsync(int slot, int blk) {
        {
            std::lock_guard<std::mutex> g(npuMu);
            npuJobSlot = slot;
            npuJobBlk = blk;
            npuJobRc = OH_NN_SUCCESS;
            npuJobMs = 0.0;
            npuDone = false;
            npuHasJob = true;
        }
        npuCv.notify_one();
    }

    bool waitBlockAsync(double &outNpuMs) {
        std::unique_lock<std::mutex> g(npuMu);
        npuCv.wait(g, [&] { return npuDone; });
        outNpuMs += npuJobMs;
        return npuJobRc == OH_NN_SUCCESS;
    }

    void resetStats() {
        lastNpuMs = lastIoMs = lastTotalMs = 0.0;
        launches = 0;
    }

    static void readTensorF32(const ggml_tensor *t, std::vector<float> &out) {
        const size_t n = size_t(ggml_nelements(t));
        out.resize(n);
        if (t->type == GGML_TYPE_F32) {
            memcpy(out.data(), t->data, n * sizeof(float));
        } else if (t->type == GGML_TYPE_F16) {
            const auto *s = static_cast<const __fp16 *>(t->data);
            for (size_t i = 0; i < n; ++i) out[i] = float(s[i]);
        } else {
            auto toF = ggml_get_type_traits(t->type)->to_float;
            const int64_t rSz = t->ne[0];
            const int64_t nRows = ggml_nrows(t);
            for (int64_t r = 0; r < nRows; ++r) {
                toF(static_cast<const char *>(t->data) + size_t(r) * t->nb[1], out.data() + size_t(r) * rSz, rSz);
            }
        }
    }

    // Pack [N, K] float32 (N%128==0, K%256==0) into Kirin 9050 s8s4 fractal:
    //   [nt(N/128), ks(K/256), kb(4), nb(8), n0(16), 32 bytes] int4 (2's complement nibble, LSB-first)
    // Exact match to LoadData2DDecompParamsV2(mStep=8, kStep=4, srcStride=8, dstStride=8, decomp=0).
    static void packS8S4K256(const float *w, int N, int K, uint8_t *dstPacked, float *dstSc) {
        const int nKS = K / 256;
        const size_t outBytes = size_t(N) * size_t(K) / 2u;
        memset(dstPacked, 0, outBytes);
        std::vector<int8_t> qi(static_cast<size_t>(K), 0);
        for (int n = 0; n < N; ++n) {
            const float *row = w + size_t(n) * K;
            float amax = 1e-12f;
            for (int k = 0; k < K; ++k) {
                float a = std::fabs(row[k]);
                if (a > amax) amax = a;
            }
            float sc = amax / 7.0f;
            float inv = 1.0f / sc;
            double num = 0.0, den = 0.0;
            for (int k = 0; k < K; ++k) {
                float qf = std::max(-7.0f, std::min(7.0f, std::nearbyintf(row[k] * inv)));
                num += double(qf) * double(row[k]);
                den += double(qf) * double(qf);
            }
            if (num > 1e-12 && den > 1e-12) sc = float(num / den);
            dstSc[n] = sc;
            inv = 1.0f / sc;
            for (int k = 0; k < K; ++k) {
                int q = int(std::lrintf(row[k] * inv));
                qi[k] = int8_t(std::max(-7, std::min(7, q)));
            }
            const int nt = n >> 7;
            const int nb = (n & 127) >> 4;
            const int n0 = n & 15;
            for (int ks = 0; ks < nKS; ++ks) {
                for (int kb = 0; kb < 4; ++kb) {
                    uint8_t *dst = dstPacked + (((size_t(nt) * nKS + ks) * 4u + kb) * 8u + nb) * 512u + size_t(n0) * 32u;
                    const int8_t *src = qi.data() + ks * 256 + kb * 64;
                    for (int k32 = 0; k32 < 32; ++k32) {
                        uint8_t lo = uint8_t(src[2 * k32 + 0]) & 0x0Fu;
                        uint8_t hi = uint8_t(src[2 * k32 + 1]) & 0x0Fu;
                        dst[k32] = uint8_t(lo | (hi << 4));
                    }
                }
            }
        }
    }

    static void linearF32(const float *x, const float *w, const float *b, float *y, int M, int K, int N) {
        for (int m = 0; m < M; ++m) {
            const float *xr = x + size_t(m) * K;
            float *yr = y + size_t(m) * N;
            for (int n = 0; n < N; ++n) {
                const float *wr = w + size_t(n) * K;
                float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
                int k = 0;
                for (; k + 8 <= K; k += 8) {
                    acc0 = vfmaq_f32(acc0, vld1q_f32(xr + k),     vld1q_f32(wr + k));
                    acc1 = vfmaq_f32(acc1, vld1q_f32(xr + k + 4), vld1q_f32(wr + k + 4));
                }
                float s = vaddvq_f32(vaddq_f32(acc0, acc1));
                for (; k < K; ++k) s += xr[k] * wr[k];
                yr[n] = b ? (s + b[n]) : s;
            }
        }
    }

    static void cvtF32ToF16(const float *src, __fp16 *dst, int n) {
        const float32x4_t vLo = vdupq_n_f32(-60000.0f);
        const float32x4_t vHi = vdupq_n_f32(60000.0f);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            float32x4_t a = vminq_f32(vmaxq_f32(vld1q_f32(src + i),     vLo), vHi);
            float32x4_t b = vminq_f32(vmaxq_f32(vld1q_f32(src + i + 4), vLo), vHi);
            float16x8_t h = vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b));
            vst1q_f16(dst + i, h);
        }
        for (; i < n; ++i) {
            float v = src[i];
            if (!std::isfinite(v)) v = 0.0f;
            else if (v > 60000.0f) v = 60000.0f;
            else if (v < -60000.0f) v = -60000.0f;
            dst[i] = __fp16(v);
        }
    }

    static void cvtF16ToF32(const __fp16 *src, float *dst, int n) {
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            float16x8_t h = vld1q_f16(src + i);
            vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
        for (; i < n; ++i) dst[i] = float(src[i]);
    }

    bool initOmc(const std::string &omcPath, FILE *log = nullptr) {
        if (!kirin_npu::isKirin9050()) return false;
        struct stat st{};
        if (stat(omcPath.c_str(), &st) != 0 || st.st_size <= 0) {
            if (log) fprintf(log, "[DitBlock4x] skip: missing %s\n", omcPath.c_str());
            return false;
        }
        const size_t *ds = nullptr;
        uint32_t cnt = 0;
        if (OH_NNDevice_GetAllDevicesID(&ds, &cnt) != OH_NN_SUCCESS || cnt == 0) {
            if (log) fprintf(log, "[DitBlock4x] skip: no NNRT device\n");
            return false;
        }
        devId = ds[0];
        ex = kirin_npu::loadSuperKernelOmc(devId, omcPath);
        if (!ex) {
            if (log) fprintf(log, "[DitBlock4x] skip: loadSuperKernelOmc failed\n");
            return false;
        }
        size_t sum = 0;
        auto allocT = [&](int idx, bool isIn, size_t minBytes, NN_Tensor *&outT) -> uint8_t * {
            outT = kirin_npu::allocSuperKernelTensor(devId, ex, idx, isIn, sum);
            size_t sz = 0;
            if (!outT || OH_NNTensor_GetSize(outT, &sz) != OH_NN_SUCCESS || sz < minBytes) return nullptr;
            return static_cast<uint8_t *>(OH_NNTensor_GetDataBuffer(outT));
        };
        pXIn     = reinterpret_cast<__fp16 *>(allocT(0, true, 128u * 512u * 2u, tXIn));
        pScratch = reinterpret_cast<int32_t *>(allocT(8, true, 524288u * 4u, tScratch));
        pXOut    = reinterpret_cast<__fp16 *>(allocT(0, false, 128u * 512u * 2u, tXOut));
        bool okIo = (pXIn && pScratch && pXOut);
        for (int s = 0; s < 2 && okIo; ++s) {
            pAda[s]  = reinterpret_cast<float *>(allocT(4, true, kAdaBlkF32 * 4u, tAda[s]));
            pAttK[s] = reinterpret_cast<__fp16 *>(allocT(5, true, 4u * 16u * kMaxKv * kHeadD * 2u, tAttK[s]));
            pAttV[s] = reinterpret_cast<__fp16 *>(allocT(6, true, 4u * 16u * kMaxKv * kHeadD * 2u, tAttV[s]));
            pCnn[s]  = reinterpret_cast<__fp16 *>(allocT(7, true, 4u * 8u * 512u * 2u, tCnn[s]));
            pMeta[s] = reinterpret_cast<int32_t *>(allocT(9, true, 16u * 4u, tMeta[s]));
            if (!pAda[s] || !pAttK[s] || !pAttV[s] || !pCnn[s] || !pMeta[s]) okIo = false;
        }
        if (!okIo) {
            if (log) fprintf(log, "[DitBlock4x] skip: IO tensor alloc failed\n");
            reset();
            return false;
        }
        for (int b = 0; b < kBlocks; ++b) {
            pWBlk[b] = allocT(1, true, kWBlkBytes, tWBlk[b]);
            pSBlk[b] = reinterpret_cast<float *>(allocT(2, true, kSBlkElems * 4u, tSBlk[b]));
            pBBlk[b] = reinterpret_cast<float *>(allocT(3, true, kBBlkElems * 4u, tBBlk[b]));
            if (!pWBlk[b] || !pSBlk[b] || !pBBlk[b]) {
                if (log) fprintf(log, "[DitBlock4x] skip: weight blk[%d] ION alloc failed\n", b);
                reset();
                return false;
            }
        }
        memset(pScratch, 0, 524288u * 4u);
        npuStop = false; npuHasJob = false; npuDone = true;
        npuWorker = std::thread([this] {
            kirin_npu::pinThreadToKirinComputeCores();
            for (;;) {
                int slot = 0, blk = 0;
                {
                    std::unique_lock<std::mutex> g(npuMu);
                    npuCv.wait(g, [&] { return npuStop || npuHasJob; });
                    if (npuStop) return;
                    slot = npuJobSlot;
                    blk = npuJobBlk;
                    npuHasJob = false;
                }
                memset(pScratch, 0, 64u * sizeof(int32_t));
#if defined(__aarch64__)
                asm volatile("dsb sy" ::: "memory");
#endif
                NN_Tensor *ins[10] = {
                    tXIn, tWBlk[blk], tSBlk[blk], tBBlk[blk],
                    tAda[slot], tAttK[slot], tAttV[slot], tCnn[slot], tScratch, tMeta[slot]
                };
                double t0 = now();
                OH_NN_ReturnCode rc = kirin_npu::kirinNpuRunSync(ex, ins, 10, &tXOut, 1);
                if (rc != OH_NN_SUCCESS) {
                    // Retry once on transient NNRT contention (e.g., concurrent Thinker NPU prefill)
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    memset(pScratch, 0, 64u * sizeof(int32_t));
#if defined(__aarch64__)
                    asm volatile("dsb sy" ::: "memory");
#endif
                    rc = kirin_npu::kirinNpuRunSync(ex, ins, 10, &tXOut, 1);
                }
                double dt = now() - t0;
                {
                    std::lock_guard<std::mutex> g(npuMu);
                    npuJobRc = rc;
                    npuJobMs = dt;
                    npuDone = true;
                }
                npuCv.notify_one();
            }
        });
        ionMb = double(sum) / (1024.0 * 1024.0);
        omcLoaded = true;
        return true;
    }

    // Bind & pack all 16 layers directly from POD Dit4xBoundTensors into 4 persistent ION superblocks!
    bool bindAndVerify(const Dit4xBoundTensors &bound, FILE *log = nullptr) {
        if (!omcLoaded || !bound.valid) return false;
        double t0 = now();
        const ggml_tensor *tTeW0 = bound.teW0;
        const ggml_tensor *tTeB0 = bound.teB0;
        const ggml_tensor *tTeW2 = bound.teW2;
        const ggml_tensor *tTeB2 = bound.teB2;
        const ggml_tensor *tInW  = bound.inW;
        const ggml_tensor *tInB  = bound.inB;
        const ggml_tensor *tFAW  = bound.finAdaW;
        const ggml_tensor *tFAB  = bound.finAdaB;
        const ggml_tensor *tFLW  = bound.finLinW;
        const ggml_tensor *tFLB  = bound.finLinB;
        if (!tTeW0 || !tTeB0 || !tTeW2 || !tTeB2 || !tInW || !tInB || !tFAW || !tFAB || !tFLW || !tFLB) {
            if (log) fprintf(log, "[DitBlock4x] skip: missing boundary GGUF tensors\n");
            return false;
        }
        freqDim = int(tTeW0->ne[0]);
        if (tInW->ne[0] != kInCatC || tInW->ne[1] != kH || tFLW->ne[0] != kH || tFLW->ne[1] != kMelC) {
            if (log) fprintf(log, "[DitBlock4x] skip: unexpected dims in=(%lld,%lld) out=(%lld,%lld)\n",
                             (long long)tInW->ne[0], (long long)tInW->ne[1],
                             (long long)tFLW->ne[0], (long long)tFLW->ne[1]);
            return false;
        }
        readTensorF32(tTeW0, teW0); readTensorF32(tTeB0, teB0);
        readTensorF32(tTeW2, teW2); readTensorF32(tTeB2, teB2);
        readTensorF32(tInW, inProjW); readTensorF32(tInB, inProjB);
        readTensorF32(tFAW, finAdaW); readTensorF32(tFAB, finAdaB);
        readTensorF32(tFLW, finLinW); readTensorF32(tFLB, finLinB);

        const auto *lt = bound.layers;
        for (int L = 0; L < kDepth; ++L) {
            const auto &x = lt[L];
            if (!x.wq || !x.wk || !x.wv || !x.bq || !x.bk || !x.bv || !x.wo || !x.bo ||
                !x.wc1 || !x.bc1 || !x.wc2 || !x.bc2 || !x.wf1 || !x.bf1 || !x.wf2 || !x.bf2 ||
                !x.qnw || !x.qnb || !x.knw || !x.knb || !x.clw || !x.clb || !x.adaw || !x.adab) {
                if (log) fprintf(log, "[DitBlock4x] skip: missing layer %d tensor\n", L);
                return false;
            }
            readTensorF32(x.adaw, blkAdaW[L]);
            readTensorF32(x.adab, blkAdaB[L]);
        }

        // Pack all 16 layers in parallel across 4 threads directly into persistent ION buffers!
        pool.run(kDepth, 1, [&](int L, int) {
            const int blk = L / kLocLayers;
            const int loc = L % kLocLayers;
            const auto &x = lt[L];
            uint8_t *wBase = pWBlk[blk] + size_t(loc) * kWLayerBytes;
            float   *sBase = pSBlk[blk] + size_t(loc) * kSLayerElems;
            float   *bBase = pBBlk[blk] + size_t(loc) * kBLayerElems;
            memset(bBase, 0, kBLayerElems * sizeof(float));

            std::vector<float> tmp1, tmp2, tmp3, mat;
            // QKV [1536, 512]
            readTensorF32(x.wq, tmp1); readTensorF32(x.wk, tmp2); readTensorF32(x.wv, tmp3);
            mat.resize(size_t(kQkv) * kH);
            memcpy(mat.data(),                     tmp1.data(), tmp1.size() * 4);
            memcpy(mat.data() + 512u * kH,         tmp2.data(), tmp2.size() * 4);
            memcpy(mat.data() + 1024u * kH,        tmp3.data(), tmp3.size() * 4);
            packS8S4K256(mat.data(), kQkv, kH, wBase + kOffWQkv, sBase + kOffSQkv);
            readTensorF32(x.bq, tmp1); readTensorF32(x.bk, tmp2); readTensorF32(x.bv, tmp3);
            memcpy(bBase + kOffSQkv,        tmp1.data(), 512u * 4);
            memcpy(bBase + kOffSQkv + 512u, tmp2.data(), 512u * 4);
            memcpy(bBase + kOffSQkv + 1024u,tmp3.data(), 512u * 4);

            // Out [512, 512]
            readTensorF32(x.wo, mat);
            packS8S4K256(mat.data(), kH, kH, wBase + kOffWO, sBase + kOffSO);
            readTensorF32(x.bo, tmp1);
            memcpy(bBase + kOffSO, tmp1.data(), 512u * 4);

            // Conv1 & Conv2: GGUF [K=3, Cin=512, Cout=512] -> [Cout=512, K=3, Cin=512] = [512, 1536]
            auto packConv = [&](const ggml_tensor *wc, const ggml_tensor *bc, size_t wOff, size_t sOff) {
                readTensorF32(wc, tmp1);
                mat.resize(size_t(kH) * kConvK);
                for (int co = 0; co < kH; ++co) {
                    for (int ci = 0; ci < kH; ++ci) {
                        for (int tap = 0; tap < 3; ++tap) {
                            mat[size_t(co) * kConvK + size_t(tap) * kH + ci] =
                                tmp1[(size_t(co) * kH + ci) * 3u + tap];
                        }
                    }
                }
                packS8S4K256(mat.data(), kH, kConvK, wBase + wOff, sBase + sOff);
                readTensorF32(bc, tmp2);
                memcpy(bBase + sOff, tmp2.data(), 512u * 4);
            };
            packConv(x.wc1, x.bc1, kOffWC1, kOffSC1);
            packConv(x.wc2, x.bc2, kOffWC2, kOffSC2);

            // MLP FC1 [2048, 512] & FC2 [512, 2048]
            readTensorF32(x.wf1, mat);
            packS8S4K256(mat.data(), kMlp, kH, wBase + kOffWF1, sBase + kOffSF1);
            readTensorF32(x.bf1, tmp1);
            memcpy(bBase + kOffSF1, tmp1.data(), kMlp * 4);

            readTensorF32(x.wf2, mat);
            packS8S4K256(mat.data(), kH, kMlp, wBase + kOffWF2, sBase + kOffSF2);
            readTensorF32(x.bf2, tmp1);
            memcpy(bBase + kOffSF2, tmp1.data(), kH * 4);

            // QK-Norm & Conv LN
            readTensorF32(x.qnw, tmp1); memcpy(bBase + kOffQNormW, tmp1.data(), 64u * 4);
            readTensorF32(x.qnb, tmp1); memcpy(bBase + kOffQNormB, tmp1.data(), 64u * 4);
            readTensorF32(x.knw, tmp1); memcpy(bBase + kOffKNormW, tmp1.data(), 64u * 4);
            readTensorF32(x.knb, tmp1); memcpy(bBase + kOffKNormB, tmp1.data(), 64u * 4);
            readTensorF32(x.clw, tmp1); memcpy(bBase + kOffCLnW,   tmp1.data(), 512u * 4);
            readTensorF32(x.clb, tmp1); memcpy(bBase + kOffCLnB,   tmp1.data(), 512u * 4);
        });

        // Precompute fixed cosine Euler timesteps (steps=5)
        ensurePrecomputedAda(5);
        weightsBound = true;

        // Real-weights silicon self-test on Block 0 (layers 0..3, T=16, tCache=0) vs exact CPU FP32!
        const bool ok = verifyBlock0(lt, log);
        if (log) {
            fprintf(log, "[DitBlock4x] %s 4L cos=%.6f rel_l2=%.5f ms=%.2f pack=%.1fms ion=%.1fMB\n",
                    ok ? "verify PASS" : "verify FAIL (fallback CPU)",
                    verifyCos, verifyRelL2, verifyMs, now() - t0, ionMb);
        }
        ready = ok;
        return ok;
    }

    void computeTimestepEmbed(float tScalar, float *out512) const {
        const int half = freqDim / 2;
        std::vector<float> emb(static_cast<size_t>(freqDim), 0.f);
        const float ts = tScalar * 1000.0f;
        const float logP = std::log(10000.0f);
        for (int j = 0; j < half; ++j) {
            float freq = std::exp(-logP * float(j) / float(half));
            float arg = ts * freq;
            emb[j] = std::cos(arg);
            emb[j + half] = std::sin(arg);
        }
        alignas(64) float h[kH];
        linearF32(emb.data(), teW0.data(), teB0.data(), h, 1, freqDim, kH);
        for (int i = 0; i < kH; ++i) h[i] = h[i] / (1.0f + std::exp(-h[i])); // SiLU
        linearF32(h, teW2.data(), teB2.data(), out512, 1, kH, kH);
    }

    static std::vector<float> cosineTimesteps(int steps) {
        std::vector<float> t(static_cast<size_t>(steps + 1), 0.f);
        for (int i = 0; i <= steps; ++i) {
            float u = float(i) / float(steps);
            t[size_t(i)] = 1.0f - std::cos(0.5f * 3.14159265358979323846f * u);
        }
        return t;
    }

    void ensurePrecomputedAda(int steps) {
        if (cachedSteps == steps && preFinShift.size() == size_t(steps)) return;
        cachedSteps = steps;
        auto tSpan = cosineTimesteps(steps);
        for (int b = 0; b < kBlocks; ++b) {
            preAda[b].assign(size_t(steps), std::vector<float>(kAdaBlkF32, 0.f));
        }
        preFinShift.assign(size_t(steps), std::vector<float>(kH, 0.f));
        preFinScale.assign(size_t(steps), std::vector<float>(kH, 0.f));

        for (int s = 0; s < steps; ++s) {
            alignas(64) float te[kH], teSilu[kH];
            computeTimestepEmbed(tSpan[size_t(s)], te);
            for (int i = 0; i < kH; ++i) teSilu[i] = te[i] / (1.0f + std::exp(-te[i]));

            alignas(64) float fAda[2 * kH];
            linearF32(teSilu, finAdaW.data(), finAdaB.data(), fAda, 1, kH, 2 * kH);
            memcpy(preFinShift[size_t(s)].data(), fAda,      kH * 4);
            memcpy(preFinScale[size_t(s)].data(), fAda + kH, kH * 4);

            for (int blk = 0; blk < kBlocks; ++blk) {
                float *dst = preAda[blk][size_t(s)].data();
                for (int loc = 0; loc < kLocLayers; ++loc) {
                    const int L = blk * kLocLayers + loc;
                    float *lDst = dst + size_t(loc) * kAdaLayerF32;
                    linearF32(teSilu, blkAdaW[L].data(), blkAdaB[L].data(), lDst, 1, kH, 9 * kH);
                    // Batch 1 receives the exact same timestep modulation
                    memcpy(lDst + 9u * kH, lDst, 9u * kH * sizeof(float));
                }
            }
        }
    }

    template <typename LayerTensors>
    bool verifyBlock0(const LayerTensors *lt, FILE *log) {
        constexpr int T = 16;
        std::vector<float> xF(2 * T * kH);
        uint32_t rng = 0x13579BDFu;
        auto nxt = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return (float(int32_t(rng) >> 16) / 32768.0f) * 0.4f;
        };
        for (auto &v : xF) v = nxt();

        // Populate xIn, adaIn (step 0, block 0), zero attK/attV/cnnCache/evtGm
        memset(pXIn, 0, 128u * kH * sizeof(__fp16));
        for (int b = 0; b < 2; ++b) {
            cvtF32ToF16(xF.data() + size_t(b * T) * kH, pXIn + size_t(b * 64) * kH, T * kH);
        }
        memcpy(pAda[0], preAda[0][0].data(), kAdaBlkF32 * sizeof(float));
        memset(pAttK[0], 0, 4u * 16u * kMaxKv * kHeadD * sizeof(__fp16));
        memset(pAttV[0], 0, 4u * 16u * kMaxKv * kHeadD * sizeof(__fp16));
        memset(pCnn[0],  0, 4u * 8u * kH * sizeof(__fp16));
        memset(pScratch, 0, 64u * sizeof(int32_t));
        memset(pMeta[0], 0, 16u * sizeof(int32_t));
        pMeta[0][0] = T; pMeta[0][1] = 0; pMeta[0][2] = 0; pMeta[0][3] = 4; pMeta[0][4] = 0;

        NN_Tensor *ins[10] = {tXIn, tWBlk[0], tSBlk[0], tBBlk[0], tAda[0], tAttK[0], tAttV[0], tCnn[0], tScratch, tMeta[0]};
        double t0 = now();
        OH_NN_ReturnCode rc = kirin_npu::kirinNpuRunSync(ex, ins, 10, &tXOut, 1);
        verifyMs = now() - t0;
        if (rc != OH_NN_SUCCESS) {
            if (log) fprintf(log, "[DitBlock4x] verify run rc=%d\n", int(rc));
            return false;
        }
        std::vector<float> yNpu(2 * T * kH);
        for (int b = 0; b < 2; ++b) {
            cvtF16ToF32(pXOut + size_t(b * 64) * kH, yNpu.data() + size_t(b * T) * kH, T * kH);
        }

        // Exact FP32 CPU reference for layers 0..3
        auto lnRow = [](const float *in, float *out, int C, float eps, const float *w, const float *b) {
            double s = 0, s2 = 0;
            for (int i = 0; i < C; ++i) { s += in[i]; s2 += double(in[i]) * in[i]; }
            double mean = s / C;
            double var = std::max(0.0, s2 / C - mean * mean);
            float inv = float(1.0 / std::sqrt(var + eps));
            for (int i = 0; i < C; ++i) {
                float v = (in[i] - float(mean)) * inv;
                if (w) v *= w[i];
                if (b) v += b[i];
                out[i] = v;
            }
        };
        std::vector<float> cur = xF;
        for (int loc = 0; loc < 4; ++loc) {
            const auto &x = lt[loc];
            const float *ada0 = preAda[0][0].data() + size_t(loc) * kAdaLayerF32;
            std::vector<float> wq, wk, wv, bq, bk, bv, wo, bo, wc1, bc1, wc2, bc2, wf1, bf1, wf2, bf2;
            std::vector<float> qnw, qnb, knw, knb, clw, clb;
            readTensorF32(x.wq, wq); readTensorF32(x.wk, wk); readTensorF32(x.wv, wv);
            readTensorF32(x.bq, bq); readTensorF32(x.bk, bk); readTensorF32(x.bv, bv);
            readTensorF32(x.wo, wo); readTensorF32(x.bo, bo);
            readTensorF32(x.wc1, wc1); readTensorF32(x.bc1, bc1);
            readTensorF32(x.wc2, wc2); readTensorF32(x.bc2, bc2);
            readTensorF32(x.wf1, wf1); readTensorF32(x.bf1, bf1);
            readTensorF32(x.wf2, wf2); readTensorF32(x.bf2, bf2);
            readTensorF32(x.qnw, qnw); readTensorF32(x.qnb, qnb);
            readTensorF32(x.knw, knw); readTensorF32(x.knb, knb);
            readTensorF32(x.clw, clw); readTensorF32(x.clb, clb);

            std::vector<float> wQkv(size_t(kQkv) * kH), bQkv(kQkv);
            memcpy(wQkv.data(), wq.data(), wq.size() * 4);
            memcpy(wQkv.data() + 512u * kH, wk.data(), wk.size() * 4);
            memcpy(wQkv.data() + 1024u * kH, wv.data(), wv.size() * 4);
            memcpy(bQkv.data(), bq.data(), 512u * 4);
            memcpy(bQkv.data() + 512u, bk.data(), 512u * 4);
            memcpy(bQkv.data() + 1024u, bv.data(), 512u * 4);

            std::vector<float> mod1(2 * T * kH), qkv(2 * T * kQkv), attnOut(2 * T * kH), oProj(2 * T * kH);
            for (int b = 0; b < 2; ++b) {
                const float *sh = ada0 + size_t(b) * 9u * kH + 0u * kH;
                const float *sc = ada0 + size_t(b) * 9u * kH + 1u * kH;
                for (int t = 0; t < T; ++t) {
                    float *dst = mod1.data() + size_t(b * T + t) * kH;
                    lnRow(cur.data() + size_t(b * T + t) * kH, dst, kH, 1e-6f, nullptr, nullptr);
                    for (int c = 0; c < kH; ++c) dst[c] = dst[c] * (1.0f + sc[c]) + sh[c];
                }
            }
            linearF32(mod1.data(), wQkv.data(), bQkv.data(), qkv.data(), 2 * T, kH, kQkv);
            // QK-Norm + Bidirectional chunk attention
            for (int b = 0; b < 2; ++b) {
                for (int h = 0; h < kHeads; ++h) {
                    float qn[T * 64], kn[T * 64], vn[T * 64];
                    for (int t = 0; t < T; ++t) {
                        const float *row = qkv.data() + size_t(b * T + t) * kQkv;
                        lnRow(row + h * 64, qn + t * 64, 64, 1e-5f, qnw.data(), qnb.data());
                        lnRow(row + 512 + h * 64, kn + t * 64, 64, 1e-5f, knw.data(), knb.data());
                        memcpy(vn + t * 64, row + 1024 + h * 64, 64 * 4);
                    }
                    for (int q = 0; q < T; ++q) {
                        float scs[T], mx = -1e30f;
                        for (int k = 0; k < T; ++k) {
                            float d = 0.f;
                            for (int i = 0; i < 64; ++i) d += qn[q * 64 + i] * kn[k * 64 + i];
                            scs[k] = d * 0.125f;
                            if (scs[k] > mx) mx = scs[k];
                        }
                        float sl = 0.f;
                        for (int k = 0; k < T; ++k) { scs[k] = std::exp(scs[k] - mx); sl += scs[k]; }
                        float *outR = attnOut.data() + size_t(b * T + q) * kH + h * 64;
                        for (int i = 0; i < 64; ++i) {
                            float a = 0.f;
                            for (int k = 0; k < T; ++k) a += scs[k] * vn[k * 64 + i];
                            outR[i] = a / sl;
                        }
                    }
                }
            }
            linearF32(attnOut.data(), wo.data(), bo.data(), oProj.data(), 2 * T, kH, kH);
            for (int b = 0; b < 2; ++b) {
                const float *gt = ada0 + size_t(b) * 9u * kH + 2u * kH;
                for (int t = 0; t < T; ++t) {
                    float *cr = cur.data() + size_t(b * T + t) * kH;
                    const float *orw = oProj.data() + size_t(b * T + t) * kH;
                    for (int c = 0; c < kH; ++c) cr[c] += orw[c] * gt[c];
                }
            }
            // Conv block
            std::vector<float> mod3(2 * T * kH), col(2 * T * kConvK, 0.f), c1(2 * T * kH), c2(2 * T * kH);
            std::vector<float> wc1m(kH * kConvK), wc2m(kH * kConvK);
            for (int co = 0; co < kH; ++co)
                for (int ci = 0; ci < kH; ++ci)
                    for (int tap = 0; tap < 3; ++tap) {
                        wc1m[size_t(co) * kConvK + tap * kH + ci] = wc1[(size_t(co) * kH + ci) * 3 + tap];
                        wc2m[size_t(co) * kConvK + tap * kH + ci] = wc2[(size_t(co) * kH + ci) * 3 + tap];
                    }
            for (int b = 0; b < 2; ++b) {
                const float *sh = ada0 + size_t(b) * 9u * kH + 6u * kH;
                const float *sc = ada0 + size_t(b) * 9u * kH + 7u * kH;
                for (int t = 0; t < T; ++t) {
                    float *dst = mod3.data() + size_t(b * T + t) * kH;
                    lnRow(cur.data() + size_t(b * T + t) * kH, dst, kH, 1e-6f, nullptr, nullptr);
                    for (int c = 0; c < kH; ++c) dst[c] = dst[c] * (1.0f + sc[c]) + sh[c];
                }
                for (int t = 0; t < T; ++t)
                    for (int tap = 0; tap < 3; ++tap) {
                        int srcT = t - 2 + tap;
                        if (srcT >= 0) memcpy(col.data() + size_t(b * T + t) * kConvK + tap * kH,
                                              mod3.data() + size_t(b * T + srcT) * kH, kH * 4);
                    }
            }
            linearF32(col.data(), wc1m.data(), bc1.data(), c1.data(), 2 * T, kConvK, kH);
            for (int r = 0; r < 2 * T; ++r) {
                float *row = c1.data() + size_t(r) * kH;
                lnRow(row, row, kH, 1e-5f, clw.data(), clb.data());
                for (int c = 0; c < kH; ++c) {
                    float v = row[c];
                    float sp = v > 14.f ? v : std::log1p(std::exp(v));
                    row[c] = v * std::tanh(sp);
                }
            }
            std::fill(col.begin(), col.end(), 0.f);
            for (int b = 0; b < 2; ++b)
                for (int t = 0; t < T; ++t)
                    for (int tap = 0; tap < 3; ++tap) {
                        int srcT = t - 2 + tap;
                        if (srcT >= 0) memcpy(col.data() + size_t(b * T + t) * kConvK + tap * kH,
                                              c1.data() + size_t(b * T + srcT) * kH, kH * 4);
                    }
            linearF32(col.data(), wc2m.data(), bc2.data(), c2.data(), 2 * T, kConvK, kH);
            for (int b = 0; b < 2; ++b) {
                const float *gt = ada0 + size_t(b) * 9u * kH + 8u * kH;
                for (int t = 0; t < T; ++t) {
                    float *cr = cur.data() + size_t(b * T + t) * kH;
                    const float *c2r = c2.data() + size_t(b * T + t) * kH;
                    for (int c = 0; c < kH; ++c) cr[c] += c2r[c] * gt[c];
                }
            }
            // MLP block
            std::vector<float> mod2(2 * T * kH), fc1(2 * T * kMlp), fc2(2 * T * kH);
            for (int b = 0; b < 2; ++b) {
                const float *sh = ada0 + size_t(b) * 9u * kH + 3u * kH;
                const float *sc = ada0 + size_t(b) * 9u * kH + 4u * kH;
                for (int t = 0; t < T; ++t) {
                    float *dst = mod2.data() + size_t(b * T + t) * kH;
                    lnRow(cur.data() + size_t(b * T + t) * kH, dst, kH, 1e-6f, nullptr, nullptr);
                    for (int c = 0; c < kH; ++c) dst[c] = dst[c] * (1.0f + sc[c]) + sh[c];
                }
            }
            linearF32(mod2.data(), wf1.data(), bf1.data(), fc1.data(), 2 * T, kH, kMlp);
            for (auto &v : fc1) {
                float u = 0.7978845608f * (v + 0.044715f * v * v * v);
                v = 0.5f * v * (1.0f + std::tanh(u));
            }
            linearF32(fc1.data(), wf2.data(), bf2.data(), fc2.data(), 2 * T, kMlp, kH);
            for (int b = 0; b < 2; ++b) {
                const float *gt = ada0 + size_t(b) * 9u * kH + 5u * kH;
                for (int t = 0; t < T; ++t) {
                    float *cr = cur.data() + size_t(b * T + t) * kH;
                    const float *f2r = fc2.data() + size_t(b * T + t) * kH;
                    for (int c = 0; c < kH; ++c) cr[c] += f2r[c] * gt[c];
                }
            }
        }

        double dot = 0, nA = 0, nB = 0, err2 = 0;
        for (size_t i = 0; i < cur.size(); ++i) {
            double a = yNpu[i], b = cur[i];
            if (!std::isfinite(a)) return false;
            dot += a * b; nA += a * a; nB += b * b;
            double d = a - b; err2 += d * d;
        }
        verifyCos = dot / std::max(std::sqrt(nA * nB), 1e-12);
        verifyRelL2 = std::sqrt(err2 / std::max(nB, 1e-12));
        return verifyCos > 0.96 && std::isfinite(verifyCos);
    }

    // Complete 5-step Euler CFG Token2Mel chunk execution bypassing GGML DiT graph completely!
    bool runO5Chunk(const float *muBct, int64_t T, const float *spk80,
                    int steps, float cfgRate, int64_t validFrames, int64_t promptFrames,
                    bool preservePrompt, ggml_tensor *attPacked, ggml_tensor *cnnPacked,
                    const float *xInitBct, std::vector<float> &melBctOut, bool paired) {
        if (!ready || !muBct || !spk80 || !attPacked || !cnnPacked || !xInitBct) return false;
        if (T < 2 || T > kMaxT || steps < 1 || steps > 16) return false;
        const int64_t capacity = attPacked->ne[1];
        const int64_t TC = validFrames;
        if (TC < 0 || TC > capacity || TC + T > kMaxKv) return false;
        if (attPacked->ne[0] != 128 || attPacked->ne[2] != kHeads * kDepth * steps || attPacked->ne[3] != 2)
            return false;
        if (cnnPacked->ne[0] != 1024 || cnnPacked->ne[1] != 2 || cnnPacked->ne[2] != kDepth * steps || cnnPacked->ne[3] != 2)
            return false;
        if (attPacked->nb[0] != sizeof(float) || cnnPacked->nb[0] != sizeof(float)) return false;
        if (!attPacked->data || !cnnPacked->data) return false;

        std::lock_guard<std::mutex> lk(mu);
        double tAll0 = now();
        ensurePrecomputedAda(steps);

        uint8_t *attHost = static_cast<uint8_t *>(attPacked->data);
        uint8_t *cnnHost = static_cast<uint8_t *>(cnnPacked->data);
        const size_t aNb[4] = {attPacked->nb[0], attPacked->nb[1], attPacked->nb[2], attPacked->nb[3]};
        const size_t cNb[4] = {cnnPacked->nb[0], cnnPacked->nb[1], cnnPacked->nb[2], cnnPacked->nb[3]};

        auto planeOffset = [&](int64_t slot, int64_t b, int64_t h) -> size_t {
            return paired ? size_t((slot * 2 + b) * kHeads + h) * aNb[2]
                          : size_t(slot * kHeads + h) * aNb[2] + size_t(b) * aNb[3];
        };

        std::vector<float> xBct(static_cast<size_t>(kMelC * T), 0.f);
        memcpy(xBct.data(), xInitBct, xBct.size() * sizeof(float));

        // Precompute static conditional part of in_proj: mu(80) + spk(80) + cond(0) -> Batch 0 only!
        // Batch 0: x_cat = [x, mu, spk, 0], Batch 1: x_cat = [x, 0, 0, 0].
        // So in_proj(x_cat) = x @ W_x + b + (b==0 ? (mu @ W_mu + spk @ W_spk) : 0)!
        std::vector<float> baseCond(size_t(T * kH), 0.f);
        std::vector<float> catRow(size_t(kInCatC), 0.f);
        for (int64_t t = 0; t < T; ++t) {
            memset(catRow.data(), 0, kMelC * 4);
            for (int c = 0; c < kMelC; ++c) {
                catRow[kMelC + c]     = muBct[size_t(c) * T + t];
                catRow[2 * kMelC + c] = spk80[c];
                catRow[3 * kMelC + c] = 0.f;
            }
            linearF32(catRow.data(), inProjW.data(), nullptr, baseCond.data() + size_t(t) * kH, 1, kInCatC, kH);
        }

        auto tSpan = cosineTimesteps(steps);
        const int64_t keepHist = std::max<int64_t>(0, capacity - promptFrames);
        const int64_t baseOff = capacity - std::min<int64_t>(TC + T, capacity);
        const bool directEvict = (TC + T > capacity) && preservePrompt && (T <= keepHist);
        const bool useShadow = preservePrompt && promptFrames > 0 && keepHist > 0 && TC >= promptFrames && TC <= capacity;
        const int64_t histLen = useShadow ? (TC - promptFrames) : 0;

        // Initialize/sync persistent pre-split FP16 KV + CNN shadow cache (eliminates 259 MB FP32<->FP16/chunk!)
        double npuSum = 0.0, ioSum = 0.0;
        if (useShadow) {
            double tSh0 = now();
            auto fnv64 = [](const void *p, size_t len, uint64_t h) {
                const auto *b = static_cast<const uint8_t *>(p);
                for (size_t i = 0; i < len; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
                return h;
            };
            uint64_t fp = 14695981039346656037ULL;
            int64_t metaFp[3] = { steps, promptFrames, keepHist };
            fp = fnv64(metaFp, sizeof(metaFp), fp);
            for (int64_t sSlot : { int64_t(0), int64_t(steps * kDepth - 1) }) {
                const uint8_t *pl = attHost + size_t(capacity - promptFrames) * aNb[1] + planeOffset(sSlot, 0, 0);
                fp = fnv64(pl, 128 * sizeof(float), fp);
                fp = fnv64(pl + size_t(promptFrames - 1) * aNb[1], 128 * sizeof(float), fp);
            }
            const size_t nPlanes = size_t(steps) * kDepth * 16u;
            const bool needPromptSnap = (shPromptFp != fp || shSteps != steps ||
                                         shPrompt != int(promptFrames) || shKeepHist != int(keepHist));
            if (needPromptSnap) {
                shPromptK.resize(nPlanes * size_t(promptFrames) * kHeadD);
                shPromptV.resize(nPlanes * size_t(promptFrames) * kHeadD);
                shHistK.resize(nPlanes * size_t(keepHist) * kHeadD);
                shHistV.resize(nPlanes * size_t(keepHist) * kHeadD);
                shCnn.resize(size_t(steps) * kDepth * 4096u);
                pool.run(steps * kDepth, 1, [&](int slIdx, int) {
                    for (int b = 0; b < 2; ++b) {
                        for (int h = 0; h < kHeads; ++h) {
                            const int bh = b * kHeads + h;
                            const size_t pid = size_t(slIdx) * 16u + size_t(bh);
                            const uint8_t *plane = attHost + size_t(capacity - promptFrames) * aNb[1] + planeOffset(slIdx, b, h);
                            __fp16 *pk = shPromptK.data() + pid * size_t(promptFrames) * kHeadD;
                            __fp16 *pv = shPromptV.data() + pid * size_t(promptFrames) * kHeadD;
                            for (int64_t tc = 0; tc < promptFrames; ++tc) {
                                const float *src = reinterpret_cast<const float *>(plane + size_t(tc) * aNb[1]);
                                cvtF32ToF16(src,      pk + size_t(tc) * kHeadD, kHeadD);
                                cvtF32ToF16(src + 64, pv + size_t(tc) * kHeadD, kHeadD);
                            }
                        }
                    }
                });
                shPromptFp = fp;
                shSteps = steps;
                shPrompt = int(promptFrames);
                shKeepHist = int(keepHist);
                shHistLen = -1;
            }
            if (histLen == 0 || shHistLen != int(histLen)) {
                pool.run(steps * kDepth, 1, [&](int slIdx, int) {
                    for (int b = 0; b < 2; ++b) {
                        if (histLen > 0) {
                            for (int h = 0; h < kHeads; ++h) {
                                const int bh = b * kHeads + h;
                                const size_t pid = size_t(slIdx) * 16u + size_t(bh);
                                const uint8_t *plane = attHost + size_t(capacity - TC) * aNb[1] + planeOffset(slIdx, b, h);
                                __fp16 *hk = shHistK.data() + pid * size_t(keepHist) * kHeadD;
                                __fp16 *hv = shHistV.data() + pid * size_t(keepHist) * kHeadD;
                                for (int64_t tc = 0; tc < histLen; ++tc) {
                                    const float *src = reinterpret_cast<const float *>(plane + size_t(tc) * aNb[1]);
                                    cvtF32ToF16(src,      hk + size_t(tc) * kHeadD, kHeadD);
                                    cvtF32ToF16(src + 64, hv + size_t(tc) * kHeadD, kHeadD);
                                }
                            }
                        }
                        __fp16 *dstC1 = shCnn.data() + size_t(slIdx) * 4096u + size_t(b) * 1024u;
                        __fp16 *dstC2 = dstC1 + 2048u;
                        for (int f = 0; f < 2; ++f) {
                            const float *row = reinterpret_cast<const float *>(
                                cnnHost + size_t(f) * cNb[1] + size_t(slIdx) * cNb[2] + size_t(b) * cNb[3]);
                            cvtF32ToF16(row,      dstC1 + size_t(f) * kH, kH);
                            cvtF32ToF16(row + kH, dstC2 + size_t(f) * kH, kH);
                        }
                    }
                });
                shHistLen = int(histLen);
            }
            ioSum += now() - tSh0;
        }

        auto stageBlock = [&](int slot, int step, int blk) {
            memcpy(pAda[slot], preAda[blk][size_t(step)].data(), kAdaBlkF32 * sizeof(float));
            pMeta[slot][0] = int32_t(T);
            pMeta[slot][1] = int32_t(TC);
            pMeta[slot][2] = 0;
            pMeta[slot][3] = kLocLayers;
            pMeta[slot][4] = 0;
            if (useShadow) {
                const size_t hBytes = size_t(histLen) * kHeadD * sizeof(__fp16);
                const size_t pBytes = size_t(promptFrames) * kHeadD * sizeof(__fp16);
                pool.run(kLocLayers, 1, [&](int loc, int) {
                    const int64_t layer = int64_t(blk * kLocLayers + loc);
                    const size_t slIdx = size_t(step) * kDepth + size_t(layer);
                    const size_t kvBase = size_t(loc) * 16u * kMaxKv * kHeadD;
                    for (int bh = 0; bh < 16; ++bh) {
                        const size_t pid = slIdx * 16u + size_t(bh);
                        __fp16 *dstK = pAttK[slot] + kvBase + size_t(bh) * kMaxKv * kHeadD;
                        __fp16 *dstV = pAttV[slot] + kvBase + size_t(bh) * kMaxKv * kHeadD;
                        if (hBytes > 0) {
                            kirin_npu::memcpyNtArm64(dstK, shHistK.data() + pid * size_t(keepHist) * kHeadD, hBytes);
                            kirin_npu::memcpyNtArm64(dstV, shHistV.data() + pid * size_t(keepHist) * kHeadD, hBytes);
                        }
                        kirin_npu::memcpyNtArm64(dstK + size_t(histLen) * kHeadD,
                                                 shPromptK.data() + pid * size_t(promptFrames) * kHeadD, pBytes);
                        kirin_npu::memcpyNtArm64(dstV + size_t(histLen) * kHeadD,
                                                 shPromptV.data() + pid * size_t(promptFrames) * kHeadD, pBytes);
                    }
                    kirin_npu::memcpyNtArm64(pCnn[slot] + size_t(loc) * 4096u,
                                             shCnn.data() + slIdx * 4096u, 4096u * sizeof(__fp16));
#if defined(__aarch64__)
                    asm volatile("dsb sy" ::: "memory");
#endif
                });
                return;
            }
            pool.run(kLocLayers, 1, [&](int loc, int) {
                const int64_t layer = int64_t(blk * kLocLayers + loc);
                const int64_t slIdx = int64_t(step) * kDepth + layer;
                const size_t kvBase = size_t(loc) * 16u * kMaxKv * kHeadD;
                alignas(64) __fp16 kBlk[16 * kHeadD];
                alignas(64) __fp16 vBlk[16 * kHeadD];
                for (int b = 0; b < 2; ++b) {
                    for (int h = 0; h < kHeads; ++h) {
                        const int bh = b * kHeads + h;
                        const uint8_t *plane = attHost + size_t(capacity - TC) * aNb[1] + planeOffset(slIdx, b, h);
                        __fp16 *dstK = pAttK[slot] + kvBase + size_t(bh) * kMaxKv * kHeadD;
                        __fp16 *dstV = pAttV[slot] + kvBase + size_t(bh) * kMaxKv * kHeadD;
                        for (int64_t tc0 = 0; tc0 < TC; tc0 += 16) {
                            const int64_t cnt = std::min<int64_t>(16, TC - tc0);
                            for (int64_t i = 0; i < cnt; ++i) {
                                if (tc0 + i + 4 < TC) __builtin_prefetch(plane + size_t(tc0 + i + 4) * aNb[1], 0, 0);
                                const float *src = reinterpret_cast<const float *>(plane + size_t(tc0 + i) * aNb[1]);
                                cvtF32ToF16(src,      kBlk + size_t(i) * kHeadD, kHeadD);
                                cvtF32ToF16(src + 64, vBlk + size_t(i) * kHeadD, kHeadD);
                            }
                            kirin_npu::memcpyNtArm64(dstK + size_t(tc0) * kHeadD, kBlk, size_t(cnt) * kHeadD * sizeof(__fp16));
                            kirin_npu::memcpyNtArm64(dstV + size_t(tc0) * kHeadD, vBlk, size_t(cnt) * kHeadD * sizeof(__fp16));
                        }
                    }
                    alignas(64) __fp16 c1Tmp[2 * kH], c2Tmp[2 * kH];
                    __fp16 *dstC1 = pCnn[slot] + size_t(loc) * 4096u + size_t(b) * 1024u;
                    __fp16 *dstC2 = dstC1 + 2048u;
                    for (int f = 0; f < 2; ++f) {
                        const float *row = reinterpret_cast<const float *>(
                            cnnHost + size_t(f) * cNb[1] + size_t(slIdx) * cNb[2] + size_t(b) * cNb[3]);
                        cvtF32ToF16(row,      c1Tmp + size_t(f) * kH, kH);
                        cvtF32ToF16(row + kH, c2Tmp + size_t(f) * kH, kH);
                    }
                    kirin_npu::memcpyNtArm64(dstC1, c1Tmp, 2u * kH * sizeof(__fp16));
                    kirin_npu::memcpyNtArm64(dstC2, c2Tmp, 2u * kH * sizeof(__fp16));
                }
#if defined(__aarch64__)
                asm volatile("dsb sy" ::: "memory");
#endif
            });
        };

        auto extractBlock = [&](int slot, int step, int blk) {
            if (useShadow) {
                const int64_t copyT = std::min<int64_t>(T, keepHist);
                const int64_t moveCnt = std::max<int64_t>(0, std::min<int64_t>(histLen, keepHist - copyT));
                const size_t tBytes = size_t(copyT) * kHeadD * sizeof(__fp16);
                const size_t mBytes = size_t(moveCnt) * kHeadD * sizeof(__fp16);
                pool.run(kLocLayers, 1, [&](int loc, int) {
                    const int64_t layer = int64_t(blk * kLocLayers + loc);
                    const size_t slIdx = size_t(step) * kDepth + size_t(layer);
                    const size_t kvBase = size_t(loc) * 16u * kMaxKv * kHeadD;
                    for (int bh = 0; bh < 16; ++bh) {
                        const size_t pid = slIdx * 16u + size_t(bh);
                        __fp16 *hk = shHistK.data() + pid * size_t(keepHist) * kHeadD;
                        __fp16 *hv = shHistV.data() + pid * size_t(keepHist) * kHeadD;
                        if (mBytes > 0) {
                            memmove(hk + size_t(copyT) * kHeadD, hk, mBytes);
                            memmove(hv + size_t(copyT) * kHeadD, hv, mBytes);
                        }
                        const __fp16 *newK = pAttK[slot] + kvBase + size_t(bh) * kMaxKv * kHeadD + size_t(TC) * kHeadD;
                        const __fp16 *newV = pAttV[slot] + kvBase + size_t(bh) * kMaxKv * kHeadD + size_t(TC) * kHeadD;
                        memcpy(hk, newK, tBytes);
                        memcpy(hv, newV, tBytes);
                    }
                    memcpy(shCnn.data() + slIdx * 4096u, pCnn[slot] + size_t(loc) * 4096u, 4096u * sizeof(__fp16));
                });
                return;
            }
            pool.run(kLocLayers, 1, [&](int loc, int) {
                const int64_t layer = int64_t(blk * kLocLayers + loc);
                const int64_t slIdx = int64_t(step) * kDepth + layer;
                const size_t kvBase = size_t(loc) * 16u * kMaxKv * kHeadD;
                alignas(64) __fp16 kNew[kMaxT * kHeadD];
                alignas(64) __fp16 vNew[kMaxT * kHeadD];
                const size_t tBytes = size_t(T) * kHeadD * sizeof(__fp16);
                for (int b = 0; b < 2; ++b) {
                    for (int h = 0; h < kHeads; ++h) {
                        const int bh = b * kHeads + h;
                        uint8_t *plane = attHost + planeOffset(slIdx, b, h);
                        const __fp16 *newK = pAttK[slot] + kvBase + size_t(bh) * kMaxKv * kHeadD + size_t(TC) * kHeadD;
                        const __fp16 *newV = pAttV[slot] + kvBase + size_t(bh) * kMaxKv * kHeadD + size_t(TC) * kHeadD;
                        memcpy(kNew, newK, tBytes);
                        memcpy(vNew, newV, tBytes);
                        int64_t dstStart = 0;
                        if (directEvict) {
                            if (keepHist > T) {
                                memmove(plane + size_t(T) * aNb[1], plane, size_t(keepHist - T) * aNb[1]);
                            }
                            dstStart = 0;
                        } else if (TC + T <= capacity) {
                            dstStart = baseOff;
                        } else {
                            const int64_t srcHistStart = capacity - TC;
                            const int64_t moveCnt = std::max<int64_t>(0, std::min<int64_t>(TC - promptFrames, keepHist - T));
                            if (moveCnt > 0 && srcHistStart != T) {
                                memmove(plane + size_t(T) * aNb[1], plane + size_t(srcHistStart) * aNb[1], size_t(moveCnt) * aNb[1]);
                            }
                            dstStart = 0;
                        }
                        for (int64_t t = 0; t < T; ++t) {
                            float *dst = reinterpret_cast<float *>(plane + size_t(dstStart + t) * aNb[1]);
                            cvtF16ToF32(kNew + size_t(t) * kHeadD, dst,      kHeadD);
                            cvtF16ToF32(vNew + size_t(t) * kHeadD, dst + 64, kHeadD);
                        }
                    }
                    alignas(64) __fp16 c1Tmp[2 * kH], c2Tmp[2 * kH];
                    const __fp16 *srcC1 = pCnn[slot] + size_t(loc) * 4096u + size_t(b) * 1024u;
                    const __fp16 *srcC2 = srcC1 + 2048u;
                    memcpy(c1Tmp, srcC1, 2u * kH * sizeof(__fp16));
                    memcpy(c2Tmp, srcC2, 2u * kH * sizeof(__fp16));
                    for (int f = 0; f < 2; ++f) {
                        float *row = reinterpret_cast<float *>(
                            cnnHost + size_t(f) * cNb[1] + size_t(slIdx) * cNb[2] + size_t(b) * cNb[3]);
                        cvtF16ToF32(c1Tmp + size_t(f) * kH, row,      kH);
                        cvtF16ToF32(c2Tmp + size_t(f) * kH, row + kH, kH);
                    }
                }
            });
        };

        std::vector<float> hIn0(static_cast<size_t>(T * kH), 0.f), hIn1(static_cast<size_t>(T * kH), 0.f);
        std::vector<float> hOut(static_cast<size_t>(2 * T * kH), 0.f), dphi0(static_cast<size_t>(T * kMelC), 0.f), dphi1(static_cast<size_t>(T * kMelC), 0.f);

        for (int step = 0; step < steps; ++step) {
            const float dt = tSpan[size_t(step + 1)] - tSpan[size_t(step)];

            // 1) in_proj + stage block 0 into slot 0
            double tIo0 = now();
            for (int64_t t = 0; t < T; ++t) {
                alignas(64) float xr[kMelC];
                for (int c = 0; c < kMelC; ++c) xr[c] = xBct[size_t(c) * T + t];
                float *y1 = hIn1.data() + size_t(t) * kH;
                float *y0 = hIn0.data() + size_t(t) * kH;
                const float *bc = baseCond.data() + size_t(t) * kH;
                for (int n = 0; n < kH; ++n) {
                    const float *wr = inProjW.data() + size_t(n) * kInCatC;
                    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
                    for (int k = 0; k < kMelC; k += 8) {
                        a0 = vfmaq_f32(a0, vld1q_f32(xr + k),     vld1q_f32(wr + k));
                        a1 = vfmaq_f32(a1, vld1q_f32(xr + k + 4), vld1q_f32(wr + k + 4));
                    }
                    float v = vaddvq_f32(vaddq_f32(a0, a1)) + inProjB[n];
                    y1[n] = v;
                    y0[n] = v + bc[n];
                }
            }
            cvtF32ToF16(hIn0.data(), pXIn,             int(T * kH));
            cvtF32ToF16(hIn1.data(), pXIn + 64u * kH,  int(T * kH));
            stageBlock(0, step, 0);
            ioSum += now() - tIo0;

            // 2) Ping-Pong Async 4 x O55DitBlock4x: overlap extract(blk-1) + stage(blk+1) 100% behind NPU(blk)!
            for (int blk = 0; blk < kBlocks; ++blk) {
                const int curS = blk & 1;
                const int nxtS = curS ^ 1;
                submitBlockAsync(curS, blk);
                ++launches;
                if (blk > 0) extractBlock(nxtS, step, blk - 1);
                if (blk + 1 < kBlocks) stageBlock(nxtS, step, blk + 1);
                if (!waitBlockAsync(npuSum)) {
                    shHistLen = -1;
                    return false;
                }
                if (blk + 1 < kBlocks) {
                    memcpy(pXIn,            pXOut,            size_t(T * kH) * sizeof(__fp16));
                    memcpy(pXIn + 64u * kH, pXOut + 64u * kH, size_t(T * kH) * sizeof(__fp16));
                }
            }
            double tW3 = now();
            extractBlock((kBlocks - 1) & 1, step, kBlocks - 1);
            ioSum += now() - tW3;

            // 3) Final layer: LN(1e-6) + adaLN(finShift, finScale) + linear(512 -> 80) + CFG Euler update!
            double tF0 = now();
            cvtF16ToF32(pXOut,            hOut.data(),                 int(T * kH));
            cvtF16ToF32(pXOut + 64u * kH, hOut.data() + size_t(T) * kH, int(T * kH));
            const float *fSh = preFinShift[size_t(step)].data();
            const float *fSc = preFinScale[size_t(step)].data();
            for (int b = 0; b < 2; ++b) {
                float *dp = (b == 0) ? dphi0.data() : dphi1.data();
                for (int64_t t = 0; t < T; ++t) {
                    float *row = hOut.data() + size_t(b * T + t) * kH;
                    float32x4_t vs0 = vdupq_n_f32(0), vs1 = vs0, vs20 = vs0, vs21 = vs0;
                    for (int i = 0; i < kH; i += 8) {
                        float32x4_t v0 = vld1q_f32(row + i), v1 = vld1q_f32(row + i + 4);
                        vs0 = vaddq_f32(vs0, v0); vs1 = vaddq_f32(vs1, v1);
                        vs20 = vfmaq_f32(vs20, v0, v0); vs21 = vfmaq_f32(vs21, v1, v1);
                    }
                    float mean = vaddvq_f32(vaddq_f32(vs0, vs1)) * (1.0f / float(kH));
                    float var = std::max(0.f, vaddvq_f32(vaddq_f32(vs20, vs21)) * (1.0f / float(kH)) - mean * mean);
                    float inv = 1.0f / std::sqrt(var + 1e-6f);
                    float32x4_t vm = vdupq_n_f32(mean), vi = vdupq_n_f32(inv), vone = vdupq_n_f32(1.0f);
                    for (int i = 0; i < kH; i += 4) {
                        float32x4_t v = vmulq_f32(vsubq_f32(vld1q_f32(row + i), vm), vi);
                        v = vfmaq_f32(vld1q_f32(fSh + i), v, vaddq_f32(vone, vld1q_f32(fSc + i)));
                        vst1q_f32(row + i, v);
                    }
                    linearF32(row, finLinW.data(), finLinB.data(), dp + size_t(t) * kMelC, 1, kH, kMelC);
                }
            }
            const float cMain = 1.0f + cfgRate;
            for (int64_t t = 0; t < T; ++t) {
                for (int c = 0; c < kMelC; ++c) {
                    float dm = dphi0[size_t(t) * kMelC + c];
                    float dc = dphi1[size_t(t) * kMelC + c];
                    xBct[size_t(c) * T + t] += dt * (cMain * dm - cfgRate * dc);
                }
            }
            ioSum += now() - tF0;
        }

        for (float v : xBct) {
            if (!std::isfinite(v)) {
                fprintf(stderr, "[DitBlock4x] non-finite mel T=%lld TC=%lld hist=%lld shadow=%d\n",
                        (long long)T, (long long)TC, (long long)histLen, useShadow ? 1 : 0);
                shHistLen = -1;
                return false;
            }
        }
        if (useShadow) shHistLen = int(std::min<int64_t>(keepHist, histLen + T));
        melBctOut = std::move(xBct);
        lastNpuMs += npuSum;
        lastIoMs += ioSum;
        lastTotalMs += now() - tAll0;
        return true;
    }
};

} // namespace o55
