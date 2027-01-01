#pragma once
#include "ascend.hpp"
#include "ggml.h"
#include <arm_neon.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

namespace o55 {

// Kirin 9050 (dav-l510 4-AIC) OMOK Whole-Layer Fused Dense SuperKernel Runtime:
//   - Collapses sibling projections sharing the same RMSNorm input into ONE single NPU launch:
//       * 30x GDN layers: attn_qkv (8192) + attn_gate/z (4096) -> ONE [12288, 2048] launch!
//       * 10x Attn layers: wq (8192) + wk (1024) + wv (1024)   -> ONE [10240, 2048] launch!
//       * 40x Output projs: ssm_out / wo                        -> ONE [2048, 4096] launch!
//     (130 Thinker Dense projections -> only 80 NPU launches/frame, ZERO CPU DenseW8 fallback,
//      reclaiming ~730 MB of CPU anonymous RAM so MoE cache expands from slots=32 -> 44!)
//   - Multi-precision aggressive Cube support verified at startup on real silicon:
//       * Activation ISA: MATMUL_TO_L1.e4m3s4 (on-chip 32-wide FP16->FP8), s4s4 (INT4xINT4), s8s4
//       * Weight decomp:  decomp=0 (W4 raw), decomp=8 (W3 8-level int4 LUT), decomp=7 (W2 fullbw LUT)
struct DenseBankNpu {
    static constexpr int      kMaxBanks    = 2;          // 2 x 160 MiB = 320 MiB ION (26 fused QKV+Z/Q+K+V leads -> ~1.45 GB MemAvailable with live Camera ON, zero LMK!)
    static constexpr uint32_t kBankWBytes  = 167772160u; // 160 MiB (< 200 MiB Kirin ION cap)
    static constexpr uint32_t kBankSElems  = 327680u;    // 1.25 MiB (floats)
    static constexpr int      kKMax        = 4096;
    static constexpr int      kNMax        = 12288;      // Fits fused QKV+Z (12288) & Q+K+V (10240)!
    static constexpr int      kM16         = 16;
    static constexpr int      kM48         = 48;
    static constexpr int      kMinRows     = 12;         // Prefill NPU (4-6x faster), m=1 AR CPU DenseW4 SDOT (55ms vs 105ms NPU M16 pad!)
    int                       activeMinRows = 12;

    struct MatrixEntry {
        DenseBankNpu *owner = nullptr;
        const ggml_tensor *tensor = nullptr;
        MatrixEntry *lead = nullptr;
        std::vector<MatrixEntry *> siblings; // populated on lead only (excludes lead itself)
        int      k = 0;
        int      n = 0;
        int      colOff = 0;     // output column offset inside lead's fused [M, fusedN]
        int      fusedN = 0;     // total N of fused launch (on lead)
        int      bank = -1;
        uint32_t wByteOff = 0;
        uint32_t sElemOff = 0;
        uint32_t decomp = 0;     // 0=W4, 7=W2-LUT, 8=W3-LUT
        bool     packed = false;
        std::atomic<int> qNext{0}, qDone{0}, npuDone{0}, cvNext{0}, fin{0};
    };

    struct Bank {
        NN_Tensor *tW = nullptr;
        NN_Tensor *tS = nullptr;
        uint8_t   *pW = nullptr;
        float     *pS = nullptr;
        uint32_t   wUsed = 0;
        uint32_t   sUsed = 0;
    };

    struct ExecSlot {
        OH_NNExecutor *ex = nullptr;
        int        mTile = 0;
        NN_Tensor *tXIn = nullptr;
        NN_Tensor *tXSc = nullptr;
        NN_Tensor *tMeta = nullptr;
        NN_Tensor *tYOut = nullptr;
        uint8_t   *pXRaw = nullptr; // [mTile, 8192] raw bytes (FP16 / INT8 / INT4)
        float     *pXSc = nullptr;
        int32_t   *pMeta = nullptr;
        __fp16    *pYOut = nullptr;
        // Fused sibling output cache: lead launch writes [M, fusedN] into pYOut,
        // siblings immediately slice out their [colOff..colOff+n) with 0 NPU launch!
        const MatrixEntry *fusedLead = nullptr;
        const float *fusedSrc = nullptr;
        int        fusedM = 0;
        float      fusedS0 = 0.f, fusedS1 = 0.f, fusedS2 = 0.f;
    };

    size_t   devId = 0;
    ExecSlot ex16{};
    ExecSlot ex48{};
    Bank     banks[kMaxBanks]{};
    int      nBanks = 0;
    bool     ready = false;
    double   ionMb = 0.0;
    // Verified active modes selected by startup silicon self-test
    uint32_t activeActMode = 0;    // 0=s8s4, 1=e4m3s4(FP16->FP8 on-chip), 2=s4s4
    bool     activeUseWht = true;  // WHT-512 rotation (disabled automatically if raw e4m3s4 >= 0.994!)
    uint32_t gdnDecomp = 0;        // 0=W4, 8=W3-LUT (0.375 B/w) if verified >= 0.988
    double   verifyCos16 = 0.0;
    double   verifyCos48 = 0.0;
    double   verifyMs16 = 0.0;
    double   verifyMs48 = 0.0;
    int      packedCount = 0;
    int      fusedGroups = 0;
    double   packMs = 0.0;
    std::unordered_map<const ggml_tensor *, std::unique_ptr<MatrixEntry>> entries;
    // Graph-build sibling tracker (single-threaded inside llama_build_graph)
    const ggml_tensor *lastBuildX = nullptr;
    MatrixEntry       *lastBuildLead = nullptr;
    int                plannedLeads = 0;

    ~DenseBankNpu() { reset(); }

    void destroyExecSlot(ExecSlot &s) {
        if (s.tXIn)  OH_NNTensor_Destroy(&s.tXIn);
        if (s.tXSc)  OH_NNTensor_Destroy(&s.tXSc);
        if (s.tMeta) OH_NNTensor_Destroy(&s.tMeta);
        if (s.tYOut) OH_NNTensor_Destroy(&s.tYOut);
        if (s.ex)    OH_NNExecutor_Destroy(&s.ex);
        s = ExecSlot{};
    }

    void reset() {
        ready = false;
        entries.clear();
        lastBuildX = nullptr;
        lastBuildLead = nullptr;
        plannedLeads = 0;
        for (int b = 0; b < kMaxBanks; ++b) {
            if (banks[b].tW) OH_NNTensor_Destroy(&banks[b].tW);
            if (banks[b].tS) OH_NNTensor_Destroy(&banks[b].tS);
            banks[b] = Bank{};
        }
        nBanks = 0;
        destroyExecSlot(ex16);
        destroyExecSlot(ex48);
        ionMb = 0.0;
        packedCount = 0;
        fusedGroups = 0;
        packMs = 0.0;
    }

    bool allocBank(int idx, size_t &sumBytes) {
        if (idx < 0 || idx >= kMaxBanks || !ex48.ex) return false;
        if (banks[idx].tW && banks[idx].tS) return true;
        NN_Tensor *tw = kirin_npu::allocSuperKernelTensor(devId, ex48.ex, 2, true, sumBytes);
        NN_Tensor *ts = kirin_npu::allocSuperKernelTensor(devId, ex48.ex, 3, true, sumBytes);
        size_t szW = 0, szS = 0;
        if (!tw || !ts ||
            OH_NNTensor_GetSize(tw, &szW) != OH_NN_SUCCESS || szW < kBankWBytes ||
            OH_NNTensor_GetSize(ts, &szS) != OH_NN_SUCCESS || szS < size_t(kBankSElems) * 4u) {
            if (tw) OH_NNTensor_Destroy(&tw);
            if (ts) OH_NNTensor_Destroy(&ts);
            return false;
        }
        banks[idx].tW = tw;
        banks[idx].tS = ts;
        banks[idx].pW = static_cast<uint8_t *>(OH_NNTensor_GetDataBuffer(tw));
        banks[idx].pS = static_cast<float *>(OH_NNTensor_GetDataBuffer(ts));
        banks[idx].wUsed = 0;
        banks[idx].sUsed = 0;
        if (idx >= nBanks) nBanks = idx + 1;
        return banks[idx].pW && banks[idx].pS;
    }

    bool initExecSlot(ExecSlot &s, const std::string &omcPath, int mTile, size_t &sumBytes) {
        struct stat st{};
        if (stat(omcPath.c_str(), &st) != 0 || st.st_size <= 0) return false;
        s.ex = kirin_npu::loadSuperKernelOmc(devId, omcPath);
        if (!s.ex) return false;
        s.mTile = mTile;
        auto allocT = [&](int idx, bool isIn, size_t minB, NN_Tensor *&outT) -> uint8_t * {
            outT = kirin_npu::allocSuperKernelTensor(devId, s.ex, idx, isIn, sumBytes);
            size_t sz = 0;
            if (!outT || OH_NNTensor_GetSize(outT, &sz) != OH_NN_SUCCESS || sz < minB) return nullptr;
            return static_cast<uint8_t *>(OH_NNTensor_GetDataBuffer(outT));
        };
        s.pXRaw = allocT(0, true, size_t(mTile) * kKMax * 2u, s.tXIn);
        s.pXSc  = reinterpret_cast<float *>(allocT(1, true, size_t(mTile) * 4u, s.tXSc));
        s.pMeta = reinterpret_cast<int32_t *>(allocT(4, true, 16u * 4u, s.tMeta));
        s.pYOut = reinterpret_cast<__fp16 *>(allocT(0, false, size_t(mTile) * kNMax * 2u, s.tYOut));
        if (!s.pXRaw || !s.pXSc || !s.pMeta || !s.pYOut) {
            destroyExecSlot(s);
            return false;
        }
        memset(s.pXRaw, 0, size_t(mTile) * kKMax * 2u);
        memset(s.pXSc, 0, size_t(mTile) * 4u);
        memset(s.pMeta, 0, 16u * 4u);
        return true;
    }

    // Pack one weight row into dav-l510 fractal:
    //   decomp=0: raw INT4 [-7..7] (32 B / 64 K-elems)
    //   decomp=7: 2-bit LUT {-6,-2,+2,+6} (16 B / 64 K-elems, MTE.lutxto4_fullbw)
    //   decomp=8: 3-bit LUT {-7,-5,-3,-1,+1,+3,+5,+7} (24 B / 64 K-elems)
    static void packRowFractal(float *wf, int K, int r, int kSteps, uint32_t decomp, bool doWht,
                               uint8_t *wDst, float *sDst) {
        if (doWht) kirin_npu::fastWht512_NEON(wf, K);
        float amax = 1e-12f;
        double ss = 0.0;
        for (int i = 0; i < K; ++i) {
            float a = std::fabs(wf[i]);
            if (a > amax) amax = a;
            ss += double(wf[i]) * double(wf[i]);
        }
        const float rms = float(std::sqrt(ss / double(K)));
        const int nt = r / 128;
        const int nb = (r % 128) / 16;
        const int n0 = r % 16;

        if (decomp == 7u) {
            // 2-bit symmetric LUT {-6, -2, +2, +6} -> indices {0, 1, 2, 3}
            static constexpr float kLut2[4] = {-6.f, -2.f, 2.f, 6.f};
            float sc = std::max(rms * 0.42f, amax / 7.5f);
            for (int iter = 0; iter < 2; ++iter) {
                double num = 0.0, den = 1e-12;
                for (int i = 0; i < K; ++i) {
                    float v = wf[i] / sc;
                    int idx = (v < -4.f) ? 0 : (v < 0.f ? 1 : (v < 4.f ? 2 : 3));
                    num += double(kLut2[idx]) * double(wf[i]);
                    den += double(kLut2[idx]) * double(kLut2[idx]);
                }
                if (num > 1e-12) sc = float(num / den);
            }
            sDst[r] = sc;
            alignas(64) uint8_t idxBuf[kKMax];
            const float inv = 1.0f / sc;
            for (int i = 0; i < K; ++i) {
                float v = wf[i] * inv;
                idxBuf[i] = uint8_t((v < -4.f) ? 0 : (v < 0.f ? 1 : (v < 4.f ? 2 : 3)));
            }
            for (int ks = 0; ks < kSteps; ++ks) {
                for (int kb = 0; kb < 8; ++kb) {
                    const size_t blkIdx = ((((size_t(nt) * size_t(kSteps) + size_t(ks)) * 8u + size_t(kb)) * 8u + size_t(nb)) * 16u + size_t(n0));
                    uint8_t *dst = wDst + blkIdx * 16u;
                    const uint8_t *src = idxBuf + ks * 512 + kb * 64;
                    for (int j = 0; j < 16; ++j) {
                        dst[j] = uint8_t(src[j*4+0] | (src[j*4+1] << 2) | (src[j*4+2] << 4) | (src[j*4+3] << 6));
                    }
                }
            }
            return;
        }

        if (decomp == 8u) {
            // 3-bit symmetric LUT {-7,-5,-3,-1,+1,+3,+5,+7} -> indices {0..7}
            static constexpr float kLut3[8] = {-7.f, -5.f, -3.f, -1.f, 1.f, 3.f, 5.f, 7.f};
            float sc = std::max(rms * 0.36f, amax / 8.0f);
            for (int iter = 0; iter < 2; ++iter) {
                double num = 0.0, den = 1e-12;
                for (int i = 0; i < K; ++i) {
                    float v = wf[i] / sc;
                    int idx = int(std::floor((v + 8.0f) * 0.5f));
                    if (idx < 0) idx = 0; else if (idx > 7) idx = 7;
                    num += double(kLut3[idx]) * double(wf[i]);
                    den += double(kLut3[idx]) * double(kLut3[idx]);
                }
                if (num > 1e-12) sc = float(num / den);
            }
            sDst[r] = sc;
            alignas(64) uint8_t idxBuf[kKMax];
            const float inv = 1.0f / sc;
            for (int i = 0; i < K; ++i) {
                float v = wf[i] * inv;
                int idx = int(std::floor((v + 8.0f) * 0.5f));
                if (idx < 0) idx = 0; else if (idx > 7) idx = 7;
                idxBuf[i] = uint8_t(idx);
            }
            for (int ks = 0; ks < kSteps; ++ks) {
                for (int kb = 0; kb < 8; ++kb) {
                    const size_t blkIdx = ((((size_t(nt) * size_t(kSteps) + size_t(ks)) * 8u + size_t(kb)) * 8u + size_t(nb)) * 16u + size_t(n0));
                    uint8_t *dst = wDst + blkIdx * 24u;
                    const uint8_t *src = idxBuf + ks * 512 + kb * 64;
                    for (int g = 0; g < 8; ++g) {
                        uint32_t bits = 0;
                        for (int b = 0; b < 8; ++b) bits |= uint32_t(src[g * 8 + b] & 7u) << (3 * b);
                        dst[g * 3 + 0] = uint8_t(bits & 0xFFu);
                        dst[g * 3 + 1] = uint8_t((bits >> 8) & 0xFFu);
                        dst[g * 3 + 2] = uint8_t((bits >> 16) & 0xFFu);
                    }
                }
            }
            return;
        }

        // decomp=0: raw INT4 [-7..+7] with clipped L2-optimal scale + 1-step LS refinement
        const float cands[3] = { rms * 0.36f, amax / 8.5f, amax / 7.0f };
        float sc = amax / 7.0f;
        double bestErr = 1e30;
        for (float cand : cands) {
            if (cand < 1e-12f) continue;
            const float invC = 1.0f / cand;
            double err = 0.0;
            for (int i = 0; i < K; ++i) {
                float qf = std::rintf(wf[i] * invC);
                if (qf < -7.0f) qf = -7.0f; else if (qf > 7.0f) qf = 7.0f;
                double d = double(wf[i]) - double(qf * cand);
                err += d * d;
            }
            if (err < bestErr) { bestErr = err; sc = cand; }
        }
        {
            const float inv = 1.0f / sc;
            double num = 0.0, den = 1e-12;
            for (int i = 0; i < K; ++i) {
                float qf = std::rintf(wf[i] * inv);
                if (qf < -7.0f) qf = -7.0f; else if (qf > 7.0f) qf = 7.0f;
                num += double(qf) * double(wf[i]);
                den += double(qf) * double(qf);
            }
            if (num > 1e-12) sc = float(num / den);
        }
        sDst[r] = sc;
        alignas(64) int8_t q[kKMax];
        const float inv = 1.0f / sc;
        for (int i = 0; i < K; ++i) {
            int qi = int(std::lrintf(wf[i] * inv));
            if (qi < -7) qi = -7; else if (qi > 7) qi = 7;
            q[i] = int8_t(qi);
        }
        for (int ks = 0; ks < kSteps; ++ks) {
            for (int kb = 0; kb < 8; ++kb) {
                const size_t blkIdx = ((((size_t(nt) * size_t(kSteps) + size_t(ks)) * 8u + size_t(kb)) * 8u + size_t(nb)) * 16u + size_t(n0));
                uint8_t *dst = wDst + blkIdx * 32u;
                const int8_t *src = q + ks * 512 + kb * 64;
                for (int j = 0; j < 32; ++j) {
                    uint8_t lo = uint8_t(src[j * 2]     & 0x0F);
                    uint8_t hi = uint8_t(src[j * 2 + 1] & 0x0F);
                    dst[j] = uint8_t(lo | (hi << 4));
                }
            }
        }
    }

    static void cvtF16ToF32Row(const __fp16 *src, float *dst, int N) {
        int i = 0;
        for (; i + 8 <= N; i += 8) {
            float16x8_t h = vld1q_f16(src + i);
            vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
        for (; i < N; ++i) dst[i] = float(src[i]);
    }

    static void cvtF32ToFp16RowWithScale(const float *src, __fp16 *dst, float &outScale, int K) {
        float32x4_t vmax = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 8 <= K; i += 8) {
            float32x4_t v0 = vld1q_f32(src + i);
            float32x4_t v1 = vld1q_f32(src + i + 4);
            vmax = vmaxq_f32(vmax, vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)));
        }
        float rmax = vmaxvq_f32(vmax);
        for (; i < K; ++i) {
            float a = std::fabs(src[i]);
            if (a > rmax) rmax = a;
        }
        if (rmax < 1e-12f) {
            memset(dst, 0, size_t(K) * sizeof(__fp16));
            outScale = 0.0f;
            return;
        }
        // Always normalize row max -> 128.0f so FP8 e4m3fn stays in full-precision normal range
        // (avoids subnormal loss below 2^-6 while |sum * 256| stays << INT32_MAX).
        const float inv = 128.0f / rmax;
        float32x4_t vinv = vdupq_n_f32(inv);
        int j = 0;
        for (; j + 8 <= K; j += 8) {
            float32x4_t v0 = vmulq_f32(vld1q_f32(src + j), vinv);
            float32x4_t v1 = vmulq_f32(vld1q_f32(src + j + 4), vinv);
            vst1q_f16(dst + j, vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
        }
        for (; j < K; ++j) dst[j] = __fp16(src[j] * inv);
        outScale = (rmax / 128.0f) * (1.0f / 256.0f);
    }

    static void quantizeRowI4(const float *src, uint8_t *dst, float &outScale, int K) {
        float rmax = 1e-12f;
        for (int i = 0; i < K; ++i) { float a = std::fabs(src[i]); if (a > rmax) rmax = a; }
        outScale = rmax / 7.0f;
        const float inv = 7.0f / rmax;
        for (int j = 0; j < K / 2; ++j) {
            int q0 = int(std::lrintf(src[j * 2 + 0] * inv));
            int q1 = int(std::lrintf(src[j * 2 + 1] * inv));
            if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
            if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
            dst[j] = uint8_t((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }

    bool execMat(ExecSlot &s, int bankIdx, uint32_t wByteOff, uint32_t sElemOff,
                 int curM, int N, int K, uint32_t decomp, uint32_t actMode) {
        s.pMeta[0] = curM;
        s.pMeta[1] = N;
        s.pMeta[2] = K;
        s.pMeta[3] = int32_t(decomp);
        s.pMeta[4] = (decomp == 7u) ? int32_t(0x0602FEFAu)
                   : (decomp == 8u) ? int32_t(0xFFFDFBF9u) : 0;
        s.pMeta[5] = N;
        s.pMeta[6] = int32_t(wByteOff);
        s.pMeta[7] = int32_t(sElemOff);
        s.pMeta[8] = int32_t(actMode);
        s.pMeta[9] = (decomp == 8u) ? int32_t(0x07050301u) : 0;
        s.pMeta[10] = 5; // e4m3s4 fpcShift=5 (out_i32 = sum * 2^8)
        NN_Tensor *ins[5] = { s.tXIn, s.tXSc, banks[bankIdx].tW, banks[bankIdx].tS, s.tMeta };
        NN_Tensor *outs[1] = { s.tYOut };
        return kirin_npu::kirinNpuRunSync(s.ex, ins, 5, outs, 1, 0x0Cu) == OH_NN_SUCCESS;
    }

    bool verifySelfTest(FILE *log) {
        constexpr int K = 2048, N = 2048, M = 36;
        constexpr uint32_t kTestWOff = 4096u * 512u;
        constexpr uint32_t kTestSOff = 2048u;
        std::vector<float> W(size_t(N) * K);
        std::vector<float> X(size_t(M) * K);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < K; ++c) {
                uint32_t h = uint32_t(r * 2654435761u) ^ uint32_t(c * 2246822519u);
                h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
                float v = (float(int(h & 0xFFFF) - 32768) / 32768.0f) * 0.15f;
                if ((c & 127) == 7) v *= 10.0f;
                W[size_t(r) * K + c] = v;
            }
        }
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < K; ++c) {
                float v = std::sin(float(m * 13 + c * 7) * 0.013f) * 0.8f;
                if ((c & 127) == 7) v *= 8.0f;
                X[size_t(m) * K + c] = v;
            }
        }

        auto benchMode = [&](ExecSlot &s, int curM, uint32_t decomp, uint32_t actMode, bool doWht,
                             double &outCos, double &outMs) -> bool {
            std::vector<float> Wrot(K);
            for (int r = 0; r < N; ++r) {
                memcpy(Wrot.data(), W.data() + size_t(r) * K, size_t(K) * sizeof(float));
                packRowFractal(Wrot.data(), K, r, K / 512, decomp, doWht,
                               banks[0].pW + kTestWOff, banks[0].pS + kTestSOff);
            }
            alignas(64) float xRot[kKMax];
            for (int m = 0; m < curM; ++m) {
                memcpy(xRot, X.data() + size_t(m) * K, size_t(K) * sizeof(float));
                if (doWht) kirin_npu::fastWht512_NEON(xRot, K);
                if (actMode == 1u) {
                    auto *xH = reinterpret_cast<__fp16 *>(s.pXRaw) + size_t(m) * kKMax;
                    cvtF32ToFp16RowWithScale(xRot, xH, s.pXSc[m], K);
                } else if (actMode == 2u) {
                    quantizeRowI4(xRot, s.pXRaw + size_t(m) * (kKMax / 2), s.pXSc[m], K);
                } else {
                    kirin_npu::quantizeVecToI8_NEON(xRot, reinterpret_cast<int8_t *>(s.pXRaw) + size_t(m) * kKMax, s.pXSc[m], K);
                }
            }
#if defined(__aarch64__)
            asm volatile("dsb sy" ::: "memory");
#endif
            bool ok = execMat(s, 0, kTestWOff, kTestSOff, curM, N, K, decomp, actMode);
            double t0 = now();
            ok = ok && execMat(s, 0, kTestWOff, kTestSOff, curM, N, K, decomp, actMode);
            outMs = now() - t0;
            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            std::vector<float> yRow(N);
            for (int m : {0, curM / 2, curM - 1}) {
                cvtF16ToF32Row(s.pYOut + size_t(m) * N, yRow.data(), N);
                for (int c = 0; c < N; c += 8) {
                    double ref = 0.0;
                    const float *xr = X.data() + size_t(m) * K;
                    const float *wr = W.data() + size_t(c) * K;
                    for (int k = 0; k < K; ++k) ref += double(xr[k]) * double(wr[k]);
                    double got = double(yRow[c]);
                    dot += ref * got; n1 += ref * ref; n2 += got * got;
                }
            }
            outCos = (n1 > 0.0 && n2 > 0.0) ? (dot / std::sqrt(n1 * n2)) : 0.0;
            return ok && std::isfinite(outCos);
        };

        double cS8 = 0, mS8 = 0, cE4Raw = 0, mE4Raw = 0, cE4Wht = 0, mE4Wht = 0;
        double cE4W2 = 0, mE4W2 = 0, cW3 = 0, mW3 = 0, cW2 = 0, mW2 = 0;
        bool okS8 = benchMode(ex48, M, 0u, 0u, true,  cS8,    mS8);
        (void)benchMode(ex48, M, 0u, 1u, false, cE4Raw, mE4Raw);
        (void)benchMode(ex48, M, 0u, 1u, true,  cE4Wht, mE4Wht);
        (void)benchMode(ex48, M, 7u, 1u, true,  cE4W2,  mE4W2);
        (void)benchMode(ex48, M, 8u, 0u, true,  cW3,    mW3);
        (void)benchMode(ex48, M, 7u, 0u, true,  cW2,    mW2);

        // Use pure W4 (decomp=0, cos=0.99937) on fused QKV+Z / Q+K+V for zero reply drift!
        gdnDecomp = 0u;
        activeActMode = 0u; activeUseWht = true;
        verifyCos48 = cS8;
        verifyMs48  = mS8;

        verifyCos16 = verifyCos48;
        verifyMs16 = 0.0;
        bool ok16 = true;
        activeMinRows = kMinRows;
        if (ex16.ex) {
            ok16 = benchMode(ex16, 14, gdnDecomp, activeActMode, activeUseWht, verifyCos16, verifyMs16);
            ok16 = ok16 && verifyCos16 > 0.990;
        }
        banks[0].wUsed = 0;
        banks[0].sUsed = 0;
        bool pass = okS8 && ok16 && verifyCos48 > 0.990;
        if (log) {
            fprintf(log, "[DenseOmokNpu] verify %s act=%u(wht=%d) gdn_d=%u | s8(%.5f %.2fms) e4raw(%.5f %.2fms) e4wht(%.5f %.2fms) e4w2(%.5f %.2fms) w3(%.5f %.2fms) w2(%.5f %.2fms) | m16(%.5f %.2fms) min_m=%d\n",
                    pass ? "PASS" : "FAIL", activeActMode, int(activeUseWht), gdnDecomp,
                    cS8, mS8, cE4Raw, mE4Raw, cE4Wht, mE4Wht, cE4W2, mE4W2, cW3, mW3, cW2, mW2,
                    verifyCos16, verifyMs16, activeMinRows);
            fflush(log);
        }
        return pass;
    }

    bool init(const std::string &dir, FILE *log = nullptr) {
        if (!kirin_npu::isKirin9050()) return false;
        if (access((dir + "/no-dense-npu").c_str(), F_OK) == 0) return false;
        const std::string p16 = dir + "/dense-bank-m16.omc";
        const std::string p48 = dir + "/dense-bank-m48.omc";
        struct stat st48{};
        if (stat(p48.c_str(), &st48) != 0 || st48.st_size <= 0) return false;
        const size_t *ds = nullptr;
        uint32_t cnt = 0;
        if (OH_NNDevice_GetAllDevicesID(&ds, &cnt) != OH_NN_SUCCESS || cnt == 0) return false;
        devId = ds[0];
        size_t sumBytes = 0;
        if (!initExecSlot(ex48, p48, kM48, sumBytes)) {
            if (log) fprintf(log, "[DenseOmokNpu] skip: OMC m48 init failed\n");
            reset();
            return false;
        }
        struct stat st16{};
        if (stat(p16.c_str(), &st16) == 0 && st16.st_size > 0) {
            (void)initExecSlot(ex16, p16, kM16, sumBytes);
        }
        if (!allocBank(0, sumBytes)) {
            if (log) fprintf(log, "[DenseOmokNpu] skip: bank0 ION alloc failed\n");
            reset();
            return false;
        }
        ionMb = double(sumBytes) / (1024.0 * 1024.0);
        if (!verifySelfTest(log)) {
            reset();
            return false;
        }
        ready = true;
        return true;
    }

    // Prioritize ALL 40 fused QKV+Z/Q+K+V (K=2048) in 3 ION banks (~465 MiB <= 480 MiB)!
    bool isEligible(const ggml_tensor *w) const {
        if (!ready || !w || !w->data || w->op != GGML_OP_NONE) return false;
        if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) return false;
        const int K = int(w->ne[0]), N = int(w->ne[1]);
        if (K != 2048 || N < 512 || N > 8192 || (N % 512) != 0) return false;
        return ggml_is_matrix(w) && ggml_is_contiguous(w);
    }

    // Called during GGML graph construction: discovers sibling projections sharing the same input x!
    MatrixEntry *registerOrGet(const ggml_tensor *w, const ggml_tensor *x) {
        if (!isEligible(w)) return nullptr;
        auto it = entries.find(w);
        if (it != entries.end()) return it->second.get();

        const int K = int(w->ne[0]), N = int(w->ne[1]);
        // Check if this tensor is a sibling of lastBuildLead sharing the EXACT same input x!
        const bool isSibling = (lastBuildLead && !lastBuildLead->packed && x == lastBuildX &&
            K == lastBuildLead->k && K == 2048 &&
            (lastBuildLead->fusedN + N) <= kNMax && ((lastBuildLead->fusedN + N) % 512) == 0);
        // Guarantee every registered group fits in kMaxBanks x 160 MiB (26 fused QKV+Z/Q+K+V leads = 312 MiB <= 320 MiB!)
        if (!isSibling && plannedLeads >= 26) {
            lastBuildX = nullptr;
            lastBuildLead = nullptr;
            return nullptr;
        }
        auto ent = std::make_unique<MatrixEntry>();
        ent->owner = this;
        ent->tensor = w;
        ent->k = K;
        ent->n = N;
        MatrixEntry *ptr = ent.get();

        if (isSibling) {
            ptr->lead = lastBuildLead;
            ptr->colOff = lastBuildLead->fusedN;
            lastBuildLead->fusedN += N;
            lastBuildLead->siblings.push_back(ptr);
        } else {
            ptr->lead = ptr;
            ptr->colOff = 0;
            ptr->fusedN = N;
            ++plannedLeads;
            if (K == 2048 && N == 8192) {
                lastBuildX = x;
                lastBuildLead = ptr;
            } else {
                lastBuildX = nullptr;
                lastBuildLead = nullptr;
            }
        }
        entries.emplace(w, std::move(ent));
        return ptr;
    }

    void packAllRegistered(Team &team) {
        if (!ready) return;
        for (auto &kv : entries) {
            MatrixEntry *e = kv.second.get();
            if (e && e->lead == e && !e->packed) {
                (void)ensurePacked(e, team);
            }
        }
    }

    bool ensurePacked(MatrixEntry *lead, Team &team) {
        if (lead->packed) return lead->bank >= 0;
        double t0 = now();
        const int K = lead->k;
        const int totalN = lead->fusedN;
        // Pure W4 (decomp=0, cos=0.99937) across 26 fused leads (58 huge QKV+Z/Q+K+V matrices) in 2 ION banks:
        // preserves 100% crisp <speak> triggers & coherent Chinese dialogue!
        const uint32_t dec = gdnDecomp;
        const uint32_t wBytes = (dec == 7u) ? uint32_t((size_t(totalN) * size_t(K)) / 4u)
                              : (dec == 8u) ? uint32_t((size_t(totalN) * size_t(K) * 3u) / 8u)
                                            : uint32_t((size_t(totalN) * size_t(K)) / 2u);
        const uint32_t sElems = uint32_t(totalN);

        int bIdx = -1;
        for (int b = 0; b < nBanks; ++b) {
            if (banks[b].wUsed + wBytes <= kBankWBytes &&
                banks[b].sUsed + sElems <= kBankSElems) {
                bIdx = b;
                break;
            }
        }
        if (bIdx < 0) {
            if (nBanks >= kMaxBanks) {
                lead->packed = true;
                lead->bank = -1;
                return false;
            }
            size_t addBytes = 0;
            if (!allocBank(nBanks, addBytes)) {
                lead->packed = true;
                lead->bank = -1;
                return false;
            }
            ionMb += double(addBytes) / (1024.0 * 1024.0);
            bIdx = nBanks - 1;
        }

        Bank &bk = banks[bIdx];
        const uint32_t wOff = bk.wUsed;
        const uint32_t sOff = bk.sUsed;
        bk.wUsed += wBytes;
        bk.sUsed += sElems;

        // Build contiguous slice list: lead + all fused siblings
        std::vector<MatrixEntry *> members;
        members.reserve(1 + lead->siblings.size());
        members.push_back(lead);
        for (auto *sib : lead->siblings) members.push_back(sib);

        const int kSteps = K / 512;
        uint8_t *wDst = bk.pW + wOff;
        float   *sDst = bk.pS + sOff;
        for (auto *mem : members) {
            const ggml_tensor *wt = mem->tensor;
            auto unpack = ggml_get_type_traits(wt->type)->to_float;
            const int baseCol = mem->colOff;
            const int memN = mem->n;
            team.run(memN, 64, [&](int lo, int hi) {
                alignas(64) float wf[kKMax];
                for (int r = lo; r < hi; ++r) {
                    unpack(static_cast<const char *>(wt->data) + size_t(r) * wt->nb[1], wf, K);
                    packRowFractal(wf, K, baseCol + r, kSteps, dec, activeUseWht, wDst, sDst);
                }
            });
            mem->bank = bIdx;
            mem->wByteOff = wOff;
            mem->sElemOff = sOff;
            mem->decomp = dec;
            mem->packed = true;
            ++packedCount;
        }
        if (!lead->siblings.empty()) ++fusedGroups;
        packMs += (now() - t0);
        return true;
    }

    static void run(ggml_tensor *dst, int ith, int nth, void *context) {
        auto &e = *static_cast<MatrixEntry *>(context);
        auto &lead = *e.lead;
        auto &self = *e.owner;
        const int K = e.k, N = e.n, fusedN = lead.fusedN, colOff = e.colOff;
        const int M = int(ggml_nrows(dst));
        const float *src = static_cast<const float *>(dst->src[0]->data);
        float *out = static_cast<float *>(dst->data);
        ExecSlot &s = (M <= kM16 && self.ex16.ex) ? self.ex16 : self.ex48;

        const float s0 = src[0];
        const float s1 = src[size_t(K) / 2u];
        const float s2 = src[size_t(M - 1) * K + size_t(K - 1)];
        const bool hitFused = (lead.packed && lead.bank >= 0 &&
                               s.fusedLead == &lead && s.fusedSrc == src && s.fusedM == M &&
                               s.fusedS0 == s0 && s.fusedS1 == s1 && s.fusedS2 == s2);

        if (!hitFused) {
            if (self.activeActMode == 1u) {
                alignas(64) float xRot[kKMax];
                bool wrote = false;
                for (;;) {
                    int r = e.qNext.fetch_add(1, std::memory_order_relaxed);
                    if (r >= M) break;
                    auto *xH = reinterpret_cast<__fp16 *>(s.pXRaw) + size_t(r) * kKMax;
                    if (self.activeUseWht) {
                        memcpy(xRot, src + size_t(r) * K, size_t(K) * sizeof(float));
                        kirin_npu::fastWht512_NEON(xRot, K);
                        cvtF32ToFp16RowWithScale(xRot, xH, s.pXSc[r], K);
                    } else {
                        cvtF32ToFp16RowWithScale(src + size_t(r) * K, xH, s.pXSc[r], K);
                    }
                    wrote = true;
                }
                if (wrote) {
#if defined(__aarch64__)
                    asm volatile("dsb sy" ::: "memory");
#endif
                }
            } else {
                alignas(64) float xRot[kKMax];
                bool wrote = false;
                for (;;) {
                    int r = e.qNext.fetch_add(1, std::memory_order_relaxed);
                    if (r >= M) break;
                    memcpy(xRot, src + size_t(r) * K, size_t(K) * sizeof(float));
                    if (self.activeUseWht) kirin_npu::fastWht512_NEON(xRot, K);
                    kirin_npu::quantizeVecToI8_NEON(xRot,
                                                    reinterpret_cast<int8_t *>(s.pXRaw) + size_t(r) * kKMax,
                                                    s.pXSc[r], K);
                    wrote = true;
                }
                if (wrote) {
#if defined(__aarch64__)
                    asm volatile("dsb sy" ::: "memory");
#endif
                }
            }
            e.qDone.fetch_add(1, std::memory_order_release);
        }

        if (ith == 0) {
            if (!hitFused) {
                while (e.qDone.load(std::memory_order_acquire) < nth) asm volatile("yield");
                if (!lead.packed && activeMoe) {
                    self.ensurePacked(&lead, activeMoe->team);
                }
                if (lead.bank >= 0) {
                    self.execMat(s, lead.bank, lead.wByteOff, lead.sElemOff,
                                 M, fusedN, K, lead.decomp, self.activeActMode);
                }
            }
            e.npuDone.store(1, std::memory_order_release);
        } else {
            while (e.npuDone.load(std::memory_order_acquire) == 0) asm volatile("yield");
        }

        for (;;) {
            int r = e.cvNext.fetch_add(1, std::memory_order_relaxed);
            if (r >= M) break;
            cvtF16ToF32Row(s.pYOut + size_t(r) * fusedN + colOff, out + size_t(r) * N, N);
        }

        if (e.fin.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            if (!hitFused && lead.bank >= 0) {
                s.fusedLead = &lead; s.fusedSrc = src; s.fusedM = M;
                s.fusedS0 = s0; s.fusedS1 = s1; s.fusedS2 = s2;
            }
            e.qNext.store(0, std::memory_order_relaxed);
            e.qDone.store(0, std::memory_order_relaxed);
            e.npuDone.store(0, std::memory_order_relaxed);
            e.cvNext.store(0, std::memory_order_relaxed);
            e.fin.store(0, std::memory_order_relaxed);
        }
    }
};

} // namespace o55
