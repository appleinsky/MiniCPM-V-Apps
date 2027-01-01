#pragma once
#include "ascend.hpp"
#include "ggml.h"
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

namespace o55 {

// Single-launch fused CausalHiFT ResBlock & Upsample DirectConv1d NPU MegaKernel
// (Kirin 9035 dav-l311 / Kirin X90 dav-l300, FP16 Cube 16x16x8 -> FP32 L0C + FP32 Vector Snake).
// Replaces 252 CPU/GPU GGML nodes across 12 ResBlocks + 3 upsample convs with 15 coarse NPU launches,
// eliminating CPU big-core contention with Thinker/Talker and OpenCL CPU<->GPU ping-pong on X90.
struct HiftNpu {
    static constexpr size_t kBufCap     = 917504u;   // max T * C halfs (1.75 MB, covers ups.2 T<=7168 @ C=128!)
    static constexpr size_t kBufCap9050 = 786432u;   // Kirin 9050 o55_hift_conv_mega.omc xIn/yOut cap (1.5 MB)
    static constexpr size_t kWCap       = 4325376u;  // max 6 * 11 * 256 * 256 halfs (8.25 MB)
    static constexpr size_t kWCap9050   = 6291456u;  // Kirin 9050 o55_hift_conv_mega.omc wFp8 cap (6.0 MB)
    static constexpr size_t kWsCap      = 3670016u;  // 4 * kBufCap halfs (7.0 MB device scratch)
    static constexpr size_t kBiasCap    = 1536u;     // 6 * 256 floats
    static constexpr size_t kMetaCap    = 32u;       // 32 int32s

    OH_NNExecutor *ex = nullptr;
    NN_Tensor *in[6]{};
    NN_Tensor *out = nullptr;
    uint8_t *buf[7]{};
    bool ready = false;
    bool fp8Mega = false; // true on Kirin 9050 (4-AIC Cube FP8 o55_hift_conv_mega.omc)
    bool k16Major = true;
    bool bFracKContig = true;
    std::mutex mu;
    std::mutex waitMu;
    std::condition_variable waitCv;

    double execMs = 0.0, packMs = 0.0, xposeMs = 0.0;
    unsigned resBlocks = 0, directConvs = 0;

    struct PackedResBlock {
        std::vector<__fp16> w;
        std::vector<uint8_t> wFp8;
        std::vector<float> wParam; // 6 * 4 * C: [wRowD, bias, alpha, invAlpha]
        float maxInvAlpha = 1.0f;
        float b[6 * 256]{};
        float a[6 * 256]{};
        int C = 0, K = 0;
    };
    struct PackedConv {
        std::vector<__fp16> w;
        std::vector<uint8_t> wFp8;
        std::vector<float> wParam; // 2 * Cout: [wRowD, bias]
        float maxRowL1 = 1.0f, maxBias = 0.0f;
        float b[256]{};
        int Cin = 0, Cout = 0, K = 0;
    };
    struct ResJob {
        HiftNpu *npu = nullptr;
        const PackedResBlock *packed = nullptr;
        int C = 0, K = 0, T_in = 0, T_out = 0;
        int meta[32]{};
        float dynScale = 1.0f;
        std::atomic<int> scaleDone{0}, inDone{0}, runDone{0}, outDone{0};
    };
    struct ConvJob {
        HiftNpu *npu = nullptr;
        const PackedConv *packed = nullptr;
        int Cin = 0, Cout = 0, K = 0, T_in = 0, T_out = 0, pad = 0, dil = 1, tileOut = 0;
        float dynScale = 1.0f;
        std::atomic<int> scaleDone{0}, inDone{0}, runDone{0}, outDone{0};
    };

    struct ResKey {
        const void *w0;
        int T_in, T_out, extra;
        bool operator==(const ResKey &o) const {
            return w0 == o.w0 && T_in == o.T_in && T_out == o.T_out && extra == o.extra;
        }
    };
    struct ResKeyHash {
        size_t operator()(const ResKey &k) const {
            return std::hash<const void *>()(k.w0) ^ (size_t(k.T_in) * 1315423911u) ^
                   (size_t(k.T_out) * 2654435761u) ^ (size_t(k.extra) * 2246822519u);
        }
    };
    std::unordered_map<const void *, PackedResBlock> resCache;
    std::unordered_map<const void *, PackedConv> convCache;
    std::unordered_map<ResKey, std::unique_ptr<ResJob>, ResKeyHash> resJobs;
    std::unordered_map<ResKey, std::unique_ptr<ConvJob>, ResKeyHash> convJobs;

    ~HiftNpu() {
        for (auto &t : in) if (t) OH_NNTensor_Destroy(&t);
        if (out) OH_NNTensor_Destroy(&out);
        if (ex) OH_NNExecutor_Destroy(&ex);
    }

    void resetStats() {
        execMs = packMs = xposeMs = 0.0;
        resBlocks = directConvs = 0;
    }

    static void packConvWeight(
        __fp16 *dst, const float *src, int Cin, int Cout, int K, bool k16Maj, bool kContig)
    {
        const int nTiles = Cout / 64;
        const int kC64 = Cin / 64;
        for (int nt = 0; nt < nTiles; ++nt) {
            for (int tap = 0; tap < K; ++tap) {
                for (int ks = 0; ks < kC64; ++ks) {
                    const size_t blkBase = (size_t(nt * K + tap) * kC64 + ks) * 4096u;
                    for (int k16 = 0; k16 < 4; ++k16) {
                        for (int n16 = 0; n16 < 4; ++n16) {
                            const size_t fIdx = k16Maj ? size_t(k16 * 4 + n16) : size_t(n16 * 4 + k16);
                            __fp16 *fDst = dst + blkBase + fIdx * 256u;
                            const int cin0 = ks * 64 + k16 * 16;
                            const int cout0 = nt * 64 + n16 * 16;
                            if (kContig) {
                                for (int ni = 0; ni < 16; ++ni) {
                                    const float *wRow = src + (size_t(cout0 + ni) * Cin + cin0) * K + tap;
                                    __fp16 *dRow = fDst + ni * 16;
                                    for (int ki = 0; ki < 16; ++ki) {
                                        dRow[ki] = (__fp16)wRow[ki * K];
                                    }
                                }
                            } else {
                                for (int ki = 0; ki < 16; ++ki) {
                                    __fp16 *dRow = fDst + ki * 16;
                                    for (int ni = 0; ni < 16; ++ni) {
                                        dRow[ni] = (__fp16)src[(size_t(cout0 + ni) * Cin + (cin0 + ki)) * K + tap];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Cooperative NEON transpose + F32->FP16: src[C][T] (stride xStride) -> dst[T][C]
    static void transposeInF32ToF16(
        const float *src, size_t xStride, __fp16 *dst, int T, int C, int ith, int nth)
    {
        const int t0 = (T * ith) / nth;
        const int t1 = (T * (ith + 1)) / nth;
        int t = t0;
        for (; t + 4 <= t1; t += 4) {
            for (int c = 0; c < C; c += 4) {
                float32x4_t r0 = vld1q_f32(src + size_t(c + 0) * xStride + t);
                float32x4_t r1 = vld1q_f32(src + size_t(c + 1) * xStride + t);
                float32x4_t r2 = vld1q_f32(src + size_t(c + 2) * xStride + t);
                float32x4_t r3 = vld1q_f32(src + size_t(c + 3) * xStride + t);
                float32x4x2_t t01 = vtrnq_f32(r0, r1);
                float32x4x2_t t23 = vtrnq_f32(r2, r3);
                float32x4_t c0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
                float32x4_t c1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
                float32x4_t c2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
                float32x4_t c3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
                vst1_f16(dst + size_t(t + 0) * C + c, vcvt_f16_f32(c0));
                vst1_f16(dst + size_t(t + 1) * C + c, vcvt_f16_f32(c1));
                vst1_f16(dst + size_t(t + 2) * C + c, vcvt_f16_f32(c2));
                vst1_f16(dst + size_t(t + 3) * C + c, vcvt_f16_f32(c3));
            }
        }
        for (; t < t1; ++t) {
            __fp16 *dRow = dst + size_t(t) * C;
            for (int c = 0; c < C; ++c) dRow[c] = (__fp16)src[size_t(c) * xStride + t];
        }
    }

    // Cooperative NEON transpose + FP16->F32: src[T][C] -> dst[C][T] (stride yStride)
    static void transposeOutF16ToF32(
        const __fp16 *src, float *dst, size_t yStride, int T, int C, int ith, int nth)
    {
        const int c0 = ((C / 4) * ith) / nth * 4;
        const int c1 = ((C / 4) * (ith + 1)) / nth * 4;
        for (int c = c0; c < c1; c += 4) {
            int t = 0;
            for (; t + 4 <= T; t += 4) {
                float32x4_t r0 = vcvt_f32_f16(vld1_f16(src + size_t(t + 0) * C + c));
                float32x4_t r1 = vcvt_f32_f16(vld1_f16(src + size_t(t + 1) * C + c));
                float32x4_t r2 = vcvt_f32_f16(vld1_f16(src + size_t(t + 2) * C + c));
                float32x4_t r3 = vcvt_f32_f16(vld1_f16(src + size_t(t + 3) * C + c));
                float32x4x2_t t01 = vtrnq_f32(r0, r1);
                float32x4x2_t t23 = vtrnq_f32(r2, r3);
                vst1q_f32(dst + size_t(c + 0) * yStride + t, vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
                vst1q_f32(dst + size_t(c + 1) * yStride + t, vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])));
                vst1q_f32(dst + size_t(c + 2) * yStride + t, vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])));
                vst1q_f32(dst + size_t(c + 3) * yStride + t, vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])));
            }
            for (; t < T; ++t) {
                for (int ci = 0; ci < 4; ++ci) dst[size_t(c + ci) * yStride + t] = float(src[size_t(t) * C + c + ci]);
            }
        }
    }

    static inline uint8_t f32ToFp8E4M3(float x) {
        uint32_t u; memcpy(&u, &x, 4);
        uint8_t sign = uint8_t((u >> 24) & 0x80u);
        float ax = std::fabs(x);
        if (ax >= 448.0f) return uint8_t(sign | 0x7Eu);
        if (ax < 1.953125e-3f) {
            int m = int(std::lrintf(ax * 512.0f));
            return uint8_t(sign | std::clamp(m, 0, 7));
        }
        int e = int((u >> 23) & 0xFFu) - 127;
        int e4 = e + 7;
        if (e4 <= 0) {
            int m = int(std::lrintf(ax * 512.0f));
            return uint8_t(sign | std::clamp(m, 0, 7));
        }
        uint32_t mant = u & 0x7FFFFFu;
        int m3 = int((mant + (1u << 19)) >> 20);
        if (m3 >= 8) { m3 = 0; ++e4; }
        if (e4 >= 15) { e4 = 15; m3 = std::min(m3, 6); }
        return uint8_t(sign | ((e4 & 0xF) << 3) | (m3 & 0x7));
    }

    static float packConvWeightFp8(
        uint8_t *dstW, float *dstSc, const float *src, int Cin, int Cout, int K)
    {
        const int nNtiles = Cout / 64;
        const int kStepsC = Cin / 64;
        const int totalKS = K * kStepsC;
        std::vector<float> invSc(static_cast<size_t>(Cout));
        float maxRowL1 = 1.0f;
        for (int co = 0; co < Cout; ++co) {
            const float *row = src + size_t(co) * Cin * K;
            float amax = 1e-12f, rowL1 = 0.0f;
            const size_t nEl = size_t(Cin) * K;
            for (size_t i = 0; i < nEl; ++i) {
                float v = std::fabs(row[i]);
                rowL1 += v;
                if (v > amax) amax = v;
            }
            if (rowL1 > maxRowL1) maxRowL1 = rowL1;
            dstSc[co] = amax;
            invSc[co] = 1.0f / amax;
        }
        for (int nt = 0; nt < nNtiles; ++nt) {
            for (int k = 0; k < K; ++k) {
                for (int ks = 0; ks < kStepsC; ++ks) {
                    const int step = k * kStepsC + ks;
                    uint8_t *chk = dstW + (size_t(nt) * totalKS + step) * 4096u;
                    for (int kb = 0; kb < 2; ++kb) {
                        for (int nb = 0; nb < 4; ++nb) {
                            for (int n0 = 0; n0 < 16; ++n0) {
                                const int co = nt * 64 + nb * 16 + n0;
                                const float inv = invSc[co];
                                const float *wCo = src + size_t(co) * Cin * K;
                                uint8_t *out32 = chk + ((size_t(kb) * 4u + nb) * 16u + n0) * 32u;
                                for (int k0 = 0; k0 < 32; ++k0) {
                                    const int ci = ks * 64 + kb * 32 + k0;
                                    out32[k0] = f32ToFp8E4M3(wCo[size_t(ci) * K + k] * inv);
                                }
                            }
                        }
                    }
                }
            }
        }
        return maxRowL1;
    }

    static float maxAbsCT(const float *xCT, int C, int T, size_t xStride) {
        float am = 1e-12f;
        for (int c = 0; c < C; ++c) {
            const float *r = xCT + size_t(c) * xStride;
            int t = 0;
            float32x4_t vm0 = vdupq_n_f32(am), vm1 = vm0;
            for (; t + 8 <= T; t += 8) {
                vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(r + t)));
                vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(r + t + 4)));
            }
            am = vmaxvq_f32(vmaxq_f32(vm0, vm1));
            for (; t < T; ++t) { float v = std::fabs(r[t]); if (v > am) am = v; }
        }
        return am;
    }

    static void transposeInF32ToF16Scaled(
        const float *src, size_t xStride, __fp16 *dst, int T, int C, float invS, int ith, int nth)
    {
        const int t0 = (T * ith) / nth;
        const int t1 = (T * (ith + 1)) / nth;
        const float32x4_t vs = vdupq_n_f32(invS);
        int t = t0;
        for (; t + 4 <= t1; t += 4) {
            for (int c = 0; c < C; c += 4) {
                float32x4_t r0 = vmulq_f32(vld1q_f32(src + size_t(c + 0) * xStride + t), vs);
                float32x4_t r1 = vmulq_f32(vld1q_f32(src + size_t(c + 1) * xStride + t), vs);
                float32x4_t r2 = vmulq_f32(vld1q_f32(src + size_t(c + 2) * xStride + t), vs);
                float32x4_t r3 = vmulq_f32(vld1q_f32(src + size_t(c + 3) * xStride + t), vs);
                float32x4x2_t t01 = vtrnq_f32(r0, r1);
                float32x4x2_t t23 = vtrnq_f32(r2, r3);
                float32x4_t c0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
                float32x4_t c1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
                float32x4_t c2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
                float32x4_t c3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
                vst1_f16(dst + size_t(t + 0) * C + c, vcvt_f16_f32(c0));
                vst1_f16(dst + size_t(t + 1) * C + c, vcvt_f16_f32(c1));
                vst1_f16(dst + size_t(t + 2) * C + c, vcvt_f16_f32(c2));
                vst1_f16(dst + size_t(t + 3) * C + c, vcvt_f16_f32(c3));
            }
        }
        for (; t < t1; ++t) {
            __fp16 *dRow = dst + size_t(t) * C;
            for (int c = 0; c < C; ++c) dRow[c] = (__fp16)(src[size_t(c) * xStride + t] * invS);
        }
    }

    static void transposeOutF16ToF32Scaled(
        const __fp16 *src, float *dst, size_t yStride, int T, int C, float outS, int ith, int nth)
    {
        const int c0 = ((C / 4) * ith) / nth * 4;
        const int c1 = ((C / 4) * (ith + 1)) / nth * 4;
        const float32x4_t vs = vdupq_n_f32(outS);
        for (int c = c0; c < c1; c += 4) {
            int t = 0;
            for (; t + 4 <= T; t += 4) {
                float32x4_t r0 = vmulq_f32(vcvt_f32_f16(vld1_f16(src + size_t(t + 0) * C + c)), vs);
                float32x4_t r1 = vmulq_f32(vcvt_f32_f16(vld1_f16(src + size_t(t + 1) * C + c)), vs);
                float32x4_t r2 = vmulq_f32(vcvt_f32_f16(vld1_f16(src + size_t(t + 2) * C + c)), vs);
                float32x4_t r3 = vmulq_f32(vcvt_f32_f16(vld1_f16(src + size_t(t + 3) * C + c)), vs);
                float32x4x2_t t01 = vtrnq_f32(r0, r1);
                float32x4x2_t t23 = vtrnq_f32(r2, r3);
                vst1q_f32(dst + size_t(c + 0) * yStride + t, vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
                vst1q_f32(dst + size_t(c + 1) * yStride + t, vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])));
                vst1q_f32(dst + size_t(c + 2) * yStride + t, vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])));
                vst1q_f32(dst + size_t(c + 3) * yStride + t, vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])));
            }
            for (; t < T; ++t) {
                for (int ci = 0; ci < 4; ++ci) dst[size_t(c + ci) * yStride + t] = float(src[size_t(t) * C + c + ci]) * outS;
            }
        }
    }

    static double cosSim(const float *a, const float *b, size_t n) {
        double ab = 0.0, aa = 0.0, bb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            ab += double(a[i]) * double(b[i]);
            aa += double(a[i]) * double(a[i]);
            bb += double(b[i]) * double(b[i]);
        }
        return ab / (std::sqrt(aa * bb) + 1e-12);
    }

    bool verifyFp8Mega(FILE *log = nullptr) {
        uint32_t rng = 0x20261231u;
        auto nxt = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return ((float(int32_t(rng >> 16) - 32768)) / 32768.0f) * 0.25f;
        };
        // Test 1: Mode 0 DirectConv1d (Cin=128, Cout=128, T=128, K=7, dil=3, padL=18)
        double convCos = 0.0, convMs = 0.0;
        {
            constexpr int Cin = 128, Cout = 128, T = 128, K = 7, dil = 3, padL = 18;
            std::vector<float> x(Cin * T), w(Cout * Cin * K), b(Cout), yRef(Cout * T), yNpu(Cout * T);
            for (auto &v : x) v = nxt();
            for (auto &v : w) v = nxt();
            for (auto &v : b) v = nxt();
            for (int co = 0; co < Cout; ++co) for (int t = 0; t < T; ++t) {
                float acc = b[co];
                for (int ci = 0; ci < Cin; ++ci) {
                    const float *wp = w.data() + (size_t(co) * Cin + ci) * K;
                    const float *xp = x.data() + size_t(ci) * T;
                    for (int k = 0; k < K; ++k) {
                        int ti = t + k * dil - padL;
                        if (ti >= 0 && ti < T) acc += xp[ti] * wp[k];
                    }
                }
                yRef[size_t(co) * T + t] = acc;
            }
            std::vector<uint8_t> wFp8(size_t(K) * Cin * Cout);
            std::vector<float> wParam(2u * Cout);
            packConvWeightFp8(wFp8.data(), wParam.data(), w.data(), Cin, Cout, K);
            memcpy(wParam.data() + Cout, b.data(), size_t(Cout) * 4);
            transposeInF32ToF16Scaled(x.data(), T, reinterpret_cast<__fp16 *>(buf[0]), T, Cin, 1.0f, 0, 1);
            memcpy(buf[1], wFp8.data(), wFp8.size());
            memcpy(buf[2], wParam.data(), wParam.size() * 4);
            memset(buf[3], 0, 256);
            int32_t meta[32]{};
            meta[0] = 0; meta[1] = Cin; meta[2] = Cout; meta[3] = T; meta[4] = T;
            meta[5] = K; meta[6] = dil; meta[7] = padL; meta[8] = 0; meta[9] = 0;
            memcpy(buf[4], meta, sizeof(meta));
            double t0 = now();
            if (kirin_npu::kirinNpuRunSync(ex, in, 5, &out, 1) == OH_NN_SUCCESS) {
                convMs = now() - t0;
                transposeOutF16ToF32Scaled(reinterpret_cast<const __fp16 *>(buf[6]), yNpu.data(), T, T, Cout, 1.0f, 0, 1);
                convCos = cosSim(yRef.data(), yNpu.data(), yRef.size());
            }
        }
        // Test 2: Mode 1 Full 3-Pair Snake ResBlock (C=64, T=128, K=7)
        double resCos = 0.0, resMs = 0.0;
        {
            constexpr int C = 64, T = 128, K = 7;
            std::vector<float> x(C * T), yNpu(C * T);
            std::vector<float> a1[3], w1[3], b1[3], a2[3], w2[3], b2[3];
            for (auto &v : x) v = nxt();
            for (int p = 0; p < 3; ++p) {
                a1[p].resize(C); w1[p].resize(C * C * K); b1[p].resize(C);
                a2[p].resize(C); w2[p].resize(C * C * K); b2[p].resize(C);
                for (auto &v : a1[p]) v = 0.8f + std::fabs(nxt());
                for (auto &v : w1[p]) v = nxt() * 0.08f;
                for (auto &v : b1[p]) v = nxt() * 0.05f;
                for (auto &v : a2[p]) v = 0.8f + std::fabs(nxt());
                for (auto &v : w2[p]) v = nxt() * 0.08f;
                for (auto &v : b2[p]) v = nxt() * 0.05f;
            }
            std::vector<float> cur = x, h(C * T), nx(C * T);
            auto refSnake = [&](const std::vector<float> &inV, const std::vector<float> &al, std::vector<float> &outV) {
                for (int c = 0; c < C; ++c) {
                    float a = al[c], inv = 1.0f / (a + 1e-9f);
                    for (int t = 0; t < T; ++t) {
                        float v = inV[size_t(c) * T + t];
                        float s = std::sin(a * v);
                        outV[size_t(c) * T + t] = v + s * s * inv;
                    }
                }
            };
            auto refConv = [&](const std::vector<float> &inV, const std::vector<float> &w, const std::vector<float> &b,
                               int dil, int padL, std::vector<float> &outV) {
                for (int co = 0; co < C; ++co) for (int t = 0; t < T; ++t) {
                    float acc = b[co];
                    for (int ci = 0; ci < C; ++ci) {
                        const float *wp = w.data() + (size_t(co) * C + ci) * K;
                        const float *xp = inV.data() + size_t(ci) * T;
                        for (int k = 0; k < K; ++k) {
                            int ti = t + k * dil - padL;
                            if (ti >= 0 && ti < T) acc += xp[ti] * wp[k];
                        }
                    }
                    outV[size_t(co) * T + t] = acc;
                }
            };
            for (int p = 0; p < 3; ++p) {
                int dil1 = 2 * p + 1, pad1 = (K - 1) * dil1, pad2 = K - 1;
                refSnake(cur, a1[p], h);
                refConv(h, w1[p], b1[p], dil1, pad1, nx);
                refSnake(nx, a2[p], h);
                refConv(h, w2[p], b2[p], 1, pad2, nx);
                for (size_t i = 0; i < cur.size(); ++i) cur[i] += nx[i];
            }
            const size_t convW = size_t(K) * C * C, convP = 4u * C;
            std::vector<uint8_t> wFp8(6u * convW);
            std::vector<float> wParam(6u * convP);
            for (int p = 0; p < 3; ++p) {
                const float *ws[2] = {w1[p].data(), w2[p].data()};
                const float *bs[2] = {b1[p].data(), b2[p].data()};
                const float *as[2] = {a1[p].data(), a2[p].data()};
                for (int j = 0; j < 2; ++j) {
                    size_t idx = size_t(p * 2 + j);
                    float *pb = wParam.data() + idx * convP;
                    packConvWeightFp8(wFp8.data() + idx * convW, pb, ws[j], C, C, K);
                    memcpy(pb + C, bs[j], size_t(C) * 4);
                    memcpy(pb + 2 * C, as[j], size_t(C) * 4);
                    for (int c = 0; c < C; ++c) pb[3 * C + c] = 1.0f / (as[j][c] + 1e-9f);
                }
            }
            transposeInF32ToF16Scaled(x.data(), T, reinterpret_cast<__fp16 *>(buf[0]), T, C, 1.0f, 0, 1);
            memcpy(buf[1], wFp8.data(), wFp8.size());
            memcpy(buf[2], wParam.data(), wParam.size() * 4);
            memset(buf[3], 0, 256);
            int32_t meta[32]{};
            meta[0] = 1; meta[1] = C; meta[2] = C; meta[3] = T; meta[4] = T; meta[5] = K; meta[6] = 1;
            for (int p = 0; p < 3; ++p) {
                meta[10 + p * 4 + 0] = (K - 1) * (2 * p + 1);
                meta[10 + p * 4 + 1] = T;
                meta[10 + p * 4 + 2] = K - 1;
                meta[10 + p * 4 + 3] = T;
            }
            memcpy(buf[4], meta, sizeof(meta));
            double t0 = now();
            if (kirin_npu::kirinNpuRunSync(ex, in, 5, &out, 1) == OH_NN_SUCCESS) {
                resMs = now() - t0;
                transposeOutF16ToF32Scaled(reinterpret_cast<const __fp16 *>(buf[6]), yNpu.data(), T, T, C, 1.0f, 0, 1);
                resCos = cosSim(cur.data(), yNpu.data(), cur.size());
            }
        }
        ready = (convCos >= 0.990 && resCos >= 0.985);
        if (log) {
            fprintf(log, "[HiftNpu] 9050 FP8 Mega verify %s convCos=%.5f (%.2fms) resCos=%.5f (%.2fms)\n",
                    ready ? "PASS" : "FAIL", convCos, convMs, resCos, resMs);
        }
        return ready;
    }

    bool init(const std::string &omcPath, FILE *log = nullptr) {
        struct stat st{};
        if (stat(omcPath.c_str(), &st) != 0 || st.st_size <= 0) {
            if (log) fprintf(log, "[HiftNpu] skip: missing %s\n", omcPath.c_str());
            return false;
        }
        const size_t *ds = nullptr;
        uint32_t cnt = 0;
        if (OH_NNDevice_GetAllDevicesID(&ds, &cnt) != OH_NN_SUCCESS || cnt == 0) {
            if (log) fprintf(log, "[HiftNpu] skip: no NNRT device\n");
            return false;
        }
        ex = kirin_npu::loadSuperKernelOmc(ds[0], omcPath);
        if (!ex) {
            if (log) fprintf(log, "[HiftNpu] skip: loadSuperKernelOmc failed (%s)\n", omcPath.c_str());
            return false;
        }
        fp8Mega = kirin_npu::isKirin9050();
        size_t sum = 0;
        if (fp8Mega) {
            const size_t minBytes5[6] = {
                kBufCap9050 * 2, kWCap9050, 6144u * 4, 256u, kMetaCap * 4, kBufCap9050 * 2
            };
            for (int i = 0; i < 6; ++i) {
                NN_Tensor *&t = (i == 5) ? out : in[i];
                t = kirin_npu::allocSuperKernelTensor(ds[0], ex, i % 5, i < 5, sum);
                size_t sz = 0;
                if (!t || OH_NNTensor_GetSize(t, &sz) != OH_NN_SUCCESS || sz < minBytes5[i]) {
                    if (log) fprintf(log, "[HiftNpu] skip 9050: tensor[%d] sz=%zu < %zu\n", i, sz, minBytes5[i]);
                    return false;
                }
                buf[(i == 5) ? 6 : i] = static_cast<uint8_t *>(OH_NNTensor_GetDataBuffer(t));
                if (!buf[(i == 5) ? 6 : i]) return false;
            }
            return verifyFp8Mega(log);
        }
        const size_t minBytes[7] = {
            kBufCap * 2, kWCap * 2, kBiasCap * 4, kBiasCap * 4, kMetaCap * 4, kWsCap * 2, kBufCap * 2
        };
        for (int i = 0; i < 7; ++i) {
            NN_Tensor *&t = (i == 6) ? out : in[i];
            t = kirin_npu::allocSuperKernelTensor(ds[0], ex, i % 6, i < 6, sum);
            size_t sz = 0;
            if (!t || OH_NNTensor_GetSize(t, &sz) != OH_NN_SUCCESS || sz < minBytes[i]) {
                if (log) fprintf(log, "[HiftNpu] skip: tensor[%d] sz=%zu < %zu\n", i, sz, minBytes[i]);
                return false;
            }
            buf[i] = static_cast<uint8_t *>(OH_NNTensor_GetDataBuffer(t));
            if (!buf[i]) return false;
        }
        return verify(log);
    }

    // Self-calibrate exact L0B FP16 fractal orientation & verify numerical accuracy against CPU FP32 ref.
    bool verify(FILE *log = nullptr) {
        constexpr int C = 64, K = 3, T = 32;
        std::vector<float> xF(T * C), w1(K * C * C), w2(K * C * C), b1(C), b2(C), a1(C), a2(C);
        uint32_t rng = 0x13579BDFu;
        auto nxt = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return (float(int32_t(rng) >> 16) / 32768.0f) * 0.25f;
        };
        for (auto &v : xF) v = nxt();
        for (auto &v : w1) v = nxt() * 0.4f;
        for (auto &v : w2) v = nxt() * 0.4f;
        for (int c = 0; c < C; ++c) {
            b1[c] = nxt() * 0.2f; b2[c] = nxt() * 0.2f;
            a1[c] = 0.5f + std::fabs(nxt()) * 2.0f;
            a2[c] = 0.5f + std::fabs(nxt()) * 2.0f;
        }
        // CPU FP32 reference: Snake -> Conv1d(K=3, pad=2, dil=1) -> Snake -> Conv1d(K=3, pad=2, dil=1) + x
        auto snakeRef = [&](const std::vector<float> &src, const std::vector<float> &a) {
            std::vector<float> dst(T * C);
            for (int t = 0; t < T; ++t) for (int c = 0; c < C; ++c) {
                float x = src[t * C + c];
                float s = std::sin(x * a[c]);
                dst[t * C + c] = x + (s * s) / (a[c] + 1e-9f);
            }
            return dst;
        };
        auto convRef = [&](const std::vector<float> &src, const std::vector<float> &w,
                           const std::vector<float> &b, const std::vector<float> *res) {
            std::vector<float> dst(T * C);
            for (int t = 0; t < T; ++t) for (int co = 0; co < C; ++co) {
                float acc = b[co];
                for (int tap = 0; tap < K; ++tap) {
                    int ti = t + tap - 2;
                    if (ti < 0 || ti >= T) continue;
                    for (int ci = 0; ci < C; ++ci)
                        acc += src[ti * C + ci] * w[(co * C + ci) * K + tap];
                }
                if (res) acc += (*res)[t * C + co];
                dst[t * C + co] = acc;
            }
            return dst;
        };
        auto s1 = snakeRef(xF, a1);
        auto c1 = convRef(s1, w1, b1, nullptr);
        auto s2 = snakeRef(c1, a2);
        auto ref = convRef(s2, w2, b2, &xF);

        double refNorm = 0.0;
        for (float v : ref) refNorm += double(v) * double(v);

        auto *xDst = reinterpret_cast<__fp16 *>(buf[0]);
        for (int i = 0; i < T * C; ++i) xDst[i] = (__fp16)xF[i];
        float bAll[6 * 256]{}, aAll[6 * 256]{};
        memcpy(bAll + 0, b1.data(), C * 4);
        memcpy(bAll + 256, b2.data(), C * 4);
        memcpy(aAll + 0, a1.data(), C * 4);
        memcpy(aAll + 256, a2.data(), C * 4);
        memcpy(buf[2], bAll, sizeof(bAll));
        memcpy(buf[3], aAll, sizeof(aAll));
        int32_t meta[32]{};
        meta[0] = C; meta[1] = C; meta[2] = K; meta[3] = T; meta[4] = 1;
        meta[6] = T; meta[7] = 2; meta[8] = 1; meta[9] = T; meta[10] = 2; meta[11] = 0;
        memcpy(buf[4], meta, sizeof(meta));

        const size_t wPer = size_t(K) * C * C;
        const size_t used[6] = {
            size_t(T) * C * 2, wPer * 2 * 2, sizeof(bAll), sizeof(aAll), sizeof(meta), 0
        };
        size_t outBytes = size_t(T) * C * 2;
        const uint32_t skipMask = (1u << 5);

        double bestErr = 1e9;
        for (int km = 1; km >= 0; --km) {
            for (int kc = 1; kc >= 0; --kc) {
                auto *wDst = reinterpret_cast<__fp16 *>(buf[1]);
                packConvWeight(wDst, w1.data(), C, C, K, km != 0, kc != 0);
                packConvWeight(wDst + wPer, w2.data(), C, C, K, km != 0, kc != 0);
                double t0 = now();
                OH_NN_ReturnCode rc = kirin_npu::kirinNpuRunSync(ex, in, 6, &out, 1, skipMask, used, &outBytes);
                double dt = now() - t0;
                if (rc != OH_NN_SUCCESS) {
                    if (log) fprintf(log, "[HiftNpu] verify run failed rc=%d\n", int(rc));
                    return false;
                }
                const auto *yH = reinterpret_cast<const __fp16 *>(buf[6]);
                double errSq = 0.0;
                for (int i = 0; i < T * C; ++i) {
                    double d = double(float(yH[i])) - double(ref[i]);
                    errSq += d * d;
                }
                double relL2 = std::sqrt(errSq / std::max(refNorm, 1e-12));
                if (relL2 < bestErr) bestErr = relL2;
                if (relL2 < 5e-3) {
                    k16Major = (km != 0);
                    bFracKContig = (kc != 0);
                    // Multi-tile stress verify: C=128 (nTiles=2, kC64=2), K=7, T=160 (3 t0 tiles),
                    // nPairs=3 (dil=1/3/5, resSkip>0, winLen*Cin>8192) + DirectConv(256->128, K=11, T=160).
                    auto stressVerify = [&](double &resRel, double &convRel, double &ups0Rel) -> bool {
                        // Stress 1: 3-pair ResBlock (C=128, K=7, T_in=160)
                        constexpr int SC = 128, SK = 7, ST = 160;
                        std::vector<float> sx(ST * SC);
                        for (auto &v : sx) v = nxt() * 4.0f;
                        std::vector<float> sw[6], sb[6], sa[6];
                        for (int i = 0; i < 6; ++i) {
                            sw[i].resize(SK * SC * SC);
                            sb[i].resize(SC);
                            sa[i].resize(SC);
                            for (auto &v : sw[i]) v = nxt() * 0.15f;
                            for (int c = 0; c < SC; ++c) {
                                sb[i][c] = nxt() * 0.2f;
                                sa[i][c] = 0.3f + std::fabs(nxt()) * 3.0f;
                            }
                        }
                        auto sSnake = [&](const std::vector<float> &inV, int Tlen, const std::vector<float> &a) {
                            std::vector<float> outV(Tlen * SC);
                            for (int t = 0; t < Tlen; ++t) for (int c = 0; c < SC; ++c) {
                                float x = inV[t * SC + c];
                                float s = std::sin(x * a[c]);
                                outV[t * SC + c] = x + (s * s) / (a[c] + 1e-9f);
                            }
                            return outV;
                        };
                        auto sConv = [&](const std::vector<float> &inV, int Tin, int Tout, int pad, int dil,
                                         const std::vector<float> &w, const std::vector<float> &b,
                                         const std::vector<float> *res, int rSkip) {
                            std::vector<float> outV(Tout * SC);
                            for (int t = 0; t < Tout; ++t) for (int co = 0; co < SC; ++co) {
                                float acc = b[co];
                                for (int tap = 0; tap < SK; ++tap) {
                                    int ti = t - pad + tap * dil;
                                    if (ti < 0 || ti >= Tin) continue;
                                    for (int ci = 0; ci < SC; ++ci)
                                        acc += inV[ti * SC + ci] * w[(co * SC + ci) * SK + tap];
                                }
                                if (res) acc += (*res)[(t + rSkip) * SC + co];
                                outV[t * SC + co] = acc;
                            }
                            return outV;
                        };
                        int32_t smeta[32]{};
                        smeta[0] = SC; smeta[1] = SC; smeta[2] = SK; smeta[3] = ST; smeta[4] = 3;
                        std::vector<float> cur = sx;
                        int Tcur = ST;
                        const int pads1[3] = {2, 6, 10}, pads2[3] = {2, 2, 2};
                        for (int p = 0; p < 3; ++p) {
                            int dil1 = 2 * p + 1;
                            int Tmid = Tcur + pads1[p] - (SK - 1) * dil1;
                            int Tout = Tmid + pads2[p] - (SK - 1);
                            int rSkip = Tcur - Tout;
                            smeta[6 + p * 6 + 0] = Tmid; smeta[6 + p * 6 + 1] = pads1[p];
                            smeta[6 + p * 6 + 2] = dil1; smeta[6 + p * 6 + 3] = Tout;
                            smeta[6 + p * 6 + 4] = pads2[p]; smeta[6 + p * 6 + 5] = rSkip;
                            auto h1 = sConv(sSnake(cur, Tcur, sa[2 * p]), Tcur, Tmid, pads1[p], dil1, sw[2 * p], sb[2 * p], nullptr, 0);
                            cur = sConv(sSnake(h1, Tmid, sa[2 * p + 1]), Tmid, Tout, pads2[p], 1, sw[2 * p + 1], sb[2 * p + 1], &cur, rSkip);
                            Tcur = Tout;
                        }
                        auto *sxDst = reinterpret_cast<__fp16 *>(buf[0]);
                        for (int i = 0; i < ST * SC; ++i) sxDst[i] = (__fp16)sx[i];
                        auto *swDst = reinterpret_cast<__fp16 *>(buf[1]);
                        const size_t swPer = size_t(SK) * SC * SC;
                        float sbAll[6 * 256]{}, saAll[6 * 256]{};
                        for (int i = 0; i < 6; ++i) {
                            packConvWeight(swDst + size_t(i) * swPer, sw[i].data(), SC, SC, SK, k16Major, bFracKContig);
                            memcpy(sbAll + i * 256, sb[i].data(), SC * 4);
                            memcpy(saAll + i * 256, sa[i].data(), SC * 4);
                        }
                        memcpy(buf[2], sbAll, sizeof(sbAll));
                        memcpy(buf[3], saAll, sizeof(saAll));
                        memcpy(buf[4], smeta, sizeof(smeta));
                        const size_t sUsed[6] = {
                            size_t(ST) * SC * 2, 6u * swPer * 2, sizeof(sbAll), sizeof(saAll), sizeof(smeta), 0
                        };
                        size_t sOutB = size_t(Tcur) * SC * 2;
                        if (kirin_npu::kirinNpuRunSync(ex, in, 6, &out, 1, skipMask, sUsed, &sOutB) != OH_NN_SUCCESS)
                            return false;
                        const auto *syH = reinterpret_cast<const __fp16 *>(buf[6]);
                        double e2 = 0.0, r2 = 0.0;
                        for (int i = 0; i < Tcur * SC; ++i) {
                            double d = double(float(syH[i])) - double(cur[i]);
                            e2 += d * d; r2 += double(cur[i]) * double(cur[i]);
                        }
                        resRel = std::sqrt(e2 / std::max(r2, 1e-12));

                        // Stress 2: DirectConv1d (Cin=256, Cout=128, K=11, T_in=160, T_out=150, pad=0, dil=1)
                        auto runDirectStress = [&](int DCin, int DCout, int DK, int DTin, double &outRel) -> bool {
                            const int DTout = DTin - (DK - 1);
                            std::vector<float> dx(DTin * DCin), dw(DK * DCin * DCout), db(DCout), dref(DTout * DCout);
                            for (auto &v : dx) v = nxt() * 4.0f;
                            for (auto &v : dw) v = nxt() * 0.12f;
                            for (auto &v : db) v = nxt() * 0.2f;
                            for (int t = 0; t < DTout; ++t) for (int co = 0; co < DCout; ++co) {
                                float acc = db[co];
                                for (int tap = 0; tap < DK; ++tap)
                                    for (int ci = 0; ci < DCin; ++ci)
                                        acc += dx[(t + tap) * DCin + ci] * dw[(co * DCin + ci) * DK + tap];
                                dref[t * DCout + co] = acc;
                            }
                            for (int i = 0; i < DTin * DCin; ++i) sxDst[i] = (__fp16)dx[i];
                            packConvWeight(swDst, dw.data(), DCin, DCout, DK, k16Major, bFracKContig);
                            memcpy(buf[2], db.data(), DCout * 4);
                            int32_t dmeta[32]{};
                            dmeta[0] = DCin; dmeta[1] = DCout; dmeta[2] = DK; dmeta[3] = DTin;
                            dmeta[4] = 0; dmeta[5] = DTout; dmeta[6] = 0; dmeta[7] = 1;
                            memcpy(buf[4], dmeta, sizeof(dmeta));
                            const size_t dUsed[6] = {
                                size_t(DTin) * DCin * 2, size_t(DK) * DCin * DCout * 2, size_t(DCout) * 4, 64, sizeof(dmeta), 0
                            };
                            size_t dOutB = size_t(DTout) * DCout * 2;
                            if (kirin_npu::kirinNpuRunSync(ex, in, 6, &out, 1, skipMask, dUsed, &dOutB) != OH_NN_SUCCESS)
                                return false;
                            double de2 = 0.0, dr2 = 0.0;
                            for (int i = 0; i < DTout * DCout; ++i) {
                                double d = double(float(syH[i])) - double(dref[i]);
                                de2 += d * d; dr2 += double(dref[i]) * double(dref[i]);
                            }
                            outRel = std::sqrt(de2 / std::max(dr2, 1e-12));
                            return true;
                        };
                        if (!runDirectStress(256, 128, 11, 160, convRel)) return false;
                        // Stress 3: ups.0 regime (Cin=512, Cout=64, K=16, T_in=128 -> mStep=49, pinAllW=false, kC64=8)
                        if (!runDirectStress(512, 64, 16, 128, ups0Rel)) return false;
                        return (resRel < 1e-2 && convRel < 1e-2 && ups0Rel < 1e-2);
                    };
                    double resRel = 1.0, convRel = 1.0, ups0Rel = 1.0;
                    if (!stressVerify(resRel, convRel, ups0Rel)) {
                        if (log) fprintf(log, "[HiftNpu] stress verify FAIL res3_rel=%.5f conv11_rel=%.5f ups0_rel=%.5f (disabling NPU HiFT)\n",
                                         resRel, convRel, ups0Rel);
                        ready = false;
                        return false;
                    }
                    ready = true;
                    if (log) fprintf(log, "[HiftNpu] verify PASS mode=(k16Maj=%d,kContig=%d) rel_l2=%.5f res3_rel=%.5f conv11_rel=%.5f ups0_rel=%.5f ms=%.2f\n",
                                     km, kc, relL2, resRel, convRel, ups0Rel, dt);
                    return true;
                }
            }
        }
        if (log) fprintf(log, "[HiftNpu] verify FAIL best_rel_l2=%.5f (disabling NPU HiFT)\n", bestErr);
        ready = false;
        return false;
    }

    const PackedResBlock &getPackedResBlock(
        const ggml_tensor *w1[3], const ggml_tensor *b1[3], const ggml_tensor *a1[3],
        const ggml_tensor *w2[3], const ggml_tensor *b2[3], const ggml_tensor *a2[3])
    {
        auto &entry = resCache[w1[0]->data];
        if (fp8Mega ? !entry.wFp8.empty() : !entry.w.empty()) return entry;
        double t0 = now();
        const int K = int(w1[0]->ne[0]);
        const int C = int(w1[0]->ne[1]);
        const size_t wPer = size_t(K) * C * C;
        entry.C = C; entry.K = K;
        if (fp8Mega) {
            const size_t convP = 4u * C;
            entry.wFp8.resize(6u * wPer);
            entry.wParam.resize(6u * convP);
            entry.maxInvAlpha = 1.0f;
            for (int p = 0; p < 3; ++p) {
                const ggml_tensor *ws[2] = {w1[p], w2[p]};
                const ggml_tensor *bs[2] = {b1[p], b2[p]};
                const ggml_tensor *as[2] = {a1[p], a2[p]};
                for (int j = 0; j < 2; ++j) {
                    const size_t idx = size_t(p * 2 + j);
                    float *pBase = entry.wParam.data() + idx * convP;
                    packConvWeightFp8(entry.wFp8.data() + idx * wPer, pBase,
                                      static_cast<const float *>(ws[j]->data), C, C, K);
                    memcpy(pBase + C, bs[j]->data, size_t(C) * 4);
                    const float *af = static_cast<const float *>(as[j]->data);
                    memcpy(pBase + 2 * C, af, size_t(C) * 4);
                    for (int c = 0; c < C; ++c) {
                        float ia = (std::fabs(af[c]) > 1e-12f) ? (1.0f / (af[c] + 1e-9f)) : 0.0f;
                        pBase[3 * C + c] = ia;
                        if (std::fabs(ia) > entry.maxInvAlpha) entry.maxInvAlpha = std::fabs(ia);
                    }
                }
            }
            packMs += now() - t0;
            return entry;
        }
        entry.w.resize(6u * wPer);
        for (int p = 0; p < 3; ++p) {
            packConvWeight(entry.w.data() + size_t(2 * p) * wPer,
                           static_cast<const float *>(w1[p]->data), C, C, K, k16Major, bFracKContig);
            packConvWeight(entry.w.data() + size_t(2 * p + 1) * wPer,
                           static_cast<const float *>(w2[p]->data), C, C, K, k16Major, bFracKContig);
            memcpy(entry.b + (2 * p) * 256, b1[p]->data, size_t(C) * 4);
            memcpy(entry.b + (2 * p + 1) * 256, b2[p]->data, size_t(C) * 4);
            memcpy(entry.a + (2 * p) * 256, a1[p]->data, size_t(C) * 4);
            memcpy(entry.a + (2 * p + 1) * 256, a2[p]->data, size_t(C) * 4);
        }
        packMs += now() - t0;
        return entry;
    }

    const PackedConv &getPackedConv(const ggml_tensor *w, const ggml_tensor *b) {
        auto &entry = convCache[w->data];
        if (fp8Mega ? !entry.wFp8.empty() : !entry.w.empty()) return entry;
        double t0 = now();
        entry.K = int(w->ne[0]);
        entry.Cin = int(w->ne[1]);
        entry.Cout = int(w->ne[2]);
        if (fp8Mega) {
            entry.wFp8.resize(size_t(entry.K) * entry.Cin * entry.Cout);
            entry.wParam.resize(2u * entry.Cout);
            entry.maxRowL1 = packConvWeightFp8(entry.wFp8.data(), entry.wParam.data(),
                                               static_cast<const float *>(w->data), entry.Cin, entry.Cout, entry.K);
            const float *bf = static_cast<const float *>(b->data);
            entry.maxBias = 0.0f;
            for (int co = 0; co < entry.Cout; ++co) {
                entry.wParam[entry.Cout + co] = bf[co];
                float ab = std::fabs(bf[co]);
                if (ab > entry.maxBias) entry.maxBias = ab;
            }
            packMs += now() - t0;
            return entry;
        }
        entry.w.resize(size_t(entry.K) * entry.Cin * entry.Cout);
        packConvWeight(entry.w.data(), static_cast<const float *>(w->data),
                       entry.Cin, entry.Cout, entry.K, k16Major, bFracKContig);
        memcpy(entry.b, b->data, size_t(entry.Cout) * 4);
        packMs += now() - t0;
        return entry;
    }

    static void runResBlock(ggml_tensor *dst, int ith, int nth, void *userdata) noexcept {
        auto &job = *static_cast<ResJob *>(userdata);
        auto &npu = *job.npu;
        const auto *x = dst->src[0];
        const size_t xStride = x->nb[1] / 4;
        const size_t yStride = dst->nb[1] / 4;
        double tX0 = ith ? 0.0 : now();

        if (npu.fp8Mega) {
            if (ith == 0) {
                const float xm = maxAbsCT(static_cast<const float *>(x->data), job.C, job.T_in, xStride);
                job.dynScale = std::clamp(std::max(1.0f, std::max(xm / 8.0f, job.packed->maxInvAlpha / 16.0f)), 1.0f, 4096.0f);
                job.scaleDone.store(1, std::memory_order_release);
            } else {
                while (!job.scaleDone.load(std::memory_order_acquire)) asm volatile("yield");
            }
            const float invS = 1.0f / job.dynScale;
            transposeInF32ToF16Scaled(static_cast<const float *>(x->data), xStride,
                                      reinterpret_cast<__fp16 *>(npu.buf[0]), job.T_in, job.C, invS, ith, nth);
            job.inDone.fetch_add(1, std::memory_order_release);
            while (job.inDone.load(std::memory_order_acquire) < nth) asm volatile("yield");
            if (ith == 0) {
                double tE0 = now();
                npu.xposeMs += tE0 - tX0;
                std::lock_guard<std::mutex> lk(npu.mu);
                const auto &pk = *job.packed;
                const float S = job.dynScale;
                kirin_npu::memcpyNtArm64(npu.buf[1], pk.wFp8.data(), pk.wFp8.size());
                const size_t convP = 4u * job.C;
                float *pDst = reinterpret_cast<float *>(npu.buf[2]);
                for (size_t idx = 0; idx < 6u; ++idx) {
                    const float *ps = pk.wParam.data() + idx * convP;
                    float *pd = pDst + idx * convP;
                    memcpy(pd, ps, size_t(job.C) * 4);
                    for (int c = 0; c < job.C; ++c) {
                        pd[job.C + c]     = ps[job.C + c] * invS;
                        pd[2 * job.C + c] = ps[2 * job.C + c] * S;
                        pd[3 * job.C + c] = ps[3 * job.C + c] * invS;
                    }
                }
                memset(npu.buf[3], 0, 256);
                memcpy(npu.buf[4], job.meta, sizeof(job.meta));
                (void)kirin_npu::kirinNpuRunSync(npu.ex, npu.in, 5, &npu.out, 1);
                npu.execMs += now() - tE0;
                ++npu.resBlocks;
                {
                    std::lock_guard<std::mutex> wlk(npu.waitMu);
                    job.runDone.store(1, std::memory_order_release);
                }
                npu.waitCv.notify_all();
            } else {
                std::unique_lock<std::mutex> wlk(npu.waitMu);
                npu.waitCv.wait(wlk, [&] { return job.runDone.load(std::memory_order_acquire) != 0; });
            }
            double tX1 = ith ? 0.0 : now();
            transposeOutF16ToF32Scaled(reinterpret_cast<const __fp16 *>(npu.buf[6]),
                                       static_cast<float *>(dst->data), yStride, job.T_out, job.C, job.dynScale, ith, nth);
            if (job.outDone.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
                job.scaleDone.store(0, std::memory_order_relaxed);
                job.inDone.store(0, std::memory_order_relaxed);
                job.runDone.store(0, std::memory_order_relaxed);
                job.outDone.store(0, std::memory_order_relaxed);
            }
            if (ith == 0) npu.xposeMs += now() - tX1;
            return;
        }

        // Phase 1: Cooperative [C][T_in] F32 -> [T_in][C] FP16 into ION xIn
        transposeInF32ToF16(static_cast<const float *>(x->data), xStride,
                            reinterpret_cast<__fp16 *>(npu.buf[0]), job.T_in, job.C, ith, nth);
        job.inDone.fetch_add(1, std::memory_order_release);
        while (job.inDone.load(std::memory_order_acquire) < nth) asm volatile("yield");

        // Phase 2: Thread 0 dispatches single fused NPU MegaKernel launch
        if (ith == 0) {
            double tE0 = now();
            npu.xposeMs += tE0 - tX0;
            std::lock_guard<std::mutex> lk(npu.mu);
            const auto &pk = *job.packed;
            const size_t wBytes = pk.w.size() * 2;
            kirin_npu::memcpyNtArm64(npu.buf[1], reinterpret_cast<const uint8_t *>(pk.w.data()), wBytes);
            memcpy(npu.buf[2], pk.b, sizeof(pk.b));
            memcpy(npu.buf[3], pk.a, sizeof(pk.a));
            memcpy(npu.buf[4], job.meta, sizeof(job.meta));
            const size_t used[6] = {
                size_t(job.T_in) * job.C * 2, wBytes, sizeof(pk.b), sizeof(pk.a), sizeof(job.meta), 0
            };
            uint32_t skipMask = (1u << 5);
            if (kirin_npu::kirinNeedsManualDmaSync() && kirin_npu::kirinX90HasEl0Dc()) {
                kirin_npu::kirinX90CleanRange(npu.buf[1], wBytes);
                kirin_npu::kirinX90CleanRange(npu.buf[2], sizeof(pk.b));
                kirin_npu::kirinX90CleanRange(npu.buf[3], sizeof(pk.a));
                skipMask |= ((1u << 1) | (1u << 2) | (1u << 3));
            }
            size_t outBytes = size_t(job.T_out) * job.C * 2;
            (void)kirin_npu::kirinNpuRunSync(npu.ex, npu.in, 6, &npu.out, 1, skipMask, used, &outBytes);
            npu.execMs += now() - tE0;
            ++npu.resBlocks;
            {
                std::lock_guard<std::mutex> wlk(npu.waitMu);
                job.runDone.store(1, std::memory_order_release);
            }
            npu.waitCv.notify_all();
        } else {
            std::unique_lock<std::mutex> wlk(npu.waitMu);
            npu.waitCv.wait(wlk, [&] { return job.runDone.load(std::memory_order_acquire) != 0; });
        }

        // Phase 3: Cooperative [T_out][C] FP16 -> [C][T_out] F32 from ION yOut
        double tX1 = ith ? 0.0 : now();
        transposeOutF16ToF32(reinterpret_cast<const __fp16 *>(npu.buf[6]),
                             static_cast<float *>(dst->data), yStride, job.T_out, job.C, ith, nth);
        if (job.outDone.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            job.inDone.store(0, std::memory_order_relaxed);
            job.runDone.store(0, std::memory_order_relaxed);
            job.outDone.store(0, std::memory_order_relaxed);
        }
        if (ith == 0) npu.xposeMs += now() - tX1;
    }

    static void runDirectConv(ggml_tensor *dst, int ith, int nth, void *userdata) noexcept {
        auto &job = *static_cast<ConvJob *>(userdata);
        auto &npu = *job.npu;
        const auto *x = dst->src[0];
        const size_t xStride = x->nb[1] / 4;
        const size_t yStride = dst->nb[1] / 4;
        double tX0 = ith ? 0.0 : now();

        if (npu.fp8Mega) {
            const int halo = (job.K - 1) * job.dil;
            const int stepOut = (job.tileOut > 0 && job.tileOut < job.T_out) ? job.tileOut : job.T_out;
            if (ith == 0) {
                const float xm = maxAbsCT(static_cast<const float *>(x->data), job.Cin, job.T_in, xStride);
                job.dynScale = std::max(1.0f, std::max(xm / 64.0f, (xm * job.packed->maxRowL1 + job.packed->maxBias) / 4096.0f));
                job.scaleDone.store(1, std::memory_order_release);
            } else {
                while (!job.scaleDone.load(std::memory_order_acquire)) asm volatile("yield");
            }
            const float invS = 1.0f / job.dynScale;
            const int nTiles = (job.T_out + stepOut - 1) / stepOut;
            for (int ti = 0, t0 = 0; ti < nTiles; ++ti, t0 += stepOut) {
                const int curOut = std::min(stepOut, job.T_out - t0);
                const int curIn = curOut + halo;
                double tTileX0 = ith ? 0.0 : now();
                transposeInF32ToF16Scaled(static_cast<const float *>(x->data) + t0, xStride,
                                          reinterpret_cast<__fp16 *>(npu.buf[0]), curIn, job.Cin, invS, ith, nth);
                const int targetIn = (ti + 1) * nth;
                job.inDone.fetch_add(1, std::memory_order_release);
                while (job.inDone.load(std::memory_order_acquire) < targetIn) asm volatile("yield");
                if (ith == 0) {
                    double tE0 = now();
                    npu.xposeMs += tE0 - (ti == 0 ? tX0 : tTileX0);
                    std::lock_guard<std::mutex> lk(npu.mu);
                    if (ti == 0) {
                        const auto &pk = *job.packed;
                        kirin_npu::memcpyNtArm64(npu.buf[1], pk.wFp8.data(), pk.wFp8.size());
                        float *pDst = reinterpret_cast<float *>(npu.buf[2]);
                        memcpy(pDst, pk.wParam.data(), size_t(job.Cout) * 4);
                        for (int co = 0; co < job.Cout; ++co) pDst[job.Cout + co] = pk.wParam[job.Cout + co] * invS;
                        memset(npu.buf[3], 0, 256);
                    }
                    int32_t meta[32]{};
                    meta[0] = 0; meta[1] = job.Cin; meta[2] = job.Cout;
                    meta[3] = curIn; meta[4] = curOut;
                    meta[5] = job.K; meta[6] = job.dil; meta[7] = job.pad;
                    memcpy(npu.buf[4], meta, sizeof(meta));
                    (void)kirin_npu::kirinNpuRunSync(npu.ex, npu.in, 5, &npu.out, 1);
                    npu.execMs += now() - tE0;
                    if (ti == 0) ++npu.directConvs;
                    {
                        std::lock_guard<std::mutex> wlk(npu.waitMu);
                        job.runDone.store(ti + 1, std::memory_order_release);
                    }
                    npu.waitCv.notify_all();
                } else {
                    std::unique_lock<std::mutex> wlk(npu.waitMu);
                    npu.waitCv.wait(wlk, [&] { return job.runDone.load(std::memory_order_acquire) >= ti + 1; });
                }
                double tX1 = ith ? 0.0 : now();
                transposeOutF16ToF32Scaled(reinterpret_cast<const __fp16 *>(npu.buf[6]),
                                           static_cast<float *>(dst->data) + t0, yStride, curOut, job.Cout, job.dynScale, ith, nth);
                const int targetOut = (ti + 1) * nth;
                int doneOut = job.outDone.fetch_add(1, std::memory_order_acq_rel) + 1;
                if (ti + 1 < nTiles) {
                    while (job.outDone.load(std::memory_order_acquire) < targetOut) asm volatile("yield");
                } else if (doneOut == targetOut) {
                    job.scaleDone.store(0, std::memory_order_relaxed);
                    job.inDone.store(0, std::memory_order_relaxed);
                    job.runDone.store(0, std::memory_order_relaxed);
                    job.outDone.store(0, std::memory_order_relaxed);
                }
                if (ith == 0) npu.xposeMs += now() - tX1;
            }
            return;
        }

        transposeInF32ToF16(static_cast<const float *>(x->data), xStride,
                            reinterpret_cast<__fp16 *>(npu.buf[0]), job.T_in, job.Cin, ith, nth);
        job.inDone.fetch_add(1, std::memory_order_release);
        while (job.inDone.load(std::memory_order_acquire) < nth) asm volatile("yield");

        if (ith == 0) {
            double tE0 = now();
            npu.xposeMs += tE0 - tX0;
            std::lock_guard<std::mutex> lk(npu.mu);
            const auto &pk = *job.packed;
            const size_t wBytes = pk.w.size() * 2;
            kirin_npu::memcpyNtArm64(npu.buf[1], reinterpret_cast<const uint8_t *>(pk.w.data()), wBytes);
            memcpy(npu.buf[2], pk.b, size_t(job.Cout) * 4);
            int32_t meta[32]{};
            meta[0] = job.Cin; meta[1] = job.Cout; meta[2] = job.K;
            meta[3] = job.T_in; meta[4] = 0; // single DirectConv1d mode
            meta[5] = job.T_out; meta[6] = job.pad; meta[7] = job.dil;
            memcpy(npu.buf[4], meta, sizeof(meta));
            const size_t used[6] = {
                size_t(job.T_in) * job.Cin * 2, wBytes, size_t(job.Cout) * 4, 64, sizeof(meta), 0
            };
            size_t outBytes = size_t(job.T_out) * job.Cout * 2;
            (void)kirin_npu::kirinNpuRunSync(npu.ex, npu.in, 6, &npu.out, 1, (1u << 5), used, &outBytes);
            npu.execMs += now() - tE0;
            ++npu.directConvs;
            job.runDone.store(1, std::memory_order_release);
        } else {
            while (!job.runDone.load(std::memory_order_acquire)) asm volatile("yield");
        }

        double tX1 = ith ? 0.0 : now();
        transposeOutF16ToF32(reinterpret_cast<const __fp16 *>(npu.buf[6]),
                             static_cast<float *>(dst->data), yStride, job.T_out, job.Cout, ith, nth);
        if (job.outDone.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            job.inDone.store(0, std::memory_order_relaxed);
            job.runDone.store(0, std::memory_order_relaxed);
            job.outDone.store(0, std::memory_order_relaxed);
        }
        if (ith == 0) npu.xposeMs += now() - tX1;
    }

    template <typename LookupFn>
    ggml_tensor *makeResBlockImpl(
        ggml_context *ctx, ggml_tensor *x, LookupFn &&getTensor, const std::string &prefix,
        const std::array<int64_t, 3> &histFirst, const std::array<int64_t, 3> &histSecond,
        const std::array<int64_t, 4> &start, const std::array<int64_t, 3> &middle)
    {
        if (!ready || !x || x->type != GGML_TYPE_F32 || x->nb[0] != 4 || x->ne[2] != 1 || x->ne[3] != 1)
            return nullptr;
        const int T_in = int(x->ne[0]);
        const int C = int(x->ne[1]);
        const size_t bufCap = fp8Mega ? kBufCap9050 : kBufCap;
        const size_t wCap = fp8Mega ? kWCap9050 : kWCap;
        if (C != 64 && C != 128 && C != 256) return nullptr;
        if (size_t(T_in) * C > bufCap) return nullptr;

        const ggml_tensor *w1[3]{}, *b1[3]{}, *a1[3]{}, *w2[3]{}, *b2[3]{}, *a2[3]{};
        int K = 0;
        for (int i = 0; i < 3; ++i) {
            const auto suf = std::to_string(i);
            w1[i] = getTensor(prefix + ".convs1." + suf + ".weight");
            b1[i] = getTensor(prefix + ".convs1." + suf + ".bias");
            a1[i] = getTensor(prefix + ".activations1." + suf + ".alpha");
            w2[i] = getTensor(prefix + ".convs2." + suf + ".weight");
            b2[i] = getTensor(prefix + ".convs2." + suf + ".bias");
            a2[i] = getTensor(prefix + ".activations2." + suf + ".alpha");
            if (!w1[i] || !b1[i] || !a1[i] || !w2[i] || !b2[i] || !a2[i]) return nullptr;
            if (i == 0) K = int(w1[0]->ne[0]);
            if (w1[i]->ne[0] != K || w2[i]->ne[0] != K || w1[i]->ne[1] != C || w1[i]->ne[2] != C ||
                w2[i]->ne[1] != C || w2[i]->ne[2] != C) return nullptr;
        }
        if (K <= 0 || K > 11 || size_t(6) * K * C * C > wCap) return nullptr;

        auto job = std::make_unique<ResJob>();
        job->npu = this;
        job->packed = &getPackedResBlock(w1, b1, a1, w2, b2, a2);
        job->C = C; job->K = K; job->T_in = T_in;

        int Tcur = T_in;
        int pad1Arr[3]{}, tmidArr[3]{}, pad2Arr[3]{}, toutArr[3]{}, skipArr[3]{};
        for (int p = 0; p < 3; ++p) {
            const int dil1 = 2 * p + 1;
            const int pad1 = int(histFirst[p] - (middle[p] - start[p]));
            const int Tmid = Tcur + pad1 - (K - 1) * dil1;
            const int pad2 = int(histSecond[p] - (start[p + 1] - middle[p]));
            const int Tout = Tmid + pad2 - (K - 1);
            const int resSkip = int(start[p + 1] - start[p]);
            if (pad1 < 0 || pad2 < 0 || Tmid <= 0 || Tout <= 0 || resSkip < 0 || resSkip + Tout > Tcur)
                return nullptr;
            if (fp8Mega && resSkip != Tcur - Tout) return nullptr;
            if (size_t(Tmid) * C > bufCap || size_t(Tout) * C > bufCap) return nullptr;
            pad1Arr[p] = pad1; tmidArr[p] = Tmid; pad2Arr[p] = pad2; toutArr[p] = Tout; skipArr[p] = resSkip;
            Tcur = Tout;
        }
        job->T_out = Tcur;
        if (fp8Mega) {
            job->meta[0] = 1; job->meta[1] = C; job->meta[2] = C; job->meta[3] = T_in;
            job->meta[4] = Tcur; job->meta[5] = K; job->meta[6] = 1;
            for (int p = 0; p < 3; ++p) {
                job->meta[10 + p * 4 + 0] = pad1Arr[p];
                job->meta[10 + p * 4 + 1] = tmidArr[p];
                job->meta[10 + p * 4 + 2] = pad2Arr[p];
                job->meta[10 + p * 4 + 3] = toutArr[p];
            }
        } else {
            job->meta[0] = C; job->meta[1] = C; job->meta[2] = K; job->meta[3] = T_in; job->meta[4] = 3;
            for (int p = 0; p < 3; ++p) {
                job->meta[6 + p * 6 + 0] = tmidArr[p];
                job->meta[6 + p * 6 + 1] = pad1Arr[p];
                job->meta[6 + p * 6 + 2] = 2 * p + 1;
                job->meta[6 + p * 6 + 3] = toutArr[p];
                job->meta[6 + p * 6 + 4] = pad2Arr[p];
                job->meta[6 + p * 6 + 5] = skipArr[p];
            }
        }
        const int extraKey = (pad1Arr[0] & 0xFF) | ((skipArr[0] & 0xFF) << 8) |
                             ((pad1Arr[1] & 0xFF) << 16) | ((skipArr[1] & 0xFF) << 24);
        ResKey key{w1[0]->data, T_in, Tcur, extraKey};
        auto &slot = resJobs[key];
        if (!slot) slot = std::move(job);
        else { memcpy(slot->meta, job->meta, sizeof(job->meta)); }
        ResJob *jobPtr = slot.get();
        ggml_tensor *args[1] = {x};
        auto *node = ggml_custom_4d(ctx, GGML_TYPE_F32, jobPtr->T_out, C, 1, 1, args, 1,
                                    runResBlock, GGML_N_TASKS_MAX, jobPtr);
        ggml_set_name(node, "o55.npu_resblock");
        return node;
    }

    ggml_tensor *makeDirectConv(
        ggml_context *ctx, ggml_tensor *x, ggml_tensor *w, ggml_tensor *b, int stride, int dilation)
    {
        if (!ready || stride != 1 || dilation < 1 || !x || !w || !b ||
            x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
            x->nb[0] != 4 || x->ne[2] != 1 || x->ne[3] != 1) return nullptr;
        const int K = int(w->ne[0]), Cin = int(w->ne[1]), Cout = int(w->ne[2]);
        const int T_in = int(x->ne[0]);
        const int T_out = T_in - (K - 1) * dilation;
        const size_t bufCap = fp8Mega ? kBufCap9050 : kBufCap;
        const size_t wCap = fp8Mega ? kWCap9050 : kWCap;
        if (T_out <= 0 || Cin % 64 != 0 || Cout % 64 != 0 || Cin > 512 || Cout > 256 || K > 16) return nullptr;
        const int halo = (K - 1) * dilation;
        int tileOut = T_out;
        if (!fp8Mega) {
            if (size_t(1 + halo) * Cin > 32768u) return nullptr;
            if (size_t(T_in) * Cin > bufCap || size_t(T_out) * Cout > bufCap) return nullptr;
        } else {
            const int maxIn = int(bufCap / size_t(std::max(Cin, Cout)));
            const int maxTileOut = ((maxIn - halo) / 64) * 64;
            if (maxTileOut < 256) return nullptr;
            if (size_t(T_in) * Cin > bufCap || size_t(T_out) * Cout > bufCap) {
                tileOut = std::min(T_out, maxTileOut);
            }
            const int tileIn = tileOut + halo;
            if (size_t(tileIn + 64) * Cin > 3000000u) return nullptr;
            if (size_t(tileIn) * Cin > bufCap || size_t(tileOut) * Cout > bufCap) return nullptr;
        }
        if (size_t(K) * Cin * Cout > wCap) return nullptr;
        if (int64_t(T_out) * K * Cin * Cout < 2000000LL) return nullptr;

        auto job = std::make_unique<ConvJob>();
        job->npu = this;
        job->packed = &getPackedConv(w, b);
        job->Cin = Cin; job->Cout = Cout; job->K = K;
        job->T_in = T_in; job->T_out = T_out; job->pad = 0; job->dil = dilation; job->tileOut = tileOut;
        ResKey key{w->data, T_in, T_out, dilation};
        auto &slot = convJobs[key];
        if (!slot) slot = std::move(job);
        ConvJob *jobPtr = slot.get();
        ggml_tensor *args[1] = {x};
        auto *node = ggml_custom_4d(ctx, GGML_TYPE_F32, T_out, Cout, 1, 1, args, 1,
                                    runDirectConv, GGML_N_TASKS_MAX, jobPtr);
        ggml_set_name(node, "o55.npu_conv");
        return node;
    }
};

} // namespace o55
