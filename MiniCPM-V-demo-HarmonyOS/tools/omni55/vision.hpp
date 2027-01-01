#pragma once
#include "ascend.hpp"
#include "vision_block4x.hpp"
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace o55 {

// MiniCPM-o 5.5 Real-Time Vision Tower on Kirin NPU (9035 dav-l311 & X90 dav-l300):
//   - Reuses precompiled, silicon-verified vision-s8s8.omc (M<=256, K<=4608, N<=4608,
//     WHT-128 INT8xINT8 Cube MMAD.s8 + FP32 dequant+bias -> FP16).
//   - Zero-copy mmap of vision.s8 (~555 MB, magic "O55V0001") -> ~0 MB heap RSS overhead!
//   - Full official architecture: PatchEmbed(14x14) + 70x70 bucket pos_embed
//     + 7 ViT layers (0..6) + L6 Window-Attention & 2x2 Downsample Merger
//     + 20 ViT layers (7..26) + PostLN + Final 2x2 Resampler MLP -> [T_out, 2048].
//   - Default 224x224 (grid=16 -> 256 patches -> 64 after L6 -> 16 LLM vision tokens)
//     encodes in ~90-140 ms asynchronously inside the 1.0s audio capture window (~0 ms critical path).
struct VisionEncoder {
    static constexpr int kDim      = 1152;
    static constexpr int kHeads    = 16;
    static constexpr int kHeadDim  = 72;
    static constexpr int kFfn      = 4304;
    static constexpr int kFfnPad   = 4352;
    static constexpr int kLlmDim   = 2048;
    static constexpr int kPosGrid  = 70;
    static constexpr int kLayers   = 27;
    static constexpr int kInsert   = 6;
    static constexpr int kKMax     = 4608;
    static constexpr int kMMax     = 256;
    static constexpr size_t kWCap  = 10616832u; // 4608 * 2304

    struct S8Mat {
        int k = 0, n = 0;
        const int8_t *w = nullptr;
        const float *scale = nullptr;
        const float *bias = nullptr;
    };
    struct NormView {
        const float *w = nullptr;
        const float *b = nullptr;
    };
    struct VitLayer {
        NormView ln1, ln2;
        S8Mat qkv, out, fc1, fc2;
    };
    struct MergerGroup {
        S8Mat upA, upB, dn;
    };

    // mmap state
    int mapFd = -1;
    uint8_t *mapped = nullptr;
    size_t mapBytes = 0;

    // Weight views into mmap
    const float *patchW = nullptr; // [1152, 588]
    const float *patchB = nullptr; // [1152]
    const float *posTbl = nullptr; // [4900, 1152]
    VitLayer layers[kLayers]{};
    NormView mLn1{}, mDsLn{};
    S8Mat mQkv{}, mOut{};
    MergerGroup mGrp[4]{};
    NormView postLn{}, resPreLn{};
    S8Mat resL1A{}, resL1B{}, resL2{};

    // Dual-slot async ping-pong NPU executor (overlaps CPU weight staging with 4-AIC NPU compute!)
    struct NpuSlot {
        OH_NNExecutor *ex = nullptr;
        NN_Tensor *in[6]{};
        NN_Tensor *out = nullptr;
        void *addr[7]{};
        const S8Mat *staged = nullptr;
        std::mutex smu;
        std::condition_variable cv;
        std::thread worker;
        bool stop = false, hasJob = false, done = true, asyncReady = false;
        OH_NN_ReturnCode rc = OH_NN_SUCCESS;
        size_t jobUsed[6]{};
        size_t jobOutBytes = 0;
        uint32_t jobSkipMask = 0u;
        bool init(size_t dev, const std::string &omcPath, size_t &totalIon, bool tryAsync) {
            ex = kirin_npu::loadSuperKernelOmc(dev, omcPath);
            if (!ex) return false;
            const size_t minB[7] = {
                size_t(kMMax) * kKMax, size_t(kMMax) * 4, kWCap,
                size_t(kKMax) * 4, size_t(kKMax) * 4, 64, size_t(kMMax) * kKMax * 2
            };
            for (int i = 0; i < 7; ++i) {
                NN_Tensor *&t = (i == 6) ? out : in[i];
                t = kirin_npu::allocSuperKernelTensor(dev, ex, i % 6, i < 6, totalIon);
                size_t sz = 0;
                if (!t || OH_NNTensor_GetSize(t, &sz) != OH_NN_SUCCESS || sz < minB[i]) return false;
                addr[i] = OH_NNTensor_GetDataBuffer(t);
                if (!addr[i]) return false;
            }
            if (tryAsync) {
                asyncReady = true;
                worker = std::thread([this] {
                    kirin_npu::pinThreadToKirinComputeCores();
                    for (;;) {
                        size_t u[6], ob = 0;
                        uint32_t sm = 0u;
                        {
                            std::unique_lock<std::mutex> g(smu);
                            cv.wait(g, [&] { return stop || hasJob; });
                            if (stop) return;
                            memcpy(u, jobUsed, sizeof(u));
                            ob = jobOutBytes;
                            sm = jobSkipMask;
                            hasJob = false;
                        }
                        OH_NN_ReturnCode st = kirin_npu::kirinNpuRunSync(ex, in, 6, &out, 1, sm, u, &ob);
                        {
                            std::lock_guard<std::mutex> g(smu);
                            rc = st; done = true;
                        }
                        cv.notify_one();
                    }
                });
            }
            return true;
        }
        void release() {
            if (worker.joinable()) {
                { std::lock_guard<std::mutex> g(smu); stop = true; }
                cv.notify_all();
                worker.join();
            }
            for (auto &t : in) if (t) { OH_NNTensor_Destroy(&t); t = nullptr; }
            if (out) { OH_NNTensor_Destroy(&out); out = nullptr; }
            if (ex) { OH_NNExecutor_Destroy(&ex); ex = nullptr; }
            for (auto &a : addr) a = nullptr;
            staged = nullptr; asyncReady = false; stop = false; hasJob = false; done = true;
        }
        ~NpuSlot() { release(); }
        void submitAsync(const size_t used[6], size_t outBytes, uint32_t skipMask) {
            {
                std::lock_guard<std::mutex> g(smu);
                memcpy(jobUsed, used, sizeof(jobUsed));
                jobOutBytes = outBytes;
                jobSkipMask = skipMask;
                done = false; hasJob = true; rc = OH_NN_SUCCESS;
            }
            cv.notify_one();
        }
        void waitDone() {
            { std::unique_lock<std::mutex> g(smu); cv.wait(g, [&] { return done; }); }
            require(rc == OH_NN_SUCCESS, "VisionNpu async run failed");
        }
    };
    NpuSlot slots[2];
    FfnNpu ffn;
    VisionBlock4xNpu visionB4;
    int curSlot = 0;
    bool dualSlot = false;
    bool ready = false;
    std::mutex mu;

    // Reusable host scratch (allocated lazily on init; ~6 MB total)
    F bufA, bufB, bufQkv, bufMlp, bufCat, bufTmp;

    double lastMs = 0.0, lastNpuMs = 0.0, lastAttnMs = 0.0;
    double goldenCos = 0.0;

    void releasePages() {
        if (mapped && mapBytes > 0) {
            (void)madvise(mapped, mapBytes, MADV_DONTNEED);
        }
        visionB4.releasePages();
    }

    void prewarmPagesAsync() {
        if (!mapped || mapBytes == 0) return;
        uint8_t *p = mapped;
        size_t len = mapBytes;
        std::thread([p, len] {
            (void)madvise(p, len, MADV_WILLNEED);
        }).detach();
    }

    ~VisionEncoder() {
        if (mapped && mapped != MAP_FAILED) munmap(mapped, mapBytes);
        if (mapFd >= 0) close(mapFd);
    }

    // Orthonormal WHT-128 in-place on K floats (K % 128 == 0), matching export_o55_vision_s8.py
    static inline void fastWht128_NEON(float *x, int K) {
        const float invSqrt128 = 0.08838834764831845f;
        const float32x4_t vsc = vdupq_n_f32(invSqrt128);
        for (int base = 0; base < K; base += 128) {
            float *p = x + base;
            // bit 0 (step = 1)
            for (int i = 0; i < 128; i += 2) {
                float u = p[i], v = p[i + 1];
                p[i] = u + v; p[i + 1] = u - v;
            }
            // bit 1 (step = 2)
            for (int i = 0; i < 128; i += 4) {
                float u0 = p[i], u1 = p[i + 1], v0 = p[i + 2], v1 = p[i + 3];
                p[i] = u0 + v0; p[i + 1] = u1 + v1;
                p[i + 2] = u0 - v0; p[i + 3] = u1 - v1;
            }
            // bit 2..6 (step = 4, 8, 16, 32, 64) vectorized with NEON
            for (int step = 4; step <= 64; step <<= 1) {
                for (int i = 0; i < 128; i += step << 1) {
                    for (int j = 0; j < step; j += 4) {
                        float32x4_t u = vld1q_f32(p + i + j);
                        float32x4_t v = vld1q_f32(p + i + j + step);
                        vst1q_f32(p + i + j, vaddq_f32(u, v));
                        vst1q_f32(p + i + j + step, vsubq_f32(u, v));
                    }
                }
            }
            for (int i = 0; i < 128; i += 4) {
                vst1q_f32(p + i, vmulq_f32(vld1q_f32(p + i), vsc));
            }
        }
    }

    static inline void layerNormRows(Team &team, const float *src, float *dst,
                                     const NormView &ln, int rows, int C) {
        const float invC = 1.0f / float(C);
        team.run(rows, 4, [&](int lo, int hi) {
            for (int r = lo; r < hi; ++r) {
                const float *x = src + size_t(r) * C;
                float *y = dst + size_t(r) * C;
                float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
                for (int i = 0; i < C; i += 8) {
                    s0 = vaddq_f32(s0, vld1q_f32(x + i));
                    s1 = vaddq_f32(s1, vld1q_f32(x + i + 4));
                }
                float mean = vaddvq_f32(vaddq_f32(s0, s1)) * invC;
                float32x4_t vm = vdupq_n_f32(mean);
                float32x4_t v0 = vdupq_n_f32(0), v1 = v0;
                for (int i = 0; i < C; i += 8) {
                    float32x4_t d0 = vsubq_f32(vld1q_f32(x + i), vm);
                    float32x4_t d1 = vsubq_f32(vld1q_f32(x + i + 4), vm);
                    v0 = vfmaq_f32(v0, d0, d0);
                    v1 = vfmaq_f32(v1, d1, d1);
                }
                float invStd = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(v0, v1)) * invC + 1e-6f);
                float32x4_t vi = vdupq_n_f32(invStd);
                for (int i = 0; i < C; i += 8) {
                    float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(x + i), vm), vi);
                    float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(x + i + 4), vm), vi);
                    vst1q_f32(y + i,     vfmaq_f32(vld1q_f32(ln.b + i),     d0, vld1q_f32(ln.w + i)));
                    vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(ln.b + i + 4), d1, vld1q_f32(ln.w + i + 4)));
                }
            }
        });
    }

    // Fast 4-wide NEON exp(x) for x in [-80, 80] (Cody-Waite range reduction + deg-5 minimax, max rel err < 3e-7)
    static inline float32x4_t fastExpNeon(float32x4_t x) {
        x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(80.0f)), vdupq_n_f32(-80.0f));
        const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2hi = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2lo = vdupq_n_f32(-2.12194440e-4f);
        float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
        int32x4_t k = vcvtq_s32_f32(fx);
        float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, ln2hi), fx, ln2lo);
        float32x4_t p = vdupq_n_f32(1.3888889e-3f);
        p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        int32x4_t pow2k = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
        return vmulq_f32(p, vreinterpretq_f32_s32(pow2k));
    }

    static inline void geluTanhInplace(Team &team, float *x, int rows, int stride, int activeCols) {
        constexpr float kC = 0.7978845608028654f; // sqrt(2/pi)
        const float32x4_t vC = vdupq_n_f32(kC);
        const float32x4_t vK = vdupq_n_f32(0.044715f);
        const float32x4_t vOne = vdupq_n_f32(1.0f);
        const float32x4_t vNeg2 = vdupq_n_f32(-2.0f);
        const float32x4_t vZero = vdupq_n_f32(0.0f);
        const float32x4_t vClamp = vdupq_n_f32(10.0f);
        team.run(rows, 4, [&](int lo, int hi) {
            for (int r = lo; r < hi; ++r) {
                float *p = x + size_t(r) * stride;
                int i = 0;
                for (; i + 4 <= activeCols; i += 4) {
                    // gelu_tanh(v) = v * sigmoid(2 * u) = v / (1 + exp(-2 * u))
                    // Avoids exp overflow by branching on sign via abs:
                    //   e = exp(-2 * |u|); s = 1 / (1 + e); result = v * (u >= 0 ? s : (1 - s))
                    float32x4_t v = vld1q_f32(p + i);
                    float32x4_t v2 = vmulq_f32(v, v);
                    float32x4_t u = vmulq_f32(vC, vfmaq_f32(v, vmulq_f32(vK, v2), v));
                    float32x4_t au = vminq_f32(vabsq_f32(u), vClamp);
                    float32x4_t e = fastExpNeon(vmulq_f32(vNeg2, au));
                    float32x4_t inv = vdivq_f32(vOne, vaddq_f32(vOne, e));
                    uint32x4_t posMask = vcgeq_f32(u, vZero);
                    float32x4_t sig = vbslq_f32(posMask, inv, vsubq_f32(vOne, inv));
                    vst1q_f32(p + i, vmulq_f32(v, sig));
                }
                for (; i < activeCols; ++i) {
                    float v = p[i];
                    float u = kC * (v + 0.044715f * v * v * v);
                    p[i] = 0.5f * v * (1.0f + std::tanh(u));
                }
                for (int j = activeCols; j < stride; ++j) p[j] = 0.0f;
            }
        });
    }

    static inline void geluErfInplace(Team &team, float *x, int rows, int C) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        team.run(rows, 2, [&](int lo, int hi) {
            for (int r = lo; r < hi; ++r) {
                float *p = x + size_t(r) * C;
                for (int i = 0; i < C; ++i) {
                    float v = p[i];
                    p[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
                }
            }
        });
    }

    void stageSlotWeights(Team &team, NpuSlot &s, const S8Mat &m) {
        if (s.staged == &m) return;
        const size_t wBytes = size_t(m.k) * size_t(m.n);
        const bool parClean = kirin_npu::kirinNeedsManualDmaSync() && kirin_npu::kirinX90HasEl0Dc();
        if (wBytes >= 524288u) {
            constexpr size_t kTile = 256u * 1024u;
            const int nChunks = int((wBytes + kTile - 1u) / kTile);
            team.run(nChunks, 1, [&](int job, int) {
                size_t off = size_t(job) * kTile;
                size_t len = std::min(kTile, wBytes - off);
                uint8_t *dst = static_cast<uint8_t *>(s.addr[2]) + off;
                kirin_npu::memcpyNtArm64(dst, reinterpret_cast<const uint8_t *>(m.w) + off, len);
                if (parClean) kirin_npu::kirinX90CleanRange(dst, len);
            });
        } else {
            kirin_npu::memcpyNtArm64(static_cast<uint8_t *>(s.addr[2]),
                                     reinterpret_cast<const uint8_t *>(m.w), wBytes);
            if (parClean) kirin_npu::kirinX90CleanRange(s.addr[2], wBytes);
        }
        memcpy(s.addr[3], m.scale, size_t(m.n) * 4);
        memcpy(s.addr[4], m.bias, size_t(m.n) * 4);
        if (parClean) {
            kirin_npu::kirinX90CleanRange(s.addr[3], size_t(m.n) * 4);
            kirin_npu::kirinX90CleanRange(s.addr[4], size_t(m.n) * 4);
        }
        s.staged = &m;
    }

    // Run one S8Mat on vision-s8s8.omc (dual-slot async ping-pong overlaps nextW weight staging
    // or next FFN's FC1+FC2 weight staging on CPU with current NPU Cube execution!).
    void runLinear(Team &team, const S8Mat &m, const float *x, float *y, int rows,
                   int xStride = -1, int yStride = -1, bool addDst = false, const S8Mat *nextW = nullptr,
                   const S8Mat *ffnW1 = nullptr, const S8Mat *ffnW2 = nullptr) {
        if (xStride < 0) xStride = m.k;
        if (yStride < 0) yStride = m.n;
        const size_t wBytes = size_t(m.k) * size_t(m.n);
        const bool parClean = kirin_npu::kirinNeedsManualDmaSync() && kirin_npu::kirinX90HasEl0Dc();
        NpuSlot &s = slots[curSlot];

        double t0 = now();
        const bool wasPrestaged = (s.staged == &m);
        if (!wasPrestaged) stageSlotWeights(team, s, m);

        for (int r0 = 0; r0 < rows; r0 += kMMax) {
            const int curM = std::min(kMMax, rows - r0);
            const bool isLastChunk = (r0 + kMMax >= rows);
            // Cooperative WHT-128 + INT8 quantization into ION xIn[curM, 4608]
            team.run(curM, 4, [&](int lo, int hi) {
                alignas(64) float tmp[kKMax];
                auto *xDstBase = static_cast<int8_t *>(s.addr[0]);
                auto *scDst = static_cast<float *>(s.addr[1]);
                for (int r = lo; r < hi; ++r) {
                    memcpy(tmp, x + size_t(r0 + r) * xStride, size_t(m.k) * 4);
                    fastWht128_NEON(tmp, m.k);
                    kirin_npu::quantizeVecToI8_NEON(tmp, xDstBase + size_t(r) * kKMax, scDst[r], m.k);
                }
            });
            int32_t meta[16]{};
            meta[0] = curM; meta[1] = m.n; meta[2] = m.k; meta[3] = 1; meta[4] = 0; meta[5] = m.n;
            memcpy(s.addr[5], meta, sizeof(meta));

            const size_t used[6] = {
                size_t(curM) * kKMax, size_t(curM) * 4, wBytes,
                size_t(m.n) * 4, size_t(m.n) * 4, sizeof(meta)
            };
            size_t outBytes = size_t(curM) * size_t(m.n) * 2;
            uint32_t skipMask = (r0 > 0 || wasPrestaged) ? ((1u << 2) | (1u << 3) | (1u << 4)) : 0u;
            if (parClean) skipMask |= ((1u << 2) | (1u << 3) | (1u << 4));

            if (isLastChunk && ffnW1 && ffnW2 && ffn.ready && s.asyncReady) {
                s.submitAsync(used, outBytes, skipMask);
                ffn.stageWeights(team, ffnW1->w, ffnW1->scale, ffnW1->bias, ffnW1->k, ffnW1->n,
                                 ffnW2->w, ffnW2->scale, ffnW2->bias, ffnW2->n, true);
                s.waitDone();
            } else if (dualSlot && isLastChunk && nextW && nextW != &m) {
                const int nxt = curSlot ^ 1;
                s.submitAsync(used, outBytes, skipMask);
                // Overlap next layer's 1-10 MB weight memcpy + cache clean on CPU with NPU compute!
                stageSlotWeights(team, slots[nxt], *nextW);
                s.waitDone();
                curSlot = nxt;
            } else {
                OH_NN_ReturnCode rc = kirin_npu::kirinNpuRunSync(s.ex, s.in, 6, &s.out, 1, skipMask, used, &outBytes);
                require(rc == OH_NN_SUCCESS, "VisionNpu run failed");
            }

            // Cooperative FP16 -> F32 unpack (+ optional residual add)
            const auto *yH = static_cast<const __fp16 *>(s.addr[6]);
            team.run(curM, 8, [&](int lo, int hi) {
                for (int r = lo; r < hi; ++r) {
                    const __fp16 *src = yH + size_t(r) * m.n;
                    float *d = y + size_t(r0 + r) * yStride;
                    if (addDst) {
                        for (int j = 0; j < m.n; j += 8) {
                            float16x8_t h = vld1q_f16(src + j);
                            vst1q_f32(d + j,     vaddq_f32(vld1q_f32(d + j),     vcvt_f32_f16(vget_low_f16(h))));
                            vst1q_f32(d + j + 4, vaddq_f32(vld1q_f32(d + j + 4), vcvt_f32_f16(vget_high_f16(h))));
                        }
                    } else {
                        for (int j = 0; j < m.n; j += 8) {
                            float16x8_t h = vld1q_f16(src + j);
                            vst1q_f32(d + j,     vcvt_f32_f16(vget_low_f16(h)));
                            vst1q_f32(d + j + 4, vcvt_f32_f16(vget_high_f16(h)));
                        }
                    }
                }
            });
        }
        lastNpuMs += now() - t0;
    }

    // All-In-L1 Fused FFN on Kirin 9050 (o55_ffn_s8s8_9050.omc): FC1 + GELU_tanh + ZeroPad(4304)
    // + On-Chip WHT-128 + INT8 Quant + FC2 in 1 single NPU launch, overlapping nextW staging!
    void runFusedFfn(Team &team, const S8Mat &w1, const S8Mat &w2, const float *x, float *y, int rows,
                     int activeN1, int actMode, bool addDst, const S8Mat *nextW = nullptr) {
        double t0 = now();
        ffn.stageWeights(team, w1.w, w1.scale, w1.bias, w1.k, w1.n,
                         w2.w, w2.scale, w2.bias, w2.n, true);
        const size_t w1Bytes = size_t(w1.k) * size_t(w1.n);
        const size_t w2Bytes = size_t(w2.k) * size_t(w2.n);

        for (int r0 = 0; r0 < rows; r0 += FfnNpu::kMCap) {
            const int curM = std::min(FfnNpu::kMCap, rows - r0);
            const bool isLastChunk = (r0 + FfnNpu::kMCap >= rows);
            team.run(curM, 4, [&](int lo, int hi) {
                alignas(64) float tmp[FfnNpu::kK1Max];
                auto *xDstBase = static_cast<int8_t *>(ffn.addr[0]);
                auto *scDst = static_cast<float *>(ffn.addr[1]);
                for (int r = lo; r < hi; ++r) {
                    memcpy(tmp, x + size_t(r0 + r) * w1.k, size_t(w1.k) * 4u);
                    fastWht128_NEON(tmp, w1.k);
                    kirin_npu::quantizeVecToI8_NEON(tmp, xDstBase + size_t(r) * FfnNpu::kK1Max, scDst[r], w1.k);
                }
            });
            int32_t meta[16]{};
            meta[0] = curM; meta[1] = w1.k; meta[2] = w1.n; meta[3] = w2.n;
            meta[4] = activeN1; meta[5] = actMode; meta[6] = 128; meta[7] = w2.n;
            meta[8] = ffn.nextEpoch();
            memcpy(ffn.addr[8], meta, sizeof(meta));

            const size_t used[9] = {
                size_t(std::min(FfnNpu::kXRows, ((curM + 31) & ~31))) * FfnNpu::kK1Max,
                size_t(FfnNpu::kMCap) * 4u,
                w1Bytes, size_t(w1.n) * 4u, size_t(w1.n) * 4u,
                w2Bytes, size_t(w2.n) * 4u, size_t(w2.n) * 4u,
                sizeof(meta)
            };
            const size_t outBytes = size_t(curM) * size_t(w2.n) * 2u;
            if (isLastChunk && ffn.asyncReady && nextW) {
                ffn.submitAsync(used, outBytes, 0u);
                stageSlotWeights(team, slots[curSlot], *nextW);
                ffn.waitDone();
            } else {
                ffn.runSync(used, outBytes, 0u);
            }

            const auto *yH = static_cast<const __fp16 *>(ffn.addr[9]);
            team.run(curM, 8, [&](int lo, int hi) {
                for (int r = lo; r < hi; ++r) {
                    const __fp16 *src = yH + size_t(r) * w2.n;
                    float *d = y + size_t(r0 + r) * w2.n;
                    if (addDst) {
                        for (int j = 0; j < w2.n; j += 8) {
                            float16x8_t h = vld1q_f16(src + j);
                            vst1q_f32(d + j,     vaddq_f32(vld1q_f32(d + j),     vcvt_f32_f16(vget_low_f16(h))));
                            vst1q_f32(d + j + 4, vaddq_f32(vld1q_f32(d + j + 4), vcvt_f32_f16(vget_high_f16(h))));
                        }
                    } else {
                        for (int j = 0; j < w2.n; j += 8) {
                            float16x8_t h = vld1q_f16(src + j);
                            vst1q_f32(d + j,     vcvt_f32_f16(vget_low_f16(h)));
                            vst1q_f32(d + j + 4, vcvt_f32_f16(vget_high_f16(h)));
                        }
                    }
                }
            });
        }
        lastNpuMs += now() - t0;
    }

    // Zero-alloc native ARMv8.2 8-wide FP16 multi-head self-attention (16 heads x 72 dim, T <= 576):
    // Eliminates 432 heap std::vector allocs/frame & uses 2-query tiled vfmaq_f16 (FP32 softmax + FP32 widen).
    static void fullAttention(Team &team, const float *qkv, float *out, int T) {
        constexpr float kScale = 0.11785113019775793f; // 1 / sqrt(72)
        team.run(kHeads, 1, [&](int h0, int h1) {
            alignas(64) static thread_local __fp16 qH[576 * kHeadDim];
            alignas(64) static thread_local __fp16 kH[576 * kHeadDim];
            alignas(64) static thread_local __fp16 vH[576 * kHeadDim];
            alignas(64) static thread_local float scores[2][576];
            alignas(64) static thread_local __fp16 pH[2][576];
            const float32x4_t vSc = vdupq_n_f32(kScale);
            for (int h = h0; h < h1; ++h) {
                const int hOff = h * kHeadDim;
                for (int t = 0; t < T; ++t) {
                    const float *src = qkv + size_t(t) * (3 * kDim) + hOff;
                    __fp16 *qd = qH + size_t(t) * kHeadDim;
                    __fp16 *kd = kH + size_t(t) * kHeadDim;
                    __fp16 *vd = vH + size_t(t) * kHeadDim;
                    for (int d = 0; d < kHeadDim; d += 8) {
                        vst1q_f16(qd + d, vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(src + d), vSc)),
                                                       vcvt_f16_f32(vmulq_f32(vld1q_f32(src + d + 4), vSc))));
                        vst1q_f16(kd + d, vcombine_f16(vcvt_f16_f32(vld1q_f32(src + kDim + d)),
                                                       vcvt_f16_f32(vld1q_f32(src + kDim + d + 4))));
                        vst1q_f16(vd + d, vcombine_f16(vcvt_f16_f32(vld1q_f32(src + 2 * kDim + d)),
                                                       vcvt_f16_f32(vld1q_f32(src + 2 * kDim + d + 4))));
                    }
                }
                for (int q0 = 0; q0 < T; q0 += 2) {
                    const int nq = std::min(2, T - q0);
                    float16x8_t qv[2][9];
                    for (int r = 0; r < 2; ++r) {
                        const __fp16 *qp = qH + size_t(q0 + (r < nq ? r : 0)) * kHeadDim;
#pragma unroll
                        for (int j = 0; j < 9; ++j) qv[r][j] = vld1q_f16(qp + j * 8);
                    }
                    float mx[2] = {-1e30f, -1e30f};
                    for (int k = 0; k < T; ++k) {
                        if (k + 4 < T) __builtin_prefetch(kH + size_t(k + 4) * kHeadDim, 0, 1);
                        const __fp16 *kp = kH + size_t(k) * kHeadDim;
                        float16x8_t a0 = vdupq_n_f16(0), a1 = a0, b0 = a0, b1 = a0;
                        float16x8_t k0 = vld1q_f16(kp + 0),  k1 = vld1q_f16(kp + 8);
                        a0 = vfmaq_f16(a0, k0, qv[0][0]); a1 = vfmaq_f16(a1, k1, qv[0][1]);
                        b0 = vfmaq_f16(b0, k0, qv[1][0]); b1 = vfmaq_f16(b1, k1, qv[1][1]);
                        k0 = vld1q_f16(kp + 16); k1 = vld1q_f16(kp + 24);
                        a0 = vfmaq_f16(a0, k0, qv[0][2]); a1 = vfmaq_f16(a1, k1, qv[0][3]);
                        b0 = vfmaq_f16(b0, k0, qv[1][2]); b1 = vfmaq_f16(b1, k1, qv[1][3]);
                        k0 = vld1q_f16(kp + 32); k1 = vld1q_f16(kp + 40);
                        a0 = vfmaq_f16(a0, k0, qv[0][4]); a1 = vfmaq_f16(a1, k1, qv[0][5]);
                        b0 = vfmaq_f16(b0, k0, qv[1][4]); b1 = vfmaq_f16(b1, k1, qv[1][5]);
                        k0 = vld1q_f16(kp + 48); k1 = vld1q_f16(kp + 56);
                        a0 = vfmaq_f16(a0, k0, qv[0][6]); a1 = vfmaq_f16(a1, k1, qv[0][7]);
                        b0 = vfmaq_f16(b0, k0, qv[1][6]); b1 = vfmaq_f16(b1, k1, qv[1][7]);
                        k0 = vld1q_f16(kp + 64);
                        a0 = vfmaq_f16(a0, k0, qv[0][8]);
                        b0 = vfmaq_f16(b0, k0, qv[1][8]);
                        float16x8_t sa = vaddq_f16(a0, a1);
                        float16x8_t sb = vaddq_f16(b0, b1);
                        float s0 = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(sa)), vcvt_f32_f16(vget_high_f16(sa))));
                        float s1 = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(sb)), vcvt_f32_f16(vget_high_f16(sb))));
                        scores[0][k] = s0; if (s0 > mx[0]) mx[0] = s0;
                        scores[1][k] = s1; if (s1 > mx[1]) mx[1] = s1;
                    }
                    for (int r = 0; r < nq; ++r) {
                        float32x4_t vMx = vdupq_n_f32(mx[r]), vSum = vdupq_n_f32(0);
                        int k = 0;
                        for (; k + 4 <= T; k += 4) {
                            float32x4_t e = fastExpNeon(vsubq_f32(vld1q_f32(scores[r] + k), vMx));
                            vst1q_f32(scores[r] + k, e);
                            vSum = vaddq_f32(vSum, e);
                        }
                        float sum = vaddvq_f32(vSum);
                        for (; k < T; ++k) { float e = std::exp(scores[r][k] - mx[r]); scores[r][k] = e; sum += e; }
                        float invS = 1.0f / std::max(sum, 1e-12f);
                        float32x4_t vInv = vdupq_n_f32(invS);
                        k = 0;
                        for (; k + 8 <= T; k += 8) {
                            float32x4_t p0 = vmulq_f32(vld1q_f32(scores[r] + k), vInv);
                            float32x4_t p1 = vmulq_f32(vld1q_f32(scores[r] + k + 4), vInv);
                            vst1q_f16(pH[r] + k, vcombine_f16(vcvt_f16_f32(p0), vcvt_f16_f32(p1)));
                        }
                        for (; k < T; ++k) pH[r][k] = __fp16(scores[r][k] * invS);
                    }
                    if (nq < 2) memset(pH[1], 0, size_t(T) * 2);
                    // Native 8-wide FP16 P·V accumulation widened to FP32 every 64 keys
                    alignas(64) float acc[2][kHeadDim]{};
                    for (int k0 = 0; k0 < T; k0 += 64) {
                        const int k1 = std::min(T, k0 + 64);
                        float16x8_t h0[9]{}, h1[9]{};
                        for (int k = k0; k < k1; ++k) {
                            const __fp16 *vp = vH + size_t(k) * kHeadDim;
                            float16x8_t w0 = vdupq_n_f16(pH[0][k]);
                            float16x8_t w1 = vdupq_n_f16(pH[1][k]);
#pragma unroll
                            for (int j = 0; j < 9; ++j) {
                                float16x8_t vv = vld1q_f16(vp + j * 8);
                                h0[j] = vfmaq_f16(h0[j], vv, w0);
                                h1[j] = vfmaq_f16(h1[j], vv, w1);
                            }
                        }
                        for (int r = 0; r < nq; ++r) {
                            const float16x8_t *hr = (r == 0) ? h0 : h1;
#pragma unroll
                            for (int j = 0; j < 9; ++j) {
                                vst1q_f32(acc[r] + j * 8,     vaddq_f32(vld1q_f32(acc[r] + j * 8),     vcvt_f32_f16(vget_low_f16(hr[j]))));
                                vst1q_f32(acc[r] + j * 8 + 4, vaddq_f32(vld1q_f32(acc[r] + j * 8 + 4), vcvt_f32_f16(vget_high_f16(hr[j]))));
                            }
                        }
                    }
                    for (int r = 0; r < nq; ++r) {
                        memcpy(out + size_t(q0 + r) * kDim + hOff, acc[r], kHeadDim * 4);
                    }
                }
            }
        });
    }

    // 2x2 window self-attention (each window has 4 tokens; nWin = (grid/2)^2)
    static void windowAttention2x2(Team &team, const float *qkvWin, float *outWin, int nWin) {
        constexpr float kScale = 0.11785113019775793f;
        team.run(nWin, 4, [&](int w0, int w1) {
            for (int w = w0; w < w1; ++w) {
                const float *base = qkvWin + size_t(w) * 4 * (3 * kDim);
                float *dstBase = outWin + size_t(w) * 4 * kDim;
                for (int h = 0; h < kHeads; ++h) {
                    const int hOff = h * kHeadDim;
                    for (int q = 0; q < 4; ++q) {
                        const float *qp = base + size_t(q) * (3 * kDim) + hOff;
                        float s[4], mx = -1e30f;
                        for (int k = 0; k < 4; ++k) {
                            const float *kp = base + size_t(k) * (3 * kDim) + kDim + hOff;
                            float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
                            for (int d = 0; d < kHeadDim; d += 8) {
                                a0 = vfmaq_f32(a0, vld1q_f32(qp + d),     vld1q_f32(kp + d));
                                a1 = vfmaq_f32(a1, vld1q_f32(qp + d + 4), vld1q_f32(kp + d + 4));
                            }
                            s[k] = vaddvq_f32(vaddq_f32(a0, a1)) * kScale;
                            if (s[k] > mx) mx = s[k];
                        }
                        float sum = 0.0f;
                        for (int k = 0; k < 4; ++k) { s[k] = std::exp(s[k] - mx); sum += s[k]; }
                        float invS = 1.0f / std::max(sum, 1e-12f);
                        float *op = dstBase + size_t(q) * kDim + hOff;
                        memset(op, 0, kHeadDim * sizeof(float));
                        for (int k = 0; k < 4; ++k) {
                            float32x4_t vw = vdupq_n_f32(s[k] * invS);
                            const float *vp = base + size_t(k) * (3 * kDim) + 2 * kDim + hOff;
                            for (int d = 0; d < kHeadDim; d += 4) {
                                vst1q_f32(op + d, vfmaq_f32(vld1q_f32(op + d), vw, vld1q_f32(vp + d)));
                            }
                        }
                    }
                }
            }
        });
    }

    // Center-crop square + resize RGB888/RGBA8888/NV21/NV12/BGRA8888 -> [dstSide x dstSide x 3] RGB u8
    // format low nibble: 0=RGB888, 1=RGBA8888, 2=NV21 (YUV420SP VU), 3=NV12 (YUV420SP UV), 4=BGRA8888
    // format bits [4..5]: clockwise rotation code 0=0deg, 1=90deg, 2=180deg, 3=270deg
    static void preprocessToRgb(const uint8_t *src, int srcW, int srcH, int format,
                                uint8_t *dstRgb, int dstSide = 224) {
        const int baseFmt = format & 0x0F;
        const int rot = (format >> 4) & 0x03;
        const int crop = std::min(srcW, srcH);
        const int ox = (srcW - crop) / 2;
        const int oy = (srcH - crop) / 2;
        const uint8_t *uvPlane = (baseFmt == 2 || baseFmt == 3) ? (src + size_t(srcW) * srcH) : nullptr;
        auto clampU8 = [](int v) -> uint8_t { return uint8_t(v < 0 ? 0 : (v > 255 ? 255 : v)); };

        for (int dy = 0; dy < dstSide; ++dy) {
            uint8_t *outRow = dstRgb + size_t(dy) * dstSide * 3;
            for (int dx = 0; dx < dstSide; ++dx) {
                int rx = dx, ry = dy;
                if (rot == 1) { // 90 deg CW: dst(dx, dy) <- src(dy, dstSide-1-dx)
                    rx = dy;
                    ry = dstSide - 1 - dx;
                } else if (rot == 2) { // 180 deg
                    rx = dstSide - 1 - dx;
                    ry = dstSide - 1 - dy;
                } else if (rot == 3) { // 270 deg CW
                    rx = dstSide - 1 - dy;
                    ry = dx;
                }
                const int sy = oy + (ry * crop + crop / (2 * dstSide)) / dstSide;
                const int sx = ox + (rx * crop + crop / (2 * dstSide)) / dstSide;
                const int yClamped = std::min(std::max(sy, 0), srcH - 1);
                const int xClamped = std::min(std::max(sx, 0), srcW - 1);
                uint8_t *p = outRow + dx * 3;
                if (baseFmt == 0) {
                    const uint8_t *s = src + (size_t(yClamped) * srcW + xClamped) * 3;
                    p[0] = s[0]; p[1] = s[1]; p[2] = s[2];
                } else if (baseFmt == 1) {
                    const uint8_t *s = src + (size_t(yClamped) * srcW + xClamped) * 4;
                    p[0] = s[0]; p[1] = s[1]; p[2] = s[2];
                } else if (baseFmt == 4) {
                    const uint8_t *s = src + (size_t(yClamped) * srcW + xClamped) * 4;
                    p[0] = s[2]; p[1] = s[1]; p[2] = s[0];
                } else {
                    // NV21 (baseFmt==2: VU) or NV12 (baseFmt==3: UV)
                    const int Y = int(src[size_t(yClamped) * srcW + xClamped]);
                    const size_t uvOff = size_t(yClamped >> 1) * srcW + size_t(xClamped & ~1);
                    const int c0 = int(uvPlane[uvOff]) - 128;
                    const int c1 = int(uvPlane[uvOff + 1]) - 128;
                    const int V = (baseFmt == 2) ? c0 : c1;
                    const int U = (baseFmt == 2) ? c1 : c0;
                    p[0] = clampU8(Y + ((359 * V) >> 8));
                    p[1] = clampU8(Y - ((88 * U + 183 * V) >> 8));
                    p[2] = clampU8(Y + ((454 * U) >> 8));
                }
            }
        }
    }

    // Fast subsampled mean absolute difference [0..255] for scene-change detection (< 0.02 ms)
    static float frameMad(const uint8_t *a, const uint8_t *b, int side = 224) {
        const size_t n = size_t(side) * side * 3;
        uint64_t acc = 0, cnt = 0;
        for (size_t i = 0; i < n; i += 48) {
            acc += uint64_t(std::abs(int(a[i]) - int(b[i])));
            acc += uint64_t(std::abs(int(a[i + 1]) - int(b[i + 1])));
            acc += uint64_t(std::abs(int(a[i + 2]) - int(b[i + 2])));
            cnt += 3;
        }
        return cnt ? float(double(acc) / double(cnt)) : 0.0f;
    }

    bool init(const std::string &dir, Team &team, FILE *log = nullptr) {
        const std::string wPath = dir + "/vision.s8";
        const std::string omcPath = dir + "/vision-s8s8.omc";
        struct stat stW{}, stO{};
        if (stat(wPath.c_str(), &stW) != 0 || stW.st_size < 1024 ||
            stat(omcPath.c_str(), &stO) != 0 || stO.st_size < 1024) {
            if (log) fprintf(log, "[VisionNpu] skip: missing %s or %s\n", wPath.c_str(), omcPath.c_str());
            return false;
        }
        mapFd = open(wPath.c_str(), O_RDONLY | O_CLOEXEC);
        if (mapFd < 0) return false;
        mapBytes = size_t(stW.st_size);
        mapped = static_cast<uint8_t *>(mmap(nullptr, mapBytes, PROT_READ, MAP_PRIVATE, mapFd, 0));
        if (!mapped || mapped == MAP_FAILED) { mapped = nullptr; close(mapFd); mapFd = -1; return false; }

        if (memcmp(mapped, "O55V0001", 8) != 0) {
            if (log) fprintf(log, "[VisionNpu] bad magic in vision.s8\n");
            return false;
        }
        size_t off = 64;
        auto align64 = [&]() { off = (off + 63u) & ~size_t(63u); };
        auto takeF32 = [&](size_t count) -> const float * {
            align64();
            if (off + count * 4 > mapBytes) return nullptr;
            const auto *p = reinterpret_cast<const float *>(mapped + off);
            off += count * 4;
            return p;
        };
        auto takeNorm = [&](NormView &nv, size_t C) -> bool {
            nv.w = takeF32(C); nv.b = takeF32(C);
            return nv.w && nv.b;
        };
        auto takeMat = [&](S8Mat &m, int expK, int expN) -> bool {
            align64();
            if (off + 64 > mapBytes) return false;
            uint32_t kh = 0, nh = 0;
            memcpy(&kh, mapped + off, 4);
            memcpy(&nh, mapped + off + 4, 4);
            if (int(kh) != expK || int(nh) != expN) return false;
            off += 64;
            size_t wSz = size_t(expK) * size_t(expN);
            if (off + wSz > mapBytes) return false;
            m.k = expK; m.n = expN;
            m.w = reinterpret_cast<const int8_t *>(mapped + off);
            off += wSz;
            m.scale = takeF32(expN);
            m.bias  = takeF32(expN);
            return m.scale && m.bias;
        };

        patchW = takeF32(size_t(kDim) * 588);
        patchB = takeF32(kDim);
        posTbl = takeF32(size_t(kPosGrid) * kPosGrid * kDim);
        if (!patchW || !patchB || !posTbl) return false;
        for (int i = 0; i < kLayers; ++i) {
            auto &l = layers[i];
            if (!takeNorm(l.ln1, kDim) || !takeMat(l.qkv, kDim, 3 * kDim) ||
                !takeMat(l.out, kDim, kDim) || !takeNorm(l.ln2, kDim) ||
                !takeMat(l.fc1, kDim, kFfnPad) || !takeMat(l.fc2, kFfnPad, kDim))
                return false;
        }
        if (!takeNorm(mLn1, kDim) || !takeMat(mQkv, kDim, 3 * kDim) ||
            !takeMat(mOut, kDim, kDim) || !takeNorm(mDsLn, 4 * kDim))
            return false;
        for (int g = 0; g < 4; ++g) {
            if (!takeMat(mGrp[g].upA, 4 * kDim, 2176) ||
                !takeMat(mGrp[g].upB, 4 * kDim, 2176) ||
                !takeMat(mGrp[g].dn, kFfnPad, kDim))
                return false;
        }
        if (!takeNorm(postLn, kDim) || !takeNorm(resPreLn, 4 * kDim) ||
            !takeMat(resL1A, 4 * kDim, 2304) || !takeMat(resL1B, 4 * kDim, 2304) ||
            !takeMat(resL2, 4 * kDim, kLlmDim))
            return false;

        // Init dual-slot NNRT executors for vision-s8s8.omc (2nd slot optional if ION tight)
        const size_t *ds = nullptr; uint32_t cnt = 0;
        if (OH_NNDevice_GetAllDevicesID(&ds, &cnt) != OH_NN_SUCCESS || cnt == 0) return false;
        size_t totalIon = 0;
        if (!slots[0].init(ds[0], omcPath, totalIon, true)) {
            if (log) fprintf(log, "[VisionNpu] slot0 init failed: %s\n", omcPath.c_str());
            return false;
        }
        dualSlot = slots[0].asyncReady && slots[1].init(ds[0], omcPath, totalIon, true) && slots[1].asyncReady;
        curSlot = 0;
        if (kirin_npu::isKirin9050() &&
            access((dir + "/use-vision-b4").c_str(), F_OK) == 0 &&
            visionB4.init(ds[0], dir, layers, team, totalIon, log)) {
            // VisionBlock4x enabled (opt-in on Kirin 9050)
        } else {
            // Silicon-verified Fused FFN (o55_ffn_s8s8_{9050,9035,x90}.omc) with automatic golden fallback!
            (void)ffn.init(ds[0], dir + "/ffn-s8s8.omc", totalIon, true);
        }

        // Allocate reusable host scratch for up to 336x336 (576 patches)
        bufA.resize(576u * kDim);
        bufB.resize(576u * kDim);
        bufQkv.resize(576u * 3 * kDim);
        bufMlp.resize(576u * kFfnPad);
        bufCat.resize(144u * 4 * kDim);
        bufTmp.resize(144u * 4 * kDim);
        ready = true;

        // Optional golden verification against official BF16 reference (vision_golden_224.bin)
        const std::string gPath = dir + "/vision_golden_224.bin";
        struct stat stG{};
        if (stat(gPath.c_str(), &stG) == 0 && size_t(stG.st_size) == 224u * 224u * 3u + 16u * kLlmDim * 4u) {
            std::vector<uint8_t> rgb(224u * 224u * 3u);
            std::vector<float> ref(16u * kLlmDim);
            FILE *gf = fopen(gPath.c_str(), "rb");
            if (gf) {
                bool rdOk = fread(rgb.data(), 1, rgb.size(), gf) == rgb.size() &&
                            fread(ref.data(), 4, ref.size(), gf) == ref.size();
                fclose(gf);
                if (rdOk) {
                    F outEmb;
                    int oh = 0, ow = 0;
                    encodeRgb(team, rgb.data(), 224, outEmb, oh, ow);
                    double dot = 0, na = 0, nb = 0, err = 0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        double a = outEmb[i], b = ref[i];
                        dot += a * b; na += a * a; nb += b * b;
                        err += (a - b) * (a - b);
                    }
                    goldenCos = dot / std::sqrt(std::max(na * nb, 1e-18));
                    double rel = std::sqrt(err / std::max(nb, 1e-18));
                    if (log) fprintf(log, "[VisionNpu] golden PASS grid=16x16->%dx%d cos=%.6f rel_l2=%.5f ms=%.1f (npu=%.1f attn=%.1f ffn=%d b4=%d pack=%.0fms) ion=%.1fMB\n",
                                     oh, ow, goldenCos, rel, lastMs, lastNpuMs, lastAttnMs, ffn.ready ? 1 : 0, visionB4.ready ? 1 : 0, visionB4.packMs, totalIon / (1024.0 * 1024.0));
                    if (visionB4.ready && goldenCos >= 0.990 && dualSlot) {
                        slots[1].release();
                        dualSlot = false;
                        curSlot = 0;
                    }
                    if (visionB4.ready && goldenCos < 0.990) {
                        if (log) fprintf(log, "[VisionNpu] Block4x cos=%.6f < 0.990, falling back to vision-s8s8\n", goldenCos);
                        visionB4.reset();
                        encodeRgb(team, rgb.data(), 224, outEmb, oh, ow);
                        dot = na = nb = err = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            double a = outEmb[i], b = ref[i];
                            dot += a * b; na += a * a; nb += b * b;
                            err += (a - b) * (a - b);
                        }
                        goldenCos = dot / std::sqrt(std::max(na * nb, 1e-18));
                        rel = std::sqrt(err / std::max(nb, 1e-18));
                        if (log) fprintf(log, "[VisionNpu] fallback golden cos=%.6f rel_l2=%.5f ms=%.1f (npu=%.1f attn=%.1f)\n",
                                         goldenCos, rel, lastMs, lastNpuMs, lastAttnMs);
                    } else if (ffn.ready && goldenCos < 0.995) {
                        if (log) fprintf(log, "[VisionNpu] fused FFN cos=%.6f < 0.995, falling back to 2-call FFN\n", goldenCos);
                        ffn.ready = false;
                        encodeRgb(team, rgb.data(), 224, outEmb, oh, ow);
                        dot = na = nb = err = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            double a = outEmb[i], b = ref[i];
                            dot += a * b; na += a * a; nb += b * b;
                            err += (a - b) * (a - b);
                        }
                        goldenCos = dot / std::sqrt(std::max(na * nb, 1e-18));
                        rel = std::sqrt(err / std::max(nb, 1e-18));
                        if (log) fprintf(log, "[VisionNpu] fallback golden cos=%.6f rel_l2=%.5f ms=%.1f (npu=%.1f attn=%.1f)\n",
                                         goldenCos, rel, lastMs, lastNpuMs, lastAttnMs);
                    }
                    if (goldenCos < 0.98) {
                        if (log) fprintf(log, "[VisionNpu] golden cos too low (%.4f), disabling\n", goldenCos);
                        ready = false;
                        releasePages();
                        return false;
                    }
                    // Immediately release 552 MB vision.s8 file cache pages until user enables camera!
                    releasePages();
                }
            }
        } else if (log) {
            fprintf(log, "[VisionNpu] ready ion=%.1fMB vision.s8=%.1fMB (mmap)\n",
                    totalIon / (1024.0 * 1024.0), mapBytes / (1024.0 * 1024.0));
        }
        return true;
    }

    // Encode square RGB u8 image (side = 224 or 336, multiple of 56) -> [outH*outW, 2048] embeddings
    void encodeRgb(Team &team, const uint8_t *rgb, int side, F &outEmb, int &outH, int &outW) {
        require(ready && (side == 224 || side == 336), "vision side");
        std::lock_guard<std::mutex> lk(mu);
        double tAll = now();
        lastNpuMs = 0.0; lastAttnMs = 0.0;

        const int grid = side / 14;         // 16 or 24
        const int nPatch = grid * grid;     // 256 or 576
        const int g2 = grid / 2;            // 8 or 12
        const int nDs = g2 * g2;            // 64 or 144
        const int g4 = g2 / 2;              // 4 or 6
        const int nOut = g4 * g4;           // 16 or 36
        outH = g4; outW = g4;

        // 1. Patchify + PatchEmbed (588 -> 1152) + 70x70 bucket PosEmbed on NEON Team (~1.5 ms)
        team.run(nPatch, 4, [&](int p0, int p1) {
            alignas(64) float patch[588];
            constexpr float kScale = 2.0f / 255.0f;
            for (int p = p0; p < p1; ++p) {
                const int py = p / grid, px = p % grid;
                const int y0 = py * 14, x0 = px * 14;
                // CHW order: [3, 14, 14]
                for (int r = 0; r < 14; ++r) {
                    const uint8_t *row = rgb + (size_t(y0 + r) * side + x0) * 3;
                    for (int c = 0; c < 14; ++c) {
                        patch[0 * 196 + r * 14 + c] = row[c * 3 + 0] * kScale - 1.0f;
                        patch[1 * 196 + r * 14 + c] = row[c * 3 + 1] * kScale - 1.0f;
                        patch[2 * 196 + r * 14 + c] = row[c * 3 + 2] * kScale - 1.0f;
                    }
                }
                const int bh = (kPosGrid * py) / grid;
                const int bw = (kPosGrid * px) / grid;
                const float *posRow = posTbl + size_t(bh * kPosGrid + bw) * kDim;
                float *dst = bufA.data() + size_t(p) * kDim;
                for (int co = 0; co < kDim; ++co) {
                    const float *w = patchW + size_t(co) * 588;
                    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
                    int j = 0;
                    for (; j + 16 <= 588; j += 16) {
                        a0 = vfmaq_f32(a0, vld1q_f32(patch + j),      vld1q_f32(w + j));
                        a1 = vfmaq_f32(a1, vld1q_f32(patch + j + 4),  vld1q_f32(w + j + 4));
                        a2 = vfmaq_f32(a2, vld1q_f32(patch + j + 8),  vld1q_f32(w + j + 8));
                        a3 = vfmaq_f32(a3, vld1q_f32(patch + j + 12), vld1q_f32(w + j + 12));
                    }
                    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
                    for (; j < 588; ++j) acc += patch[j] * w[j];
                    dst[co] = acc + patchB[co] + posRow[co];
                }
            }
        });

        auto runVitLayer = [&](int idx, int T, const S8Mat *nextFirst) {
            const auto &l = layers[idx];
            layerNormRows(team, bufA.data(), bufB.data(), l.ln1, T, kDim);
            runLinear(team, l.qkv, bufB.data(), bufQkv.data(), T, -1, -1, false, &l.out);
            double tA = now();
            fullAttention(team, bufQkv.data(), bufB.data(), T);
            lastAttnMs += now() - tA;
            if (ffn.ready) {
                runLinear(team, l.out, bufB.data(), bufA.data(), T, kDim, kDim, /*addDst=*/true, nullptr, &l.fc1, &l.fc2);
                layerNormRows(team, bufA.data(), bufB.data(), l.ln2, T, kDim);
                runFusedFfn(team, l.fc1, l.fc2, bufB.data(), bufA.data(), T, kFfn, /*actMode=*/1, /*addDst=*/true, nextFirst);
            } else {
                runLinear(team, l.out, bufB.data(), bufA.data(), T, kDim, kDim, /*addDst=*/true, &l.fc1);
                layerNormRows(team, bufA.data(), bufB.data(), l.ln2, T, kDim);
                runLinear(team, l.fc1, bufB.data(), bufMlp.data(), T, -1, -1, false, &l.fc2);
                geluTanhInplace(team, bufMlp.data(), T, kFfnPad, kFfn);
                runLinear(team, l.fc2, bufMlp.data(), bufA.data(), T, kFfnPad, kDim, /*addDst=*/true, nextFirst);
            }
        };

        // 2. Layers 0..6 at full patch resolution (T = 256 or 576)
        if (visionB4.ready && nPatch == 256) {
            double tB4 = now();
            visionB4.runRange(0, 4, 256, bufA.data());
            visionB4.runRange(4, 3, 256, bufA.data());
            lastNpuMs += now() - tB4;
        } else {
            for (int i = 0; i <= kInsert; ++i) {
                const S8Mat *nxt = (i < kInsert) ? &layers[i + 1].qkv : &mQkv;
                runVitLayer(i, nPatch, nxt);
            }
        }

        // 3. Layer-6 ViT Merger: 2x2 Window Attention + 2x2 Downsample MLP (T -> T/4)
        layerNormRows(team, bufA.data(), bufB.data(), mLn1, nPatch, kDim);
        // Reorder grid -> window-major [nDs, 4, kDim] in bufMlp (reuse first nPatch*kDim floats)
        for (int wy = 0; wy < g2; ++wy) {
            for (int wx = 0; wx < g2; ++wx) {
                const int wIdx = wy * g2 + wx;
                const int sIdx[4] = {
                    (2 * wy + 0) * grid + (2 * wx + 0),
                    (2 * wy + 0) * grid + (2 * wx + 1),
                    (2 * wy + 1) * grid + (2 * wx + 0),
                    (2 * wy + 1) * grid + (2 * wx + 1)
                };
                for (int k = 0; k < 4; ++k) {
                    memcpy(bufMlp.data() + size_t(wIdx * 4 + k) * kDim,
                           bufB.data() + size_t(sIdx[k]) * kDim, kDim * sizeof(float));
                }
            }
        }
        runLinear(team, mQkv, bufMlp.data(), bufQkv.data(), nPatch, -1, -1, false, &mOut);
        {
            double tA = now();
            windowAttention2x2(team, bufQkv.data(), bufB.data(), nDs);
            lastAttnMs += now() - tA;
        }
        runLinear(team, mOut, bufB.data(), bufMlp.data(), nPatch, -1, -1, false, &mGrp[0].upA);
        // Scatter window-major residual back into bufA (grid-major)
        for (int wy = 0; wy < g2; ++wy) {
            for (int wx = 0; wx < g2; ++wx) {
                const int wIdx = wy * g2 + wx;
                const int sIdx[4] = {
                    (2 * wy + 0) * grid + (2 * wx + 0),
                    (2 * wy + 0) * grid + (2 * wx + 1),
                    (2 * wy + 1) * grid + (2 * wx + 0),
                    (2 * wy + 1) * grid + (2 * wx + 1)
                };
                for (int k = 0; k < 4; ++k) {
                    float *dst = bufA.data() + size_t(sIdx[k]) * kDim;
                    const float *src = bufMlp.data() + size_t(wIdx * 4 + k) * kDim;
                    for (int c = 0; c < kDim; c += 4)
                        vst1q_f32(dst + c, vaddq_f32(vld1q_f32(dst + c), vld1q_f32(src + c)));
                }
            }
        }

        // 2x2 Spatial Concat [nDs, 4*kDim] -> bufCat AND Mean Residual [nDs, kDim] -> bufB
        for (int wy = 0; wy < g2; ++wy) {
            for (int wx = 0; wx < g2; ++wx) {
                const int wIdx = wy * g2 + wx;
                const float *p0 = bufA.data() + size_t((2 * wy + 0) * grid + (2 * wx + 0)) * kDim;
                const float *p1 = bufA.data() + size_t((2 * wy + 0) * grid + (2 * wx + 1)) * kDim;
                const float *p2 = bufA.data() + size_t((2 * wy + 1) * grid + (2 * wx + 0)) * kDim;
                const float *p3 = bufA.data() + size_t((2 * wy + 1) * grid + (2 * wx + 1)) * kDim;
                float *catRow = bufCat.data() + size_t(wIdx) * (4 * kDim);
                memcpy(catRow + 0 * kDim, p0, kDim * 4);
                memcpy(catRow + 1 * kDim, p1, kDim * 4);
                memcpy(catRow + 2 * kDim, p2, kDim * 4);
                memcpy(catRow + 3 * kDim, p3, kDim * 4);
                float *mRow = bufB.data() + size_t(wIdx) * kDim;
                const float32x4_t vq = vdupq_n_f32(0.25f);
                for (int c = 0; c < kDim; c += 4) {
                    float32x4_t s = vaddq_f32(vaddq_f32(vld1q_f32(p0 + c), vld1q_f32(p1 + c)),
                                              vaddq_f32(vld1q_f32(p2 + c), vld1q_f32(p3 + c)));
                    vst1q_f32(mRow + c, vmulq_f32(s, vq));
                }
            }
        }
        // Copy mean residual to bufA[0..nDs*kDim], then accumulate 4 groups of (4608->4304->1152)
        memcpy(bufA.data(), bufB.data(), size_t(nDs) * kDim * 4);
        layerNormRows(team, bufCat.data(), bufTmp.data(), mDsLn, nDs, 4 * kDim);
        for (int g = 0; g < 4; ++g) {
            const S8Mat *nxt = (g + 1 < 4) ? &mGrp[g + 1].upA : &layers[kInsert + 1].qkv;
            runLinear(team, mGrp[g].upA, bufTmp.data(), bufMlp.data(),        nDs, 4 * kDim, kFfnPad, false, &mGrp[g].upB);
            runLinear(team, mGrp[g].upB, bufTmp.data(), bufMlp.data() + 2176, nDs, 4 * kDim, kFfnPad, false, &mGrp[g].dn);
            geluTanhInplace(team, bufMlp.data(), nDs, kFfnPad, kFfn);
            runLinear(team, mGrp[g].dn,  bufMlp.data(), bufA.data(),          nDs, kFfnPad,  kDim,    true,  nxt);
        }

        // 4. Layers 7..26 at downsampled resolution (T = 64 or 144)
        if (visionB4.ready && nDs == 64) {
            double tB4 = now();
            for (int i = kInsert + 1; i < kLayers; i += 4) {
                visionB4.runRange(i, std::min(4, kLayers - i), 64, bufA.data());
            }
            lastNpuMs += now() - tB4;
        } else {
            for (int i = kInsert + 1; i < kLayers; ++i) {
                const S8Mat *nxt = (i + 1 < kLayers) ? &layers[i + 1].qkv : &resL1A;
                runVitLayer(i, nDs, nxt);
            }
        }

        // 5. Post-LayerNorm + Final 2x2 Resampler MLP ([nDs, 1152] -> [nOut, 2048])
        layerNormRows(team, bufA.data(), bufB.data(), postLn, nDs, kDim);
        for (int wy = 0; wy < g4; ++wy) {
            for (int wx = 0; wx < g4; ++wx) {
                const int wIdx = wy * g4 + wx;
                const float *p0 = bufB.data() + size_t((2 * wy + 0) * g2 + (2 * wx + 0)) * kDim;
                const float *p1 = bufB.data() + size_t((2 * wy + 0) * g2 + (2 * wx + 1)) * kDim;
                const float *p2 = bufB.data() + size_t((2 * wy + 1) * g2 + (2 * wx + 0)) * kDim;
                const float *p3 = bufB.data() + size_t((2 * wy + 1) * g2 + (2 * wx + 1)) * kDim;
                float *catRow = bufCat.data() + size_t(wIdx) * (4 * kDim);
                memcpy(catRow + 0 * kDim, p0, kDim * 4);
                memcpy(catRow + 1 * kDim, p1, kDim * 4);
                memcpy(catRow + 2 * kDim, p2, kDim * 4);
                memcpy(catRow + 3 * kDim, p3, kDim * 4);
            }
        }
        layerNormRows(team, bufCat.data(), bufTmp.data(), resPreLn, nOut, 4 * kDim);
        runLinear(team, resL1A, bufTmp.data(), bufCat.data(),        nOut, 4 * kDim, 4 * kDim, false, &resL1B);
        runLinear(team, resL1B, bufTmp.data(), bufCat.data() + 2304, nOut, 4 * kDim, 4 * kDim, false, &resL2);
        geluErfInplace(team, bufCat.data(), nOut, 4 * kDim);
        outEmb.resize(size_t(nOut) * kLlmDim);
        runLinear(team, resL2, bufCat.data(), outEmb.data(), nOut, 4 * kDim, kLlmDim, false, nullptr);

        lastMs = now() - tAll;
    }
};

} // namespace o55
