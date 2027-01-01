#pragma once
#include "cpu.hpp"
#include "ggml.h"
#include <cmath>
#include <cstring>

// OMOK-style single-dispatch fused GDN kernel for qwen35moe (30 of 40 layers).
// Fuses 19 GGML nodes per layer into 1 L1-resident per-head dispatch:
//   ssm_conv(k=4) + SiLU + L2Norm(Q,K) + sigmoid(beta) + exp(softplus(alpha+dt)*a)
//   + 128x128 FP32 recurrent delta update (direct write to ssm_states_all)
//   + Gated RMSNorm(out, ssm_norm) * SiLU(z).
namespace o55 {
struct MegaGdn {
    static inline float siluScalar(float x) {
        return x / (1.f + expf(-std::max(-80.f, std::min(80.f, x))));
    }
    static inline float32x4_t silu4(float32x4_t x) {
        float32x4_t nx = vnegq_f32(x);
        nx = vmaxq_f32(vminq_f32(nx, vdupq_n_f32(80.f)), vdupq_n_f32(-80.f));
        return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.f), fastExp4(nx)));
    }
    static inline float softplusScalar(float x) {
        if (x > 20.f) return x;
        if (x < -20.f) return expf(x);
        return log1pf(expf(x));
    }
    static inline float reduce4(const float32x4_t *a) {
        return vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[2]), vaddq_f32(a[1], a[3])));
    }
    struct Params {
        int numKHeads;
        int numVHeads;
        float eps;
        const ggml_tensor *convW;
        const ggml_tensor *dtT;
        const ggml_tensor *aT;
        const ggml_tensor *normW;
        std::atomic<int> headCur{0};
        std::atomic<int> fin{0};
    };
    static void run(ggml_tensor *dst, int ith, int nth, void *userdata) noexcept {
        auto &pm = *static_cast<Params *>(userdata);
        const auto *convIn = dst->src[0];    // [3 + T, conv_channels, 1]
        const auto *alphaT = dst->src[1];    // [H_v, T, 1]
        const auto *betaT  = dst->src[2];    // [1, H_v, T, 1] or [H_v, T, 1]
        const auto *sInT   = dst->src[3];    // [128, 128, H_v, 1]
        const auto *sOutT  = dst->src[4];    // view into ssm_states_all [128*128*H_v, 1]
        const auto *zT     = dst->src[5];    // [128, H_v, T, 1]
        const auto *convW  = pm.convW;       // [4, conv_channels]
        const auto *dtT    = pm.dtT;         // [H_v]
        const auto *aT     = pm.aT;          // [H_v]
        const auto *normW  = pm.normW;       // [128]

        const int Hk = pm.numKHeads;
        const int Hv = pm.numVHeads;
        const float eps = pm.eps;
        const int T = int(dst->ne[1]);
        const int convLen = int(convIn->ne[0]); // 3 + T
        const float scale = 1.0f / sqrtf(128.0f);

        const float *cIn  = static_cast<const float *>(convIn->data);
        const float *cW   = static_cast<const float *>(convW->data);
        const float *aRaw = static_cast<const float *>(alphaT->data);
        const float *bRaw = static_cast<const float *>(betaT->data);
        const float *dtP  = static_cast<const float *>(dtT->data);
        const float *aP   = static_cast<const float *>(aT->data);
        const float *sInBase  = static_cast<const float *>(sInT->data);
        float       *sOutBase = static_cast<float *>(sOutT->data);
        const float *nw   = static_cast<const float *>(normW->data);
        float       *outBase = static_cast<float *>(dst->data);

        const int qOffBase = 0;
        const int kOffBase = Hk * 128;
        const int vOffBase = 2 * Hk * 128;

        for (;;) {
            int hv = pm.headCur.fetch_add(1, std::memory_order_relaxed);
            if (hv >= Hv) break;
            const int hk = hv % Hk;
            alignas(64) static thread_local float qBuf[40][128];
            alignas(64) static thread_local float kBuf[40][128];
            alignas(64) static thread_local float vBuf[40][128];
            alignas(64) static thread_local float yBuf[40][128];
            float beta[40], decay[40];

            // 1. Causal 4-tap conv1d + SiLU for Q, K, V channels of this head
            auto convSlice = [&](int chBase, float out[40][128]) {
                for (int d = 0; d < 128; ++d) {
                    const int ch = chBase + d;
                    const float *inRow = cIn + size_t(ch) * convLen;
                    const float *wRow  = cW + size_t(ch) * 4;
                    const float w0 = wRow[0], w1 = wRow[1], w2 = wRow[2], w3 = wRow[3];
                    for (int t = 0; t < T; ++t) {
                        float s = inRow[t] * w0 + inRow[t + 1] * w1 + inRow[t + 2] * w2 + inRow[t + 3] * w3;
                        out[t][d] = s;
                    }
                }
                for (int t = 0; t < T; ++t) {
                    for (int d = 0; d < 128; d += 4)
                        vst1q_f32(out[t] + d, silu4(vld1q_f32(out[t] + d)));
                }
            };
            convSlice(qOffBase + hk * 128, qBuf);
            convSlice(kOffBase + hk * 128, kBuf);
            convSlice(vOffBase + hv * 128, vBuf);

            // 2. L2 norm on Q and K (exact match to build_gdn_l2_norm: x / sqrt(sum(x^2) + eps))
            for (int t = 0; t < T; ++t) {
                float32x4_t sq = vdupq_n_f32(0), sk = vdupq_n_f32(0);
                for (int d = 0; d < 128; d += 4) {
                    float32x4_t qv = vld1q_f32(qBuf[t] + d);
                    float32x4_t kv = vld1q_f32(kBuf[t] + d);
                    sq = vfmaq_f32(sq, qv, qv);
                    sk = vfmaq_f32(sk, kv, kv);
                }
                float32x4_t iq = vdupq_n_f32(1.f / sqrtf(vaddvq_f32(sq) + eps));
                float32x4_t ik = vdupq_n_f32(1.f / sqrtf(vaddvq_f32(sk) + eps));
                for (int d = 0; d < 128; d += 4) {
                    vst1q_f32(qBuf[t] + d, vmulq_f32(vld1q_f32(qBuf[t] + d), iq));
                    vst1q_f32(kBuf[t] + d, vmulq_f32(vld1q_f32(kBuf[t] + d), ik));
                }
                // 3. Beta = sigmoid(beta_raw), decay = exp(softplus(alpha_raw + dt) * ssm_a)
                float br = bRaw[size_t(t) * Hv + hv];
                beta[t] = 1.f / (1.f + expf(-std::max(-80.f, std::min(80.f, br))));
                float ar = aRaw[size_t(t) * Hv + hv] + dtP[hv];
                float g  = softplusScalar(ar) * aP[hv];
                decay[t] = expf(g);
            }

            // 4. L1-resident 4x128 write-once tiled GDN recurrence (halves Q/K/nextK loads &
            // eliminates (T-1) redundant memory writes to ssm_states_all!)
            const float *sIn  = sInBase  + size_t(hv) * 128 * 128;
            float       *sOut = sOutBase + size_t(hv) * 128 * 128;
            alignas(64) float sTile[4][128];
            for (int j = 0; j < 128; j += 4) {
                const float *prior = sIn + size_t(j) * 128;
                float32x4_t keydot[4][4]{};
                for (int i = 0; i < 128; i += 16) {
#pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        int h = i + 4 * z;
                        auto key = vld1q_f32(kBuf[0] + h);
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            auto sr = vld1q_f32(prior + 128 * r + h);
                            vst1q_f32(sTile[r] + h, sr);
                            keydot[r][z] = vfmaq_f32(keydot[r][z], sr, key);
                        }
                    }
                }
                for (int t = 0; t < T; ++t) {
                    const float dec = decay[t], bt = beta[t];
                    float update[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        update[r] = (vBuf[t][j + r] - reduce4(keydot[r]) * dec) * bt;
                    float32x4_t score[4][4]{};
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        for (int z = 0; z < 4; ++z) keydot[r][z] = vdupq_n_f32(0);
                    const float *nextK = (t + 1 < T) ? kBuf[t + 1] : nullptr;
                    for (int i = 0; i < 128; i += 16) {
#pragma unroll
                        for (int z = 0; z < 4; ++z) {
                            int h = i + 4 * z;
                            auto query = vld1q_f32(qBuf[t] + h);
                            auto key   = vld1q_f32(kBuf[t] + h);
                            auto look  = nextK ? vld1q_f32(nextK + h) : vdupq_n_f32(0);
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                auto a = vmulq_n_f32(vld1q_f32(sTile[r] + h), dec);
                                a = vfmaq_n_f32(a, key, update[r]);
                                vst1q_f32(sTile[r] + h, a);
                                score[r][z] = vfmaq_f32(score[r][z], a, query);
                                if (nextK) keydot[r][z] = vfmaq_f32(keydot[r][z], a, look);
                            }
                        }
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        yBuf[t][j + r] = reduce4(score[r]) * scale;
                }
                memcpy(sOut + size_t(j) * 128, sTile, sizeof(sTile));
            }

            // 5. Fused Gated RMSNorm: RMSNorm(y, eps) * ssm_norm * SiLU(z) -> final_output
            for (int t = 0; t < T; ++t) {
                float32x4_t sy = vdupq_n_f32(0);
                for (int d = 0; d < 128; d += 4) {
                    auto yv = vld1q_f32(yBuf[t] + d);
                    sy = vfmaq_f32(sy, yv, yv);
                }
                float32x4_t invRms = vdupq_n_f32(1.f / sqrtf(vaddvq_f32(sy) * (1.f / 128.f) + eps));
                const float *zp = reinterpret_cast<const float *>(
                    static_cast<const char *>(zT->data) + size_t(hv) * zT->nb[1] + size_t(t) * zT->nb[2]);
                float *dstRow = outBase + (size_t(t) * Hv + hv) * 128;
                for (int d = 0; d < 128; d += 4) {
                    auto yv = vmulq_f32(vmulq_f32(vld1q_f32(yBuf[t] + d), invRms), vld1q_f32(nw + d));
                    auto gv = silu4(vld1q_f32(zp + d));
                    vst1q_f32(dstRow + d, vmulq_f32(yv, gv));
                }
            }
        }
        if (pm.fin.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            pm.headCur.store(0, std::memory_order_relaxed);
            pm.fin.store(0, std::memory_order_relaxed);
        }
    }
};
} // namespace o55

ggml_tensor *o55_mega_gdn(ggml_context *ctx,
                          ggml_tensor *conv_input, ggml_tensor *conv_kernel,
                          ggml_tensor *alpha, ggml_tensor *beta,
                          ggml_tensor *ssm_dt, ggml_tensor *ssm_a,
                          ggml_tensor *state_in, ggml_tensor *state_out,
                          ggml_tensor *z, ggml_tensor *ssm_norm,
                          int64_t num_k_heads, int64_t num_v_heads, float eps, int il) {
    if (il < 0 || il >= 64 || !conv_input || !conv_kernel || !alpha || !beta || !ssm_dt || !ssm_a ||
        !state_in || !state_out || !z || !ssm_norm ||
        conv_kernel->ne[0] != 4 || state_in->ne[0] != 128 || state_in->ne[1] != 128 ||
        state_in->ne[3] != 1 || alpha->ne[1] < 1 || alpha->ne[1] > 40 ||
        conv_input->type != GGML_TYPE_F32 || conv_kernel->type != GGML_TYPE_F32 ||
        alpha->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 ||
        state_in->type != GGML_TYPE_F32 || state_out->type != GGML_TYPE_F32 ||
        z->type != GGML_TYPE_F32 || ssm_norm->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(conv_input) || !ggml_is_contiguous(conv_kernel) ||
        !ggml_is_contiguous(alpha) || !ggml_is_contiguous(beta) ||
        !ggml_is_contiguous(state_in) || !ggml_is_contiguous(state_out) ||
        z->nb[0] != 4 || !ggml_is_contiguous(ssm_norm))
        return nullptr;
    static o55::MegaGdn::Params kParams[64]{};
    auto &pm = kParams[il];
    pm.numKHeads = int(num_k_heads);
    pm.numVHeads = int(num_v_heads);
    pm.eps = eps;
    pm.convW = conv_kernel;
    pm.dtT = ssm_dt;
    pm.aT = ssm_a;
    pm.normW = ssm_norm;
    ggml_tensor *args[6] = {conv_input, alpha, beta, state_in, state_out, z};
    auto *node = ggml_custom_4d(ctx, GGML_TYPE_F32, 128 * num_v_heads, alpha->ne[1], 1, 1,
                                args, 6, o55::MegaGdn::run, GGML_N_TASKS_MAX, &pm);
    ggml_set_name(node, "o55.mega_gdn");
    return node;
}

namespace o55 {
// Single-pass NEON RMSNorm with lock-free fetch_add(1) dynamic work-stealing.
struct MegaRmsNorm {
    struct Ctx {
        float eps = 1e-6f;
        std::atomic<int> cur{0};
        std::atomic<int> fin{0};
    };
    static void run(ggml_tensor *dst, int ith, int nth, void *arg) noexcept {
        auto &ctx = *static_cast<Ctx *>(arg);
        const float eps = ctx.eps;
        const auto *x = dst->src[0];
        const auto *w = dst->src[1];
        const int D = int(x->ne[0]);
        const int rows = int(ggml_nrows(dst));
        const float *wp = static_cast<const float *>(w->data);
        const float invD = 1.f / float(D);
        for (;;) {
            int r = ctx.cur.fetch_add(1, std::memory_order_relaxed);
            if (r >= rows) break;
            const float *xp = static_cast<const float *>(x->data) + size_t(r) * D;
            float *yp = static_cast<float *>(dst->data) + size_t(r) * D;
            float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
            for (int d = 0; d < D; d += 8) {
                auto a = vld1q_f32(xp + d), b = vld1q_f32(xp + d + 4);
                s0 = vfmaq_f32(s0, a, a);
                s1 = vfmaq_f32(s1, b, b);
            }
            float32x4_t inv = vdupq_n_f32(1.f / sqrtf(vaddvq_f32(vaddq_f32(s0, s1)) * invD + eps));
            for (int d = 0; d < D; d += 8) {
                vst1q_f32(yp + d,     vmulq_f32(vmulq_f32(vld1q_f32(xp + d),     inv), vld1q_f32(wp + d)));
                vst1q_f32(yp + d + 4, vmulq_f32(vmulq_f32(vld1q_f32(xp + d + 4), inv), vld1q_f32(wp + d + 4)));
            }
        }
        if (ctx.fin.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            ctx.cur.store(0, std::memory_order_relaxed);
            ctx.fin.store(0, std::memory_order_relaxed);
        }
    }
};
} // namespace o55

ggml_tensor *o55_mega_rmsnorm(ggml_context *ctx, ggml_tensor *x, ggml_tensor *w, float eps) {
    if (!x || !w || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        (x->ne[0] % 8) != 0 || w->ne[0] != x->ne[0] || !ggml_is_contiguous(x) || !ggml_is_contiguous(w))
        return nullptr;
    static o55::MegaRmsNorm::Ctx kCtx{};
    kCtx.eps = eps;
    ggml_tensor *args[2] = {x, w};
    auto *node = ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                                args, 2, o55::MegaRmsNorm::run, GGML_N_TASKS_MAX, &kCtx);
    ggml_set_name(node, "o55.mega_rmsnorm");
    return node;
}
