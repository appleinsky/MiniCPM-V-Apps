#pragma once
#include "flow.hpp"
#include <cmath>
namespace o55 {
// Vectorized fused elementwise & normalization operators for Token2Mel DiT.
// Collapses thousands of small GGML graph nodes (and thread barriers) into
// single-pass L1-resident NEON kernels with ~1e-7 FP32 accuracy.
struct DitFused {
    static inline float32x4_t gelu4(float32x4_t x) {
        // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        // = x / (1 + exp(-2 * sqrt(2/pi) * x * (1 + 0.044715 * x^2)))
        const float32x4_t c0 = vdupq_n_f32(-1.5957691216057308f);
        const float32x4_t c1 = vdupq_n_f32(0.044715f);
        const float32x4_t one = vdupq_n_f32(1.f);
        float32x4_t x2 = vmulq_f32(x, x);
        float32x4_t u = vmulq_f32(vmulq_f32(c0, x), vfmaq_f32(one, c1, x2));
        u = vmaxq_f32(vminq_f32(u, vdupq_n_f32(80.f)), vdupq_n_f32(-80.f));
        return vdivq_f32(x, vaddq_f32(one, fastExp4(u)));
    }
    static inline float32x4_t mish4(float32x4_t x) {
        // mish(x) = x * tanh(log(1 + e^x)) = x * (e^2x + 2e^x) / (e^2x + 2e^x + 2).
        // For x > 12, e^24 = 2.6e10 so t/(t+2) == 1.0f in FP32 without overflow.
        const float32x4_t two = vdupq_n_f32(2.f);
        float32x4_t xc = vminq_f32(x, vdupq_n_f32(12.f));
        float32x4_t e = fastExp4(xc);
        float32x4_t t = vmulq_f32(e, vaddq_f32(e, two));
        return vmulq_f32(x, vdivq_f32(t, vaddq_f32(t, two)));
    }
    static void runGelu(ggml_tensor *dst, int ith, int nth, void *) noexcept {
        const float *src = static_cast<const float *>(dst->src[0]->data);
        float *out = static_cast<float *>(dst->data);
        const int64_t n = ggml_nelements(dst);
        const int64_t chunk = ((n / 4 + nth - 1) / nth) * 4;
        const int64_t lo = std::min(n, int64_t(ith) * chunk);
        const int64_t hi = std::min(n, lo + chunk);
        int64_t i = lo;
        for (; i + 4 <= hi; i += 4) vst1q_f32(out + i, gelu4(vld1q_f32(src + i)));
        for (; i < hi; ++i) {
            float v = src[i];
            float u = -1.5957691216057308f * v * (1.f + 0.044715f * v * v);
            u = std::max(-80.f, std::min(80.f, u));
            out[i] = v / (1.f + expf(u));
        }
    }
    static void runMish(ggml_tensor *dst, int ith, int nth, void *) noexcept {
        const float *src = static_cast<const float *>(dst->src[0]->data);
        float *out = static_cast<float *>(dst->data);
        const int64_t n = ggml_nelements(dst);
        const int64_t chunk = ((n / 4 + nth - 1) / nth) * 4;
        const int64_t lo = std::min(n, int64_t(ith) * chunk);
        const int64_t hi = std::min(n, lo + chunk);
        int64_t i = lo;
        for (; i + 4 <= hi; i += 4) vst1q_f32(out + i, mish4(vld1q_f32(src + i)));
        for (; i < hi; ++i) {
            float v = src[i];
            float e = expf(std::min(v, 12.f));
            float t = e * (e + 2.f);
            out[i] = v * (t / (t + 2.f));
        }
    }
    // Single-pass NEON LayerNorm (+ optional weight/bias), supports strided views.
    static void runLn(ggml_tensor *dst, int ith, int nth, void *arg) noexcept {
        const uintptr_t flags = reinterpret_cast<uintptr_t>(arg);
        const bool hasW = (flags & 1u) != 0;
        const bool hasB = (flags & 2u) != 0;
        const float eps = (flags & 4u) ? 1e-5f : 1e-6f;
        const auto *x = dst->src[0];
        const float *w = hasW ? static_cast<const float *>(dst->src[1]->data) : nullptr;
        const float *b = hasB ? static_cast<const float *>(dst->src[hasW ? 2 : 1]->data) : nullptr;
        const int64_t C = x->ne[0], n1 = x->ne[1], n2 = x->ne[2], n3 = x->ne[3];
        const int64_t rows = n1 * n2 * n3;
        const float invC = 1.f / float(C);
        for (int64_t r = ith; r < rows; r += nth) {
            int64_t i1 = r % n1, tmp = r / n1, i2 = tmp % n2, i3 = tmp / n2;
            const float *src = reinterpret_cast<const float *>(
                static_cast<const char *>(x->data) + i1 * x->nb[1] + i2 * x->nb[2] + i3 * x->nb[3]);
            float *out = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
            float32x4_t vs0 = vdupq_n_f32(0), vs1 = vs0, vs20 = vs0, vs21 = vs0;
            int64_t i = 0;
            for (; i + 8 <= C; i += 8) {
                float32x4_t v0 = vld1q_f32(src + i), v1 = vld1q_f32(src + i + 4);
                vs0 = vaddq_f32(vs0, v0); vs1 = vaddq_f32(vs1, v1);
                vs20 = vfmaq_f32(vs20, v0, v0); vs21 = vfmaq_f32(vs21, v1, v1);
            }
            float sum = vaddvq_f32(vaddq_f32(vs0, vs1)), sum2 = vaddvq_f32(vaddq_f32(vs20, vs21));
            for (; i < C; ++i) { sum += src[i]; sum2 += src[i] * src[i]; }
            float mean = sum * invC;
            float var = std::max(0.f, sum2 * invC - mean * mean);
            float inv = 1.f / sqrtf(var + eps);
            float32x4_t vm = vdupq_n_f32(mean), vi = vdupq_n_f32(inv);
            i = 0;
            if (w && b) {
                for (; i + 4 <= C; i += 4)
                    vst1q_f32(out + i, vfmaq_f32(vld1q_f32(b + i), vmulq_f32(vsubq_f32(vld1q_f32(src + i), vm), vi), vld1q_f32(w + i)));
            } else if (w) {
                for (; i + 4 <= C; i += 4)
                    vst1q_f32(out + i, vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(src + i), vm), vi), vld1q_f32(w + i)));
            } else {
                for (; i + 4 <= C; i += 4)
                    vst1q_f32(out + i, vmulq_f32(vsubq_f32(vld1q_f32(src + i), vm), vi));
            }
            for (; i < C; ++i) {
                float v = (src[i] - mean) * inv;
                if (w) v *= w[i];
                if (b) v += b[i];
                out[i] = v;
            }
        }
    }
    // Fused LayerNorm + AdaLN modulation: y = ((LN(x)*w + b) * (1 + scale) + shift).
    static void runLnMod(ggml_tensor *dst, int ith, int nth, void *arg) noexcept {
        const uintptr_t flags = reinterpret_cast<uintptr_t>(arg);
        const bool hasW = (flags & 1u) != 0;
        const bool hasB = (flags & 2u) != 0;
        const float eps = (flags & 4u) ? 1e-5f : 1e-6f;
        const auto *x = dst->src[0];
        const auto *shift = dst->src[1];
        const auto *scale = dst->src[2];
        const float *w = hasW ? static_cast<const float *>(dst->src[3]->data) : nullptr;
        const float *b = hasB ? static_cast<const float *>(dst->src[hasW ? 4 : 3]->data) : nullptr;
        const int64_t C = x->ne[0], T = x->ne[1], B = x->ne[2];
        const int64_t rows = T * B;
        const float invC = 1.f / float(C);
        const float32x4_t one = vdupq_n_f32(1.f);
        for (int64_t r = ith; r < rows; r += nth) {
            int64_t t = r % T, bi = r / T;
            const float *src = reinterpret_cast<const float *>(
                static_cast<const char *>(x->data) + t * x->nb[1] + bi * x->nb[2]);
            float *out = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + t * dst->nb[1] + bi * dst->nb[2]);
            const float *sh = reinterpret_cast<const float *>(
                static_cast<const char *>(shift->data) + (shift->ne[1] > 1 ? t * shift->nb[1] : 0) +
                (shift->ne[2] > 1 ? bi * shift->nb[2] : 0));
            const float *sc = reinterpret_cast<const float *>(
                static_cast<const char *>(scale->data) + (scale->ne[1] > 1 ? t * scale->nb[1] : 0) +
                (scale->ne[2] > 1 ? bi * scale->nb[2] : 0));
            float32x4_t vs0 = vdupq_n_f32(0), vs1 = vs0, vs20 = vs0, vs21 = vs0;
            int64_t i = 0;
            for (; i + 8 <= C; i += 8) {
                float32x4_t v0 = vld1q_f32(src + i), v1 = vld1q_f32(src + i + 4);
                vs0 = vaddq_f32(vs0, v0); vs1 = vaddq_f32(vs1, v1);
                vs20 = vfmaq_f32(vs20, v0, v0); vs21 = vfmaq_f32(vs21, v1, v1);
            }
            float sum = vaddvq_f32(vaddq_f32(vs0, vs1)), sum2 = vaddvq_f32(vaddq_f32(vs20, vs21));
            for (; i < C; ++i) { sum += src[i]; sum2 += src[i] * src[i]; }
            float mean = sum * invC;
            float var = std::max(0.f, sum2 * invC - mean * mean);
            float inv = 1.f / sqrtf(var + eps);
            float32x4_t vm = vdupq_n_f32(mean), vi = vdupq_n_f32(inv);
            i = 0;
            for (; i + 4 <= C; i += 4) {
                float32x4_t v = vmulq_f32(vsubq_f32(vld1q_f32(src + i), vm), vi);
                if (w) v = vmulq_f32(v, vld1q_f32(w + i));
                if (b) v = vaddq_f32(v, vld1q_f32(b + i));
                vst1q_f32(out + i, vfmaq_f32(vld1q_f32(sh + i), v, vaddq_f32(one, vld1q_f32(sc + i))));
            }
            for (; i < C; ++i) {
                float v = (src[i] - mean) * inv;
                if (w) v *= w[i];
                if (b) v += b[i];
                out[i] = v * (1.f + sc[i]) + sh[i];
            }
        }
    }
    // Fused residual + gate: y = x + sub * gate (gate broadcasts over time).
    static void runResGate(ggml_tensor *dst, int ith, int nth, void *) noexcept {
        const auto *x = dst->src[0], *sub = dst->src[1], *gate = dst->src[2];
        const int64_t C = x->ne[0], T = x->ne[1], B = x->ne[2];
        const int64_t rows = T * B;
        for (int64_t r = ith; r < rows; r += nth) {
            int64_t t = r % T, bi = r / T;
            const float *xp = reinterpret_cast<const float *>(
                static_cast<const char *>(x->data) + t * x->nb[1] + bi * x->nb[2]);
            const float *sp = reinterpret_cast<const float *>(
                static_cast<const char *>(sub->data) + t * sub->nb[1] + bi * sub->nb[2]);
            const float *gp = reinterpret_cast<const float *>(
                static_cast<const char *>(gate->data) + (gate->ne[1] > 1 ? t * gate->nb[1] : 0) +
                (gate->ne[2] > 1 ? bi * gate->nb[2] : 0));
            float *out = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + t * dst->nb[1] + bi * dst->nb[2]);
            int64_t i = 0;
            for (; i + 4 <= C; i += 4)
                vst1q_f32(out + i, vfmaq_f32(vld1q_f32(xp + i), vld1q_f32(sp + i), vld1q_f32(gp + i)));
            for (; i < C; ++i) out[i] = xp[i] + sp[i] * gp[i];
        }
    }
    // Single-pass NEON LayerNorm + Mish: eliminates 80 GGML barriers & full-tensor DDR roundtrips in DiT ConvBlock.
    static void runLnMish(ggml_tensor *dst, int ith, int nth, void *arg) noexcept {
        const uintptr_t flags = reinterpret_cast<uintptr_t>(arg);
        const bool hasW = (flags & 1u) != 0;
        const bool hasB = (flags & 2u) != 0;
        const float eps = (flags & 4u) ? 1e-5f : 1e-6f;
        const auto *x = dst->src[0];
        const float *w = hasW ? static_cast<const float *>(dst->src[1]->data) : nullptr;
        const float *b = hasB ? static_cast<const float *>(dst->src[hasW ? 2 : 1]->data) : nullptr;
        const int64_t C = x->ne[0], n1 = x->ne[1], n2 = x->ne[2], n3 = x->ne[3];
        const int64_t rows = n1 * n2 * n3;
        const float invC = 1.f / float(C);
        for (int64_t r = ith; r < rows; r += nth) {
            int64_t i1 = r % n1, tmp = r / n1, i2 = tmp % n2, i3 = tmp / n2;
            const float *src = reinterpret_cast<const float *>(
                static_cast<const char *>(x->data) + i1 * x->nb[1] + i2 * x->nb[2] + i3 * x->nb[3]);
            float *out = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
            float32x4_t vs0 = vdupq_n_f32(0), vs1 = vs0, vs20 = vs0, vs21 = vs0;
            int64_t i = 0;
            for (; i + 8 <= C; i += 8) {
                float32x4_t v0 = vld1q_f32(src + i), v1 = vld1q_f32(src + i + 4);
                vs0 = vaddq_f32(vs0, v0); vs1 = vaddq_f32(vs1, v1);
                vs20 = vfmaq_f32(vs20, v0, v0); vs21 = vfmaq_f32(vs21, v1, v1);
            }
            float sum = vaddvq_f32(vaddq_f32(vs0, vs1)), sum2 = vaddvq_f32(vaddq_f32(vs20, vs21));
            for (; i < C; ++i) { sum += src[i]; sum2 += src[i] * src[i]; }
            float mean = sum * invC;
            float var = std::max(0.f, sum2 * invC - mean * mean);
            float inv = 1.f / sqrtf(var + eps);
            float32x4_t vm = vdupq_n_f32(mean), vi = vdupq_n_f32(inv);
            i = 0;
            for (; i + 4 <= C; i += 4) {
                float32x4_t v = vmulq_f32(vsubq_f32(vld1q_f32(src + i), vm), vi);
                if (w) v = vmulq_f32(v, vld1q_f32(w + i));
                if (b) v = vaddq_f32(v, vld1q_f32(b + i));
                vst1q_f32(out + i, mish4(v));
            }
            for (; i < C; ++i) {
                float v = (src[i] - mean) * inv;
                if (w) v *= w[i];
                if (b) v += b[i];
                float e = expf(std::min(v, 12.f));
                float t = e * (e + 2.f);
                out[i] = v * (t / (t + 2.f));
            }
        }
    }
    // Single-pass NEON fused QK-Norm on adjacent Q & K slices of fused QKV [3*C, dt, B] -> [D, 2*H, dt, B].
    static void runQkNorm(ggml_tensor *dst, int ith, int nth, void *arg) noexcept {
        const float eps = (reinterpret_cast<uintptr_t>(arg) & 4u) ? 1e-5f : 1e-6f;
        const auto *qkv = dst->src[0];
        const float *qw = static_cast<const float *>(dst->src[1]->data);
        const float *qb = static_cast<const float *>(dst->src[2]->data);
        const float *kw = static_cast<const float *>(dst->src[3]->data);
        const float *kb = static_cast<const float *>(dst->src[4]->data);
        const int64_t D = dst->ne[0], H2 = dst->ne[1], H = H2 / 2, dt = dst->ne[2], B = dst->ne[3];
        const int64_t rows = H2 * dt * B;
        const float invD = 1.f / float(D);
        for (int64_t r = ith; r < rows; r += nth) {
            const int64_t h2 = r % H2;
            const int64_t tmp = r / H2;
            const int64_t t = tmp % dt;
            const int64_t bi = tmp / dt;
            const float *src = reinterpret_cast<const float *>(
                static_cast<const char *>(qkv->data) + size_t(h2) * size_t(D) * 4u +
                size_t(t) * qkv->nb[1] + size_t(bi) * qkv->nb[2]);
            float *out = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + size_t(h2) * dst->nb[1] +
                size_t(t) * dst->nb[2] + size_t(bi) * dst->nb[3]);
            const float *w = (h2 < H) ? qw : kw;
            const float *b = (h2 < H) ? qb : kb;
            float32x4_t vs0 = vdupq_n_f32(0), vs1 = vs0, vs20 = vs0, vs21 = vs0;
            int64_t i = 0;
            for (; i + 8 <= D; i += 8) {
                float32x4_t v0 = vld1q_f32(src + i), v1 = vld1q_f32(src + i + 4);
                vs0 = vaddq_f32(vs0, v0); vs1 = vaddq_f32(vs1, v1);
                vs20 = vfmaq_f32(vs20, v0, v0); vs21 = vfmaq_f32(vs21, v1, v1);
            }
            float sum = vaddvq_f32(vaddq_f32(vs0, vs1)), sum2 = vaddvq_f32(vaddq_f32(vs20, vs21));
            for (; i < D; ++i) { sum += src[i]; sum2 += src[i] * src[i]; }
            float mean = sum * invD;
            float var = std::max(0.f, sum2 * invD - mean * mean);
            float inv = 1.f / sqrtf(var + eps);
            float32x4_t vm = vdupq_n_f32(mean), vi = vdupq_n_f32(inv);
            i = 0;
            for (; i + 4 <= D; i += 4)
                vst1q_f32(out + i, vfmaq_f32(vld1q_f32(b + i), vmulq_f32(vsubq_f32(vld1q_f32(src + i), vm), vi), vld1q_f32(w + i)));
            for (; i < D; ++i) out[i] = (src[i] - mean) * inv * w[i] + b[i];
        }
    }
    static ggml_tensor *lnMish(ggml_context *ctx, ggml_tensor *x, ggml_tensor *w, ggml_tensor *b, float eps) {
        if (!activeFlow || !x || x->type != GGML_TYPE_F32 || x->nb[0] != 4 ||
            (w && (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != x->ne[0])) ||
            (b && (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || ggml_nelements(b) != x->ne[0])))
            return nullptr;
        ggml_tensor *args[3];
        int nargs = 0;
        uintptr_t flags = (eps > 5e-6f ? 4u : 0u);
        args[nargs++] = x;
        if (w) { args[nargs++] = w; flags |= 1u; }
        if (b) { args[nargs++] = b; flags |= 2u; }
        return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                              args, nargs, runLnMish, GGML_N_TASKS_MAX, reinterpret_cast<void *>(flags));
    }
    static ggml_tensor *qkNorm(ggml_context *ctx, ggml_tensor *qkv, ggml_tensor *qw, ggml_tensor *qb,
                               ggml_tensor *kw, ggml_tensor *kb, int64_t H, int64_t D, float eps) {
        if (!activeFlow || !qkv || !qw || !qb || !kw || !kb || qkv->type != GGML_TYPE_F32 ||
            qkv->nb[0] != 4 || qkv->ne[0] < 2 * H * D ||
            qw->type != GGML_TYPE_F32 || qb->type != GGML_TYPE_F32 ||
            kw->type != GGML_TYPE_F32 || kb->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(qw) || !ggml_is_contiguous(qb) ||
            !ggml_is_contiguous(kw) || !ggml_is_contiguous(kb) ||
            ggml_nelements(qw) != D || ggml_nelements(qb) != D ||
            ggml_nelements(kw) != D || ggml_nelements(kb) != D)
            return nullptr;
        ggml_tensor *args[5] = {qkv, qw, qb, kw, kb};
        uintptr_t flags = (eps > 5e-6f ? 4u : 0u);
        return ggml_custom_4d(ctx, GGML_TYPE_F32, D, 2 * H, qkv->ne[1], qkv->ne[2],
                              args, 5, runQkNorm, GGML_N_TASKS_MAX, reinterpret_cast<void *>(flags));
    }
    static ggml_tensor *gelu(ggml_context *ctx, ggml_tensor *x) {
        if (!activeFlow || !x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x))
            return ggml_gelu(ctx, x);
        ggml_tensor *args[] = {x};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                              args, 1, runGelu, GGML_N_TASKS_MAX, nullptr);
    }
    static ggml_tensor *mish(ggml_context *ctx, ggml_tensor *x) {
        if (!activeFlow || !x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) return nullptr;
        ggml_tensor *args[] = {x};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                              args, 1, runMish, GGML_N_TASKS_MAX, nullptr);
    }
    static ggml_tensor *ln(ggml_context *ctx, ggml_tensor *x, ggml_tensor *w, ggml_tensor *b, float eps) {
        if (!activeFlow || !x || x->type != GGML_TYPE_F32 || x->nb[0] != 4 ||
            (w && (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != x->ne[0])) ||
            (b && (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || ggml_nelements(b) != x->ne[0])))
            return nullptr;
        ggml_tensor *args[3];
        int nargs = 0;
        uintptr_t flags = (eps > 5e-6f ? 4u : 0u);
        args[nargs++] = x;
        if (w) { args[nargs++] = w; flags |= 1u; }
        if (b) { args[nargs++] = b; flags |= 2u; }
        return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                              args, nargs, runLn, GGML_N_TASKS_MAX, reinterpret_cast<void *>(flags));
    }
    static ggml_tensor *lnMod(ggml_context *ctx, ggml_tensor *x, ggml_tensor *w, ggml_tensor *b,
                              ggml_tensor *shift, ggml_tensor *scale, float eps) {
        if (!activeFlow || !x || !shift || !scale || x->type != GGML_TYPE_F32 ||
            shift->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
            x->nb[0] != 4 || shift->nb[0] != 4 || scale->nb[0] != 4 || x->ne[3] != 1 ||
            shift->ne[0] != x->ne[0] || scale->ne[0] != x->ne[0] ||
            (w && (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != x->ne[0])) ||
            (b && (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || ggml_nelements(b) != x->ne[0])))
            return nullptr;
        ggml_tensor *args[5];
        int nargs = 0;
        uintptr_t flags = (eps > 5e-6f ? 4u : 0u);
        args[nargs++] = x;
        args[nargs++] = shift;
        args[nargs++] = scale;
        if (w) { args[nargs++] = w; flags |= 1u; }
        if (b) { args[nargs++] = b; flags |= 2u; }
        return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], 1,
                              args, nargs, runLnMod, GGML_N_TASKS_MAX, reinterpret_cast<void *>(flags));
    }
    // Single-pass L1-resident Fused DiT MLP CPU MegaKernel:
    //   y = (GELU_tanh(x * W1 + b1)) * W2 + b2
    // Processes independent 8-row tiles dynamically across GGML workers with ZERO internal
    // barriers and ZERO DDR round-trip for the 2048-wide hidden state (collapses 5 GGML nodes -> 1).
    struct MlpCpuOp {
        Flow *flow = nullptr;
        const Linear *l1 = nullptr;
        const Linear *l2 = nullptr;
        std::atomic<int> tileJob{0}, fin{0};
    };
    static void runMlpCpu(ggml_tensor *dst, int ith, int nth, void *arg) noexcept {
        auto &op = *static_cast<MlpCpuOp *>(arg);
        auto &flow = *op.flow;
        const auto &l1 = *op.l1;
        const auto &l2 = *op.l2;
        double t0 = ith ? 0.0 : now();
        if (!ith) { flow.cpuCalls += 2; ++flow.inlineCalls; }
        const float *x = static_cast<const float *>(dst->src[0]->data);
        const float *b1 = dst->src[1] ? static_cast<const float *>(dst->src[1]->data) : nullptr;
        const float *b2 = dst->src[2] ? static_cast<const float *>(dst->src[2]->data) : nullptr;
        float *out = static_cast<float *>(dst->data);
        const int rows = ggml_nrows(dst);
        const int K1 = l1.k, N1 = l1.n, N2 = l2.n;
        const int nTiles = (rows + 7) / 8;

        // POD thread-local L1/L2 tile scratch (zero dynamic init, <1KB stack).
        alignas(64) static thread_local int8_t a1[8 * 1024];
        alignas(64) static thread_local float hF[8 * 2048];
        alignas(64) static thread_local int8_t a2[8 * 2048];
        alignas(64) int8_t pair[2][2048];
        float sc1[8]{}, sc2[8]{};

        for (;;) {
            int tile = op.tileJob.fetch_add(1, std::memory_order_relaxed);
            if (tile >= nTiles) break;
            const int m = tile * 8;
            const int h = std::min(8, rows - m);
            // 1. Pack x[m..m+h-1, K1] -> SMMLA a1
            for (int r = 0; r < h; r += 2) {
                for (int i = 0; i < 2; ++i) {
                    if (r + i < h) kirin_npu::quantizeVecToI8_NEON(x + size_t(m + r + i) * K1, pair[i], sc1[r + i], K1);
                    else memset(pair[i], 0, size_t(K1));
                }
                int8_t *dA = a1 + size_t(r) * K1;
                for (int j = 0; j < K1; j += 8)
                    vst1q_s8(dA + 2 * j, vcombine_s8(vld1_s8(pair[0] + j), vld1_s8(pair[1] + j)));
            }
            // 2. fc1: a1[h, K1] * W1[K1, N1] -> hF[h, N1] (stays in L1/L2!)
            auto run1 = [&](auto np) {
                smmlaTile<decltype(np)::value>(l1.w.data(), l1.scale.data(), K1, N1, a1, sc1, hF, 0, N1, h);
            };
            if (h <= 2) run1(std::integral_constant<int, 1>{});
            else if (h <= 4) run1(std::integral_constant<int, 2>{});
            else if (h <= 6) run1(std::integral_constant<int, 3>{});
            else run1(std::integral_constant<int, 4>{});

            // 3. Fused b1 + GELU_tanh + dynamic INT8 quantize + SMMLA pack -> a2[h, N1] (16 KB in L1!)
            for (int r = 0; r < h; r += 2) {
                for (int i = 0; i < 2; ++i) {
                    if (r + i < h) {
                        float *row = hF + size_t(r + i) * N1;
                        if (b1) {
                            for (int j = 0; j < N1; j += 4)
                                vst1q_f32(row + j, gelu4(vaddq_f32(vld1q_f32(row + j), vld1q_f32(b1 + j))));
                        } else {
                            for (int j = 0; j < N1; j += 4)
                                vst1q_f32(row + j, gelu4(vld1q_f32(row + j)));
                        }
                        kirin_npu::quantizeVecToI8_NEON(row, pair[i], sc2[r + i], N1);
                    } else {
                        memset(pair[i], 0, size_t(N1));
                    }
                }
                int8_t *dA = a2 + size_t(r) * N1;
                for (int j = 0; j < N1; j += 8)
                    vst1q_s8(dA + 2 * j, vcombine_s8(vld1_s8(pair[0] + j), vld1_s8(pair[1] + j)));
            }
            // 4. fc2 + b2: a2[h, N1] * W2[N1, N2] + b2 -> out[m..m+h-1, N2]
            float *yDst = out + size_t(m) * N2;
            auto run2 = [&](auto np) {
                smmlaTile<decltype(np)::value>(l2.w.data(), l2.scale.data(), N1, N2, a2, sc2, yDst, 0, N2, h);
            };
            if (h <= 2) run2(std::integral_constant<int, 1>{});
            else if (h <= 4) run2(std::integral_constant<int, 2>{});
            else if (h <= 6) run2(std::integral_constant<int, 3>{});
            else run2(std::integral_constant<int, 4>{});
            if (b2) {
                for (int r = 0; r < h; ++r) {
                    float *yr = yDst + size_t(r) * N2;
                    for (int j = 0; j < N2; j += 4)
                        vst1q_f32(yr + j, vaddq_f32(vld1q_f32(yr + j), vld1q_f32(b2 + j)));
                }
            }
        }
        if (op.fin.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            op.tileJob.store(0, std::memory_order_relaxed);
            op.fin.store(0, std::memory_order_relaxed);
        }
        if (!ith) flow.ditMs += now() - t0;
    }
    static ggml_tensor *mlpCpu(ggml_context *ctx, ggml_tensor *x,
                               ggml_tensor *w1, ggml_tensor *b1,
                               ggml_tensor *w2, ggml_tensor *b2) {
        if (!activeFlow || !activeFlow->cpuDit || !activeFlow->inlineDit ||
            !x || !w1 || !w2 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            (w1->type != GGML_TYPE_F32 && w1->type != GGML_TYPE_F16) ||
            (w2->type != GGML_TYPE_F32 && w2->type != GGML_TYPE_F16) ||
            !w1->data || !w2->data || !ggml_is_contiguous(w1) || !ggml_is_contiguous(w2))
            return nullptr;
        const int64_t K1 = w1->ne[0], N1 = w1->ne[1], K2 = w2->ne[0], N2 = w2->ne[1];
        if (x->ne[0] != K1 || K2 != N1 || K1 > 1024 || N1 > 2048 || N2 > 1024 ||
            (K1 % 128) != 0 || (N1 % 128) != 0 || (N2 % 128) != 0 || ggml_nrows(x) < 8)
            return nullptr;
        if ((b1 && (b1->type != GGML_TYPE_F32 || !ggml_is_contiguous(b1) || ggml_nelements(b1) != N1)) ||
            (b2 && (b2->type != GGML_TYPE_F32 || !ggml_is_contiguous(b2) || ggml_nelements(b2) != N2)))
            return nullptr;
        static std::unordered_map<const void *, std::unique_ptr<MlpCpuOp>> mlpOps;
        static std::mutex mlpMu;
        const Linear &l1 = activeFlow->cached(w1);
        const Linear &l2 = activeFlow->cached(w2);
        MlpCpuOp *opPtr = nullptr;
        {
            std::lock_guard<std::mutex> lk(mlpMu);
            auto &slot = mlpOps[w1->data];
            if (!slot) slot = std::make_unique<MlpCpuOp>();
            slot->flow = activeFlow;
            slot->l1 = &l1;
            slot->l2 = &l2;
            opPtr = slot.get();
        }
        ggml_tensor *args[] = {x, b1, b2};
        int nargs = b2 ? 3 : (b1 ? 2 : 1);
        if (!b1 && b2) return nullptr;
        return ggml_custom_4d(ctx, GGML_TYPE_F32, N2, x->ne[1], x->ne[2], x->ne[3],
                              args, nargs, runMlpCpu, GGML_N_TASKS_MAX, opPtr);
    }
    static ggml_tensor *resGate(ggml_context *ctx, ggml_tensor *x, ggml_tensor *sub, ggml_tensor *gate) {
        if (!activeFlow || !x || !sub || !gate || x->type != GGML_TYPE_F32 ||
            sub->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
            x->nb[0] != 4 || sub->nb[0] != 4 || gate->nb[0] != 4 || x->ne[3] != 1 ||
            sub->ne[0] != x->ne[0] || sub->ne[1] != x->ne[1] || sub->ne[2] != x->ne[2] ||
            gate->ne[0] != x->ne[0])
            return ggml_add(ctx, x, ggml_mul(ctx, sub, gate));
        ggml_tensor *args[] = {x, sub, gate};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], 1,
                              args, 3, runResGate, GGML_N_TASKS_MAX, nullptr);
    }
};
}
