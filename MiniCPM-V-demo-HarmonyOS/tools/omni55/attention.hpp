#pragma once
#include "dit_ops.hpp"
namespace o55 {
// Zero-concat causal attention: consumes current (k_heads, v_heads) and
// previous att_cache directly without concatenating [current, att_cache],
// and shifts/writes the estimator KV cache in-place via memmove.
struct FlowAttention {
    static void run(ggml_tensor *dst, int ith, int nth, void *arg) noexcept {
        double t0 = ith ? 0. : now();
        auto *q = dst->src[0], *kh = dst->src[1], *vh = dst->src[2], *cache = dst->src[3], *mask = dst->src[4];
        const int heads = int(q->ne[1]), rows = int(q->ne[2]), batch = int(q->ne[3]);
        const int tCache = int(cache->ne[1]), length = rows + tCache;
        const int tiles = (rows + 3) / 4;
        const int qStride = int(q->nb[2] / 4);
        const int kStride = int(kh->nb[2] / 4);
        const int vStride = int(vh->nb[2] / 4);
        alignas(64) float p[4][2048];
        alignas(64) __fp16 ph[4][2048];
        // Per-thread L2-resident FP16 K/V scratch: converts each (batch, head) plane ONCE
        // instead of 13x per head across query tiles (2x less cache footprint, 13x fewer FP32->FP16 cvts!).
        thread_local std::vector<__fp16> kHalfBuf, vHalfBuf;
        const size_t kvElems = size_t(length) * 64;
        if (kHalfBuf.size() < kvElems) {
            kHalfBuf.resize(kvElems);
            vHalfBuf.resize(kvElems);
        }
        __fp16 *kHalf = kHalfBuf.data();
        __fp16 *vHalf = vHalfBuf.data();
        auto *flow = static_cast<Flow *>(arg);
        const int totalPlanes = batch * heads;
        for (;;) {
            int plane = flow ? flow->attnJob.fetch_add(1, std::memory_order_relaxed) : ith;
            if (plane >= totalPlanes) break;
            if (!flow) ith += nth;
            const int h = plane % heads, b = plane / heads;
            auto *base = reinterpret_cast<const float *>(
                static_cast<const char *>(cache->data) + b * cache->nb[3] + h * cache->nb[2]);
            auto *qHead = reinterpret_cast<const float *>(
                static_cast<const char *>(q->data) + b * q->nb[3] + h * q->nb[1]);
            auto *kCur = reinterpret_cast<const float *>(
                static_cast<const char *>(kh->data) + b * kh->nb[3] + h * kh->nb[1]);
            auto *vCur = reinterpret_cast<const float *>(
                static_cast<const char *>(vh->data) + b * vh->nb[3] + h * vh->nb[1]);
            // Convert K and V for this (b, h) plane to contiguous FP16 ONCE.
            for (int t = 0; t < rows; ++t) {
                const float *ks = kCur + size_t(t) * kStride;
                const float *vs = vCur + size_t(t) * vStride;
                __fp16 *kd = kHalf + size_t(t) * 64;
                __fp16 *vd = vHalf + size_t(t) * 64;
#pragma unroll
                for (int j = 0; j < 64; j += 8) {
                    vst1q_f16(kd + j, vcombine_f16(vcvt_f16_f32(vld1q_f32(ks + j)), vcvt_f16_f32(vld1q_f32(ks + j + 4))));
                    vst1q_f16(vd + j, vcombine_f16(vcvt_f16_f32(vld1q_f32(vs + j)), vcvt_f16_f32(vld1q_f32(vs + j + 4))));
                }
            }
            for (int tc = 0; tc < tCache; ++tc) {
                if (tc + 4 < tCache) __builtin_prefetch(base + 128 * (tc + 4), 0, 1);
                const float *ks = base + size_t(tc) * 128;
                const float *vs = ks + 64;
                __fp16 *kd = kHalf + size_t(rows + tc) * 64;
                __fp16 *vd = vHalf + size_t(rows + tc) * 64;
#pragma unroll
                for (int j = 0; j < 64; j += 8) {
                    vst1q_f16(kd + j, vcombine_f16(vcvt_f16_f32(vld1q_f32(ks + j)), vcvt_f16_f32(vld1q_f32(ks + j + 4))));
                    vst1q_f16(vd + j, vcombine_f16(vcvt_f16_f32(vld1q_f32(vs + j)), vcvt_f16_f32(vld1q_f32(vs + j + 4))));
                }
            }
            for (int tile = 0; tile < tiles; ++tile) {
                const int start = tile * 4;
                const int active = std::min(4, rows - start);
                const float *in = qHead + size_t(start) * qStride;
                float16x8_t qh[4][8];
                for (int r = 0; r < 4; r++) {
                    const float *qp = in + (r % active) * qStride;
                    for (int j = 0; j < 8; j++) {
                        auto q0 = vmulq_n_f32(vld1q_f32(qp + j * 8), 0.125f);
                        auto q1 = vmulq_n_f32(vld1q_f32(qp + j * 8 + 4), 0.125f);
                        qh[r][j] = vcombine_f16(vcvt_f16_f32(q0), vcvt_f16_f32(q1));
                    }
                }
                float peak[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                const float *maskBase = mask ? static_cast<const float *>(mask->data) + (b * rows + start) * length : nullptr;
                // Precompute valid key indices once for this 4-query tile when masked.
                uint16_t validT[2048];
                int nValid = 0;
                if (maskBase) {
                    for (int t = 0; t < length; t++) {
                        bool ok = false;
                        for (int r = 0; r < active; r++)
                            if (maskBase[r * length + t] > -1e8f) { ok = true; break; }
                        if (ok) validT[nValid++] = uint16_t(t);
                        else for (int r = 0; r < active; r++) p[r][t] = -INFINITY;
                    }
                }
                auto scoreKey = [&](int t) {
                    const __fp16 *key = kHalf + size_t(t) * 64;
                    float16x8_t a[4]{}, d[4]{};
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        float16x8_t k0 = vld1q_f16(key + j * 8);
                        float16x8_t k1 = vld1q_f16(key + j * 8 + 8);
#pragma unroll
                        for (int r = 0; r < 4; r++) {
                            a[r] = vfmaq_f16(a[r], k0, qh[r][j]);
                            d[r] = vfmaq_f16(d[r], k1, qh[r][j + 1]);
                        }
                    }
                    for (int r = 0; r < active; r++) {
                        auto sh = vaddq_f16(a[r], d[r]);
                        float s = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(sh)), vcvt_f32_f16(vget_high_f16(sh))));
                        if (maskBase) s += maskBase[r * length + t];
                        if (s > peak[r]) peak[r] = s;
                        p[r][t] = s;
                    }
                };
                if (maskBase) {
                    for (int vi = 0; vi < nValid; ++vi) {
                        if (vi + 4 < nValid) __builtin_prefetch(kHalf + size_t(validT[vi + 4]) * 64, 0, 1);
                        scoreKey(validT[vi]);
                    }
                } else {
                    for (int t = 0; t < length; ++t) {
                        if (t + 4 < length) __builtin_prefetch(kHalf + size_t(t + 4) * 64, 0, 1);
                        scoreKey(t);
                    }
                }
                for (int r = 0; r < active; r++) {
                    float32x4_t vm = vdupq_n_f32(peak[r]), vsum = vdupq_n_f32(0);
                    int t = 0;
                    for (; t + 4 <= length; t += 4) {
                        auto e = fastExp4(vsubq_f32(vld1q_f32(p[r] + t), vm));
                        vst1q_f32(p[r] + t, e);
                        vsum = vaddq_f32(vsum, e);
                    }
                    float sum = vaddvq_f32(vsum);
                    for (; t < length; t++) { float a = expf(p[r][t] - peak[r]); p[r][t] = a; sum += a; }
                    float inv = 1.f / sum;
                    float32x4_t vi = vdupq_n_f32(inv);
                    for (t = 0; t + 8 <= length; t += 8) {
                        auto v0 = vmulq_f32(vld1q_f32(p[r] + t), vi);
                        auto v1 = vmulq_f32(vld1q_f32(p[r] + t + 4), vi);
                        vst1q_f32(p[r] + t, v0); vst1q_f32(p[r] + t + 4, v1);
                        vst1q_f16(ph[r] + t, vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
                    }
                    for (; t < length; t++) { p[r][t] *= inv; ph[r][t] = __fp16(p[r][t]); }
                }
                for (int r = active; r < 4; r++) memset(ph[r], 0, size_t(length) * 2);
                uint16_t actT[2048];
                int nAct = 0;
                if (maskBase) {
                    for (int vi = 0; vi < nValid; ++vi) {
                        int t = validT[vi];
                        float wsum = 0.f;
                        for (int r = 0; r < active; r++) wsum += p[r][t];
                        if (wsum > 1e-6f) actT[nAct++] = uint16_t(t);
                    }
                } else {
                    for (int t = 0; t < length; t++) {
                        float wsum = 0.f;
                        for (int r = 0; r < active; r++) wsum += p[r][t];
                        if (wsum > 1e-6f) actT[nAct++] = uint16_t(t);
                    }
                }
                for (int j = 0; j < 64; j += 32) {
                    float32x4_t acc[4][8]{};
                    for (int idx0 = 0; idx0 < nAct; idx0 += 64) {
                        int idx1 = std::min(nAct, idx0 + 64);
                        float16x8_t hacc[4][4]{};
                        for (int idx = idx0; idx < idx1; idx++) {
                            int t = actT[idx];
                            if (idx + 4 < idx1) __builtin_prefetch(vHalf + size_t(actT[idx + 4]) * 64 + j, 0, 1);
                            const __fp16 *v = vHalf + size_t(t) * 64 + j;
                            float16x8_t v0 = vld1q_f16(v), v1 = vld1q_f16(v + 8);
                            float16x8_t v2 = vld1q_f16(v + 16), v3 = vld1q_f16(v + 24);
#pragma unroll
                            for (int r = 0; r < 4; r++) {
                                float16x8_t w = vdupq_n_f16(ph[r][t]);
                                hacc[r][0] = vfmaq_f16(hacc[r][0], v0, w);
                                hacc[r][1] = vfmaq_f16(hacc[r][1], v1, w);
                                hacc[r][2] = vfmaq_f16(hacc[r][2], v2, w);
                                hacc[r][3] = vfmaq_f16(hacc[r][3], v3, w);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < 4; r++) {
#pragma unroll
                            for (int u = 0; u < 4; u++) {
                                acc[r][2 * u]     = vaddq_f32(acc[r][2 * u],     vcvt_f32_f16(vget_low_f16(hacc[r][u])));
                                acc[r][2 * u + 1] = vaddq_f32(acc[r][2 * u + 1], vcvt_f32_f16(vget_high_f16(hacc[r][u])));
                            }
                        }
                    }
                    for (int r = 0; r < active; r++) {
                        float *out = (float *)dst->data + ((b * rows + start + r) * heads + h) * 64 + j;
                        for (int u = 0; u < 8; u++) vst1q_f32(out + 4 * u, acc[r][u]);
                    }
                }
            }
        }
        if (flow && flow->attnFin.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            flow->attnJob.store(0, std::memory_order_relaxed);
            flow->attnFin.store(0, std::memory_order_relaxed);
        }
        if (!ith && flow) flow->attnMs += now() - t0;
    }
    // In-place KV cache shift + new [K,V] writeback without ggml_concat.
    // Operates on independent (b, h) planes in parallel using memmove.
    static void writeCache(ggml_tensor *dst, int ith, int nth, void *arg) noexcept {
        auto *kp = dst->src[0], *vp = dst->src[1], *prev = dst->src[2], *target = dst->src[3];
        const int writeFrames = int(reinterpret_cast<uintptr_t>(arg));
        const int dt = int(kp->ne[1]), H = int(kp->ne[2]), B = int(kp->ne[3]);
        const int keepOld = writeFrames - dt;
        const int planes = B * H;
        for (int pl = ith; pl < planes; pl += nth) {
            int h = pl % H, b = pl / H;
            char *dstBase = static_cast<char *>(target->data) + b * target->nb[3] + h * target->nb[2];
            const char *prevBase = static_cast<const char *>(prev->data) + b * prev->nb[3] + h * prev->nb[2];
            if (keepOld > 0) {
                if (target->nb[1] == 512 && prev->nb[1] == 512) {
                    memmove(dstBase + size_t(dt) * 512, prevBase, size_t(keepOld) * 512);
                } else {
                    for (int t = keepOld - 1; t >= 0; --t)
                        memmove(dstBase + size_t(dt + t) * target->nb[1], prevBase + size_t(t) * prev->nb[1], 512);
                }
            }
            const char *kBase = static_cast<const char *>(kp->data) + b * kp->nb[3] + h * kp->nb[2];
            const char *vBase = static_cast<const char *>(vp->data) + b * vp->nb[3] + h * vp->nb[2];
            for (int t = 0; t < dt; ++t) {
                char *row = dstBase + size_t(t) * target->nb[1];
                memcpy(row, kBase + size_t(t) * kp->nb[1], 256);
                memcpy(row + 256, vBase + size_t(t) * vp->nb[1], 256);
            }
        }
        if (!ith) static_cast<float *>(dst->data)[0] = 0.f;
    }
    static ggml_tensor *make(ggml_context *ctx, ggml_tensor *q, ggml_tensor *kh, ggml_tensor *vh,
                             ggml_tensor *cache, ggml_tensor *mask) {
        ggml_tensor *args[] = {q, kh, vh, cache, mask};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, q->ne[0] * q->ne[1], q->ne[2], q->ne[3], 1,
                              args, mask ? 5 : 4, run, GGML_N_TASKS_MAX, activeFlow);
    }
    static ggml_tensor *makeCacheWrite(ggml_context *ctx, ggml_tensor *kp, ggml_tensor *vp,
                                       ggml_tensor *prev, ggml_tensor *target, int64_t frames) {
        if (!activeFlow || !kp || !vp || !prev || !target || kp->ne[0] != 64 || vp->ne[0] != 64 ||
            kp->nb[0] != 4 || vp->nb[0] != 4 || prev->nb[0] != 4 || target->nb[0] != 4 ||
            frames <= kp->ne[1])
            return nullptr;
        ggml_tensor *args[] = {kp, vp, prev, target};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 4, writeCache,
                              GGML_N_TASKS_MAX, reinterpret_cast<void *>(uintptr_t(frames)));
    }
};
}
