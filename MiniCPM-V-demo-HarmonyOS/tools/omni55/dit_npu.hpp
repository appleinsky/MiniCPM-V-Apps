#pragma once
#include "ascend.hpp"
#include "ggml.h"
#include <arm_neon.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

namespace o55 {

// Fused Token2Mel DiT INT8xINT8 (16x32x16 MMAD.s8) NPU MegaKernel runtime
// (Kirin 9035 dav-l311 / Kirin X90 dav-l300):
//   - Mode 0 (Fused 2-layer DiT MLP): fc1(K1->N1)+b1+GELU -> in-L1-SRAM INT8 -> fc2(N1->N2)+b2
//     in ONE single NPU launch (ZERO DDR round-trip for 2048-wide hidden state!).
//   - Mode 1 (Fused Linear / CausalConv1d + optional bias): Y[M, N1] = X[M, K1]*W1 + b1
//     for qkv (512->1536), out_proj (512->512), conv1/conv2 (1536->512).
struct DitNpu {
    static constexpr size_t kMCap   = 128u;
    static constexpr size_t kKMax   = 2048u;
    static constexpr size_t kN1Max  = 2048u;
    static constexpr size_t kN2Max  = 512u;
    static constexpr size_t kWCap   = 1048576u; // 1.0 MB (512x2048 or 1536x512)

    OH_NNExecutor *ex = nullptr;
    NN_Tensor *in[9]{};
    NN_Tensor *out = nullptr;
    uint8_t *buf[10]{};
    bool ready = false;
    std::mutex mu;

    double execMs = 0.0, quantMs = 0.0, packMs = 0.0;
    unsigned mlpCalls = 0, convCalls = 0, linCalls = 0;

    struct PackedW {
        std::vector<int8_t> w;
        std::vector<float> d;
        int K = 0, N = 0;
    };
    struct MlpJob {
        DitNpu *npu = nullptr;
        const PackedW *w1 = nullptr;
        const PackedW *w2 = nullptr;
        const float *b1 = nullptr;
        const float *b2 = nullptr;
        int K1 = 0, N1 = 0, N2 = 0;
        std::atomic<int> qDone{0}, runDone{0}, outDone{0};
    };
    struct LinJob {
        DitNpu *npu = nullptr;
        const PackedW *w = nullptr;
        const float *b = nullptr;
        int K = 0, N = 0;
        std::atomic<int> qDone{0}, runDone{0}, outDone{0};
    };
    struct ConvJob {
        DitNpu *npu = nullptr;
        const PackedW *w = nullptr;
        const float *b = nullptr;
        int K = 0, Cin = 0, Cout = 0;
        std::atomic<int> qDone{0}, runDone{0}, outDone{0};
    };

    std::unordered_map<const void *, PackedW> linCache;
    std::unordered_map<const void *, PackedW> convCache;
    std::unordered_map<const void *, std::unique_ptr<MlpJob>> mlpJobs;
    std::unordered_map<const void *, std::unique_ptr<LinJob>> linJobs;
    std::unordered_map<const void *, std::unique_ptr<ConvJob>> convJobs;

    ~DitNpu() {
        for (auto &t : in) if (t) OH_NNTensor_Destroy(&t);
        if (out) OH_NNTensor_Destroy(&out);
        if (ex) OH_NNExecutor_Destroy(&ex);
    }

    void resetStats() {
        execMs = quantMs = packMs = 0.0;
        mlpCalls = convCalls = linCalls = 0;
    }

    // Pack [N, K] row-major float/fp16 weight into DaVinci INT8 fractal:
    // [N/128, K/128, 4(k32), 128(n), 32(k)] with per-row float32 dequant scales.
    static void packLinearWeight(PackedW &pw, const ggml_tensor *w) {
        const int K = int(w->ne[0]), N = int(w->ne[1]);
        pw.K = K; pw.N = N;
        pw.w.resize(size_t(K) * N);
        pw.d.resize(N);
        alignas(64) float row[2048];
        alignas(64) int8_t q[2048];
        for (int n = 0; n < N; ++n) {
            if (w->type == GGML_TYPE_F32) {
                memcpy(row, static_cast<const float *>(w->data) + size_t(n) * K, size_t(K) * 4);
            } else {
                const auto *s = static_cast<const __fp16 *>(w->data) + size_t(n) * K;
                for (int j = 0; j < K; ++j) row[j] = float(s[j]);
            }
            kirin_npu::quantizeVecToI8_NEON(row, q, pw.d[n], K);
            const size_t base = size_t(n / 128) * 128u * K + size_t(n % 128) * 32u;
            for (int j = 0; j < K; j += 32) {
                memcpy(pw.w.data() + base + size_t(j) * 128u, q + j, 32);
            }
        }
    }

    static void packConvWeight(PackedW &pw, const ggml_tensor *w) {
        const int Kt = int(w->ne[0]), Cin = int(w->ne[1]), Cout = int(w->ne[2]);
        const int K = Kt * Cin, N = Cout;
        pw.K = K; pw.N = N;
        pw.w.resize(size_t(K) * N);
        pw.d.resize(N);
        alignas(64) float row[2048];
        alignas(64) int8_t q[2048];
        for (int n = 0; n < N; ++n) {
            for (int c = 0; c < Cin; ++c) {
                for (int tap = 0; tap < Kt; ++tap) {
                    const size_t idx = (size_t(n) * Cin + c) * Kt + tap;
                    row[tap * Cin + c] = (w->type == GGML_TYPE_F32)
                        ? static_cast<const float *>(w->data)[idx]
                        : float(static_cast<const __fp16 *>(w->data)[idx]);
                }
            }
            kirin_npu::quantizeVecToI8_NEON(row, q, pw.d[n], K);
            const size_t base = size_t(n / 128) * 128u * K + size_t(n % 128) * 32u;
            for (int j = 0; j < K; j += 32) {
                memcpy(pw.w.data() + base + size_t(j) * 128u, q + j, 32);
            }
        }
    }

    const PackedW &getLinear(const ggml_tensor *w) {
        auto &pw = linCache[w->data];
        if (!pw.w.empty()) return pw;
        double t0 = now();
        packLinearWeight(pw, w);
        packMs += now() - t0;
        return pw;
    }

    const PackedW &getConv(const ggml_tensor *w) {
        auto &pw = convCache[w->data];
        if (!pw.w.empty()) return pw;
        double t0 = now();
        packConvWeight(pw, w);
        packMs += now() - t0;
        return pw;
    }

    bool init(const std::string &omcPath, FILE *log = nullptr) {
        struct stat st{};
        if (stat(omcPath.c_str(), &st) != 0 || st.st_size <= 0) {
            if (log) fprintf(log, "[DitNpu] skip: missing %s\n", omcPath.c_str());
            return false;
        }
        const size_t *ds = nullptr;
        uint32_t cnt = 0;
        if (OH_NNDevice_GetAllDevicesID(&ds, &cnt) != OH_NN_SUCCESS || cnt == 0) {
            if (log) fprintf(log, "[DitNpu] skip: no NNRT device\n");
            return false;
        }
        ex = kirin_npu::loadSuperKernelOmc(ds[0], omcPath);
        if (!ex) {
            if (log) fprintf(log, "[DitNpu] skip: loadSuperKernelOmc failed (%s)\n", omcPath.c_str());
            return false;
        }
        size_t sum = 0;
        const size_t minBytes[10] = {
            kMCap * kKMax,      // xIn  [128, 2048] i8
            kMCap * 4,          // xSc  [128] f32
            kWCap,              // w1   [1M] i8
            kN1Max * 4,         // d1   [2048] f32
            kN1Max * 4,         // b1   [2048] f32
            kWCap,              // w2   [1M] i8
            kN2Max * 4,         // d2   [512] f32
            kN2Max * 4,         // b2   [512] f32
            16 * 4,             // meta [16] i32
            kMCap * kN1Max * 2  // yOut [128, 2048] f16
        };
        for (int i = 0; i < 10; ++i) {
            NN_Tensor *&t = (i == 9) ? out : in[i];
            t = kirin_npu::allocSuperKernelTensor(ds[0], ex, i % 9, i < 9, sum);
            size_t sz = 0;
            if (!t || OH_NNTensor_GetSize(t, &sz) != OH_NN_SUCCESS || sz < minBytes[i]) {
                if (log) fprintf(log, "[DitNpu] skip: tensor[%d] sz=%zu < %zu\n", i, sz, minBytes[i]);
                return false;
            }
            buf[i] = static_cast<uint8_t *>(OH_NNTensor_GetDataBuffer(t));
            if (!buf[i]) return false;
        }
        return verify(log);
    }

    bool verify(FILE *log = nullptr) {
        constexpr int M = 32, K1 = 512, N1 = 2048, N2 = 512;
        std::vector<float> xF(M * K1), w1F(N1 * K1), b1F(N1), w2F(N2 * N1), b2F(N2);
        uint32_t rng = 0x2468ACE1u;
        auto nxt = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return (float(int32_t(rng) >> 16) / 32768.0f) * 0.2f;
        };
        for (auto &v : xF)  v = nxt();
        for (auto &v : w1F) v = nxt() * 0.5f;
        for (auto &v : b1F) v = nxt() * 0.1f;
        for (auto &v : w2F) v = nxt() * 0.5f;
        for (auto &v : b2F) v = nxt() * 0.1f;

        // Pack W1 & W2
        auto packRaw = [](const std::vector<float> &src, int K, int N, std::vector<int8_t> &wOut, std::vector<float> &dOut) {
            wOut.resize(size_t(K) * N);
            dOut.resize(N);
            alignas(64) int8_t q[2048];
            for (int n = 0; n < N; ++n) {
                kirin_npu::quantizeVecToI8_NEON(src.data() + size_t(n) * K, q, dOut[n], K);
                const size_t base = size_t(n / 128) * 128u * K + size_t(n % 128) * 32u;
                for (int j = 0; j < K; j += 32) memcpy(wOut.data() + base + size_t(j) * 128u, q + j, 32);
            }
        };
        std::vector<int8_t> w1Q, w2Q;
        std::vector<float> d1F, d2F;
        packRaw(w1F, K1, N1, w1Q, d1F);
        packRaw(w2F, N1, N2, w2Q, d2F);

        // Quantize X
        memset(buf[1], 0, kMCap * 4);
        auto *xDst = reinterpret_cast<int8_t *>(buf[0]);
        auto *xSc = reinterpret_cast<float *>(buf[1]);
        for (int r = 0; r < M; ++r) kirin_npu::quantizeVecToI8_NEON(xF.data() + r * K1, xDst + r * K1, xSc[r], K1);

        // CPU FP32 ref for Mode 1 (fc1 + b1) and Mode 0 (fc1 + b1 + GELU -> fc2 + b2)
        std::vector<float> h1Ref(M * N1), gRef(M * N1), y0Ref(M * N2);
        for (int r = 0; r < M; ++r) {
            for (int n = 0; n < N1; ++n) {
                float s = b1F[n];
                for (int k = 0; k < K1; ++k) s += xF[r * K1 + k] * w1F[n * K1 + k];
                h1Ref[r * N1 + n] = s;
                float u = 0.7978845608f * (s + 0.044715f * s * s * s);
                gRef[r * N1 + n] = 0.5f * s * (1.0f + std::tanh(u));
            }
            for (int n = 0; n < N2; ++n) {
                float s = b2F[n];
                for (int k = 0; k < N1; ++k) s += gRef[r * N1 + k] * w2F[n * N1 + k];
                y0Ref[r * N2 + n] = s;
            }
        }

        // Test Mode 1 (Single Linear + bias)
        memcpy(buf[2], w1Q.data(), w1Q.size());
        memcpy(buf[3], d1F.data(), N1 * 4);
        memcpy(buf[4], b1F.data(), N1 * 4);
        int32_t meta[16]{};
        meta[0] = 1; meta[1] = M; meta[2] = K1; meta[3] = N1; meta[4] = 0; meta[5] = 1; meta[6] = 0;
        memcpy(buf[8], meta, sizeof(meta));
        size_t used1[9] = {size_t(M) * K1, size_t(M) * 4, w1Q.size(), N1 * 4, N1 * 4, 0, 0, 0, sizeof(meta)};
        size_t outBytes1 = size_t(M) * N1 * 2;
        double t1 = now();
        OH_NN_ReturnCode rc1 = kirin_npu::kirinNpuRunSync(ex, in, 9, &out, 1, (1u << 5) | (1u << 6) | (1u << 7), used1, &outBytes1);
        double dt1 = now() - t1;
        if (rc1 != OH_NN_SUCCESS) {
            if (log) fprintf(log, "[DitNpu] verify mode1 rc=%d\n", int(rc1));
            return false;
        }
        double e1 = 0, n1 = 0;
        const auto *yH1 = reinterpret_cast<const __fp16 *>(buf[9]);
        for (int i = 0; i < M * N1; ++i) {
            double d = double(float(yH1[i])) - double(h1Ref[i]);
            e1 += d * d; n1 += double(h1Ref[i]) * double(h1Ref[i]);
        }
        double rel1 = std::sqrt(e1 / std::max(n1, 1e-12));

        // Test Mode 0 (Fused 2-layer MLP: fc1+b1+GELU -> in-SRAM INT8 -> fc2+b2)
        memcpy(buf[5], w2Q.data(), w2Q.size());
        memcpy(buf[6], d2F.data(), N2 * 4);
        memcpy(buf[7], b2F.data(), N2 * 4);
        meta[0] = 0; meta[1] = M; meta[2] = K1; meta[3] = N1; meta[4] = N2; meta[5] = 1; meta[6] = 1;
        memcpy(buf[8], meta, sizeof(meta));
        size_t used0[9] = {size_t(M) * K1, size_t(M) * 4, w1Q.size(), N1 * 4, N1 * 4, w2Q.size(), N2 * 4, N2 * 4, sizeof(meta)};
        size_t outBytes0 = size_t(M) * N2 * 2;
        double t0 = now();
        OH_NN_ReturnCode rc0 = kirin_npu::kirinNpuRunSync(ex, in, 9, &out, 1, 0u, used0, &outBytes0);
        double dt0 = now() - t0;
        if (rc0 != OH_NN_SUCCESS) {
            if (log) fprintf(log, "[DitNpu] verify mode0 rc=%d\n", int(rc0));
            return false;
        }
        double e0 = 0, n0 = 0;
        const auto *yH0 = reinterpret_cast<const __fp16 *>(buf[9]);
        for (int i = 0; i < M * N2; ++i) {
            double d = double(float(yH0[i])) - double(y0Ref[i]);
            e0 += d * d; n0 += double(y0Ref[i]) * double(y0Ref[i]);
        }
        double rel0 = std::sqrt(e0 / std::max(n0, 1e-12));

        if (rel0 < 0.035 && rel1 < 0.025) {
            ready = true;
            if (log) fprintf(log, "[DitNpu] verify PASS mode0_mlp_rel=%.5f (%.2fms) mode1_lin_rel=%.5f (%.2fms)\n",
                             rel0, dt0, rel1, dt1);
            return true;
        }
        if (log) fprintf(log, "[DitNpu] verify FAIL mode0_rel=%.5f mode1_rel=%.5f y1=(%.3f,%.3f,%.3f,%.3f) r1=(%.3f,%.3f,%.3f,%.3f) y0=(%.3f,%.3f) r0=(%.3f,%.3f) (disabling NPU DiT)\n",
                         rel0, rel1,
                         float(yH1[0]), float(yH1[1]), float(yH1[128]), float(yH1[2048]),
                         h1Ref[0], h1Ref[1], h1Ref[128], h1Ref[2048],
                         float(yH0[0]), float(yH0[1]), y0Ref[0], y0Ref[1]);
        ready = false;
        return false;
    }

    static void cvtOutF16ToF32(const __fp16 *src, float *dst, size_t n, int ith, int nth) {
        const size_t chunk = ((n / 8 + nth - 1) / nth) * 8;
        const size_t b0 = std::min(n, size_t(ith) * chunk);
        const size_t b1 = std::min(n, b0 + chunk);
        size_t i = b0;
        for (; i + 8 <= b1; i += 8) {
            float16x8_t v = vld1q_f16(src + i);
            vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(v)));
            vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(v)));
        }
        for (; i < b1; ++i) dst[i] = float(src[i]);
    }

    static void runMlp(ggml_tensor *dst, int ith, int nth, void *userdata) noexcept {
        auto &job = *static_cast<MlpJob *>(userdata);
        auto &npu = *job.npu;
        const auto *src = static_cast<const float *>(dst->src[0]->data);
        const int rows = ggml_nrows(dst);
        double tQ0 = ith ? 0.0 : now();

        // Cooperative row-wise INT8 quant directly into ION xIn/xSc
        const int r0 = (rows * ith) / nth;
        const int r1 = (rows * (ith + 1)) / nth;
        auto *xDst = reinterpret_cast<int8_t *>(npu.buf[0]);
        auto *xSc = reinterpret_cast<float *>(npu.buf[1]);
        for (int r = r0; r < r1; ++r) {
            kirin_npu::quantizeVecToI8_NEON(src + size_t(r) * job.K1, xDst + size_t(r) * job.K1, xSc[r], job.K1);
        }
        job.qDone.fetch_add(1, std::memory_order_release);
        while (job.qDone.load(std::memory_order_acquire) < nth) asm volatile("yield");

        if (ith == 0) {
            double tE0 = now();
            npu.quantMs += tE0 - tQ0;
            std::lock_guard<std::mutex> lk(npu.mu);
            kirin_npu::memcpyNtArm64(npu.buf[2], reinterpret_cast<const uint8_t *>(job.w1->w.data()), job.w1->w.size());
            memcpy(npu.buf[3], job.w1->d.data(), size_t(job.N1) * 4);
            if (job.b1) memcpy(npu.buf[4], job.b1, size_t(job.N1) * 4);
            kirin_npu::memcpyNtArm64(npu.buf[5], reinterpret_cast<const uint8_t *>(job.w2->w.data()), job.w2->w.size());
            memcpy(npu.buf[6], job.w2->d.data(), size_t(job.N2) * 4);
            if (job.b2) memcpy(npu.buf[7], job.b2, size_t(job.N2) * 4);
            int32_t meta[16]{};
            meta[0] = 0; meta[1] = rows; meta[2] = job.K1; meta[3] = job.N1; meta[4] = job.N2;
            meta[5] = job.b1 ? 1 : 0; meta[6] = job.b2 ? 1 : 0;
            memcpy(npu.buf[8], meta, sizeof(meta));
            const size_t used[9] = {
                size_t(rows) * job.K1, size_t(rows) * 4,
                job.w1->w.size(), size_t(job.N1) * 4, job.b1 ? size_t(job.N1) * 4 : 0u,
                job.w2->w.size(), size_t(job.N2) * 4, job.b2 ? size_t(job.N2) * 4 : 0u,
                sizeof(meta)
            };
            size_t outBytes = size_t(rows) * job.N2 * 2;
            (void)kirin_npu::kirinNpuRunSync(npu.ex, npu.in, 9, &npu.out, 1, 0u, used, &outBytes);
            npu.execMs += now() - tE0;
            ++npu.mlpCalls;
            job.runDone.store(1, std::memory_order_release);
        } else {
            while (!job.runDone.load(std::memory_order_acquire)) asm volatile("yield");
        }

        cvtOutF16ToF32(reinterpret_cast<const __fp16 *>(npu.buf[9]),
                       static_cast<float *>(dst->data), size_t(rows) * job.N2, ith, nth);
        if (job.outDone.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            job.qDone.store(0, std::memory_order_relaxed);
            job.runDone.store(0, std::memory_order_relaxed);
            job.outDone.store(0, std::memory_order_relaxed);
        }
    }

    static void runLinear(ggml_tensor *dst, int ith, int nth, void *userdata) noexcept {
        auto &job = *static_cast<LinJob *>(userdata);
        auto &npu = *job.npu;
        const auto *src = static_cast<const float *>(dst->src[1]->data);
        const int rows = ggml_nrows(dst);
        double tQ0 = ith ? 0.0 : now();

        const int r0 = (rows * ith) / nth;
        const int r1 = (rows * (ith + 1)) / nth;
        auto *xDst = reinterpret_cast<int8_t *>(npu.buf[0]);
        auto *xSc = reinterpret_cast<float *>(npu.buf[1]);
        for (int r = r0; r < r1; ++r) {
            kirin_npu::quantizeVecToI8_NEON(src + size_t(r) * job.K, xDst + size_t(r) * job.K, xSc[r], job.K);
        }
        job.qDone.fetch_add(1, std::memory_order_release);
        while (job.qDone.load(std::memory_order_acquire) < nth) asm volatile("yield");

        if (ith == 0) {
            double tE0 = now();
            npu.quantMs += tE0 - tQ0;
            std::lock_guard<std::mutex> lk(npu.mu);
            kirin_npu::memcpyNtArm64(npu.buf[2], reinterpret_cast<const uint8_t *>(job.w->w.data()), job.w->w.size());
            memcpy(npu.buf[3], job.w->d.data(), size_t(job.N) * 4);
            if (job.b) memcpy(npu.buf[4], job.b, size_t(job.N) * 4);
            int32_t meta[16]{};
            meta[0] = 1; meta[1] = rows; meta[2] = job.K; meta[3] = job.N; meta[4] = 0;
            meta[5] = job.b ? 1 : 0; meta[6] = 0;
            memcpy(npu.buf[8], meta, sizeof(meta));
            const size_t used[9] = {
                size_t(rows) * job.K, size_t(rows) * 4,
                job.w->w.size(), size_t(job.N) * 4, job.b ? size_t(job.N) * 4 : 0u,
                0, 0, 0, sizeof(meta)
            };
            size_t outBytes = size_t(rows) * job.N * 2;
            const uint32_t sm = (1u << 5) | (1u << 6) | (1u << 7) | (job.b ? 0u : (1u << 4));
            (void)kirin_npu::kirinNpuRunSync(npu.ex, npu.in, 9, &npu.out, 1, sm, used, &outBytes);
            npu.execMs += now() - tE0;
            ++npu.linCalls;
            job.runDone.store(1, std::memory_order_release);
        } else {
            while (!job.runDone.load(std::memory_order_acquire)) asm volatile("yield");
        }

        cvtOutF16ToF32(reinterpret_cast<const __fp16 *>(npu.buf[9]),
                       static_cast<float *>(dst->data), size_t(rows) * job.N, ith, nth);
        if (job.outDone.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            job.qDone.store(0, std::memory_order_relaxed);
            job.runDone.store(0, std::memory_order_relaxed);
            job.outDone.store(0, std::memory_order_relaxed);
        }
    }

    static void runCausalConv(ggml_tensor *dst, int ith, int nth, void *userdata) noexcept {
        auto &job = *static_cast<ConvJob *>(userdata);
        auto &npu = *job.npu;
        const auto *cache = dst->src[0];
        const auto *x = dst->src[1];
        const int Cin = job.Cin, Kt = job.K, pad = Kt - 1, dt = int(x->ne[1]), B = int(x->ne[2]);
        const int rows = dt * B;
        const int kEff = Kt * Cin;
        double tQ0 = ith ? 0.0 : now();

        auto framePtr = [&](int b, int u) -> const float * {
            if (u < pad) return reinterpret_cast<const float *>(
                static_cast<const char *>(cache->data) + size_t(b) * cache->nb[2] + size_t(u) * cache->nb[1]);
            return reinterpret_cast<const float *>(
                static_cast<const char *>(x->data) + size_t(b) * x->nb[2] + size_t(u - pad) * x->nb[1]);
        };

        const int r0 = (rows * ith) / nth;
        const int r1 = (rows * (ith + 1)) / nth;
        auto *xDst = reinterpret_cast<int8_t *>(npu.buf[0]);
        auto *xSc = reinterpret_cast<float *>(npu.buf[1]);
        alignas(64) float tmp[2048];
        for (int r = r0; r < r1; ++r) {
            const int bi = r / dt, ti = r % dt;
            for (int tap = 0; tap < Kt; ++tap) memcpy(tmp + tap * Cin, framePtr(bi, ti + tap), size_t(Cin) * 4);
            kirin_npu::quantizeVecToI8_NEON(tmp, xDst + size_t(r) * kEff, xSc[r], kEff);
        }
        job.qDone.fetch_add(1, std::memory_order_release);
        while (job.qDone.load(std::memory_order_acquire) < nth) asm volatile("yield");

        if (ith == 0) {
            double tE0 = now();
            npu.quantMs += tE0 - tQ0;
            std::lock_guard<std::mutex> lk(npu.mu);
            kirin_npu::memcpyNtArm64(npu.buf[2], reinterpret_cast<const uint8_t *>(job.w->w.data()), job.w->w.size());
            memcpy(npu.buf[3], job.w->d.data(), size_t(job.Cout) * 4);
            if (job.b) memcpy(npu.buf[4], job.b, size_t(job.Cout) * 4);
            int32_t meta[16]{};
            meta[0] = 1; meta[1] = rows; meta[2] = kEff; meta[3] = job.Cout; meta[4] = 0;
            meta[5] = job.b ? 1 : 0; meta[6] = 0;
            memcpy(npu.buf[8], meta, sizeof(meta));
            const size_t used[9] = {
                size_t(rows) * kEff, size_t(rows) * 4,
                job.w->w.size(), size_t(job.Cout) * 4, job.b ? size_t(job.Cout) * 4 : 0u,
                0, 0, 0, sizeof(meta)
            };
            size_t outBytes = size_t(rows) * job.Cout * 2;
            const uint32_t sm = (1u << 5) | (1u << 6) | (1u << 7) | (job.b ? 0u : (1u << 4));
            (void)kirin_npu::kirinNpuRunSync(npu.ex, npu.in, 9, &npu.out, 1, sm, used, &outBytes);
            npu.execMs += now() - tE0;
            ++npu.convCalls;
            job.runDone.store(1, std::memory_order_release);
        } else {
            while (!job.runDone.load(std::memory_order_acquire)) asm volatile("yield");
        }

        cvtOutF16ToF32(reinterpret_cast<const __fp16 *>(npu.buf[9]),
                       static_cast<float *>(dst->data), size_t(rows) * job.Cout, ith, nth);
        if (job.outDone.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            job.qDone.store(0, std::memory_order_relaxed);
            job.runDone.store(0, std::memory_order_relaxed);
            job.outDone.store(0, std::memory_order_relaxed);
        }
    }

    ggml_tensor *makeMlp(
        ggml_context *ctx, ggml_tensor *x,
        ggml_tensor *w1, ggml_tensor *b1, ggml_tensor *w2, ggml_tensor *b2)
    {
        if (!ready || !x || !w1 || !w2 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) return nullptr;
        const int rows = ggml_nrows(x);
        const int K1 = int(w1->ne[0]), N1 = int(w1->ne[1]);
        const int K2 = int(w2->ne[0]), N2 = int(w2->ne[1]);
        if (rows < 16 || rows > int(kMCap) || x->ne[0] != K1 || K2 != N1) return nullptr;
        if (K1 % 128 || N1 % 128 || N2 % 128 || K1 > int(kKMax) || N1 > int(kN1Max) || N2 > int(kN2Max))
            return nullptr;
        if (size_t(K1) * N1 > kWCap || size_t(K2) * N2 > kWCap) return nullptr;
        if ((w1->type != GGML_TYPE_F32 && w1->type != GGML_TYPE_F16) ||
            (w2->type != GGML_TYPE_F32 && w2->type != GGML_TYPE_F16)) return nullptr;
        if ((b1 && (b1->type != GGML_TYPE_F32 || !ggml_is_contiguous(b1))) ||
            (b2 && (b2->type != GGML_TYPE_F32 || !ggml_is_contiguous(b2)))) return nullptr;

        auto &slot = mlpJobs[w1->data];
        if (!slot) {
            slot = std::make_unique<MlpJob>();
            slot->npu = this;
            slot->w1 = &getLinear(w1);
            slot->w2 = &getLinear(w2);
            slot->b1 = b1 ? static_cast<const float *>(b1->data) : nullptr;
            slot->b2 = b2 ? static_cast<const float *>(b2->data) : nullptr;
            slot->K1 = K1; slot->N1 = N1; slot->N2 = N2;
        }
        MlpJob *jp = slot.get();
        ggml_tensor *args[1] = {x};
        auto *node = ggml_custom_4d(ctx, GGML_TYPE_F32, N2, x->ne[1], x->ne[2], x->ne[3],
                                    args, 1, runMlp, GGML_N_TASKS_MAX, jp);
        ggml_set_name(node, "o55.npu_dit_mlp");
        return node;
    }

    ggml_tensor *makeLinear(ggml_context *ctx, ggml_tensor *w, ggml_tensor *x) {
        if (!ready || !w || !x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) return nullptr;
        const int rows = ggml_nrows(x);
        const int K = int(w->ne[0]), N = int(w->ne[1]);
        if (rows < 16 || rows > int(kMCap) || x->ne[0] != K) return nullptr;
        if (K % 128 || N % 128 || K > int(kKMax) || N > int(kN1Max) || size_t(K) * N > kWCap) return nullptr;
        auto &slot = linJobs[w->data];
        if (!slot) {
            slot = std::make_unique<LinJob>();
            slot->npu = this;
            slot->w = &getLinear(w);
            slot->b = nullptr;
            slot->K = K; slot->N = N;
        }
        LinJob *jp = slot.get();
        ggml_tensor *args[2] = {w, x};
        auto *node = ggml_custom_4d(ctx, GGML_TYPE_F32, N, x->ne[1], x->ne[2], x->ne[3],
                                    args, 2, runLinear, GGML_N_TASKS_MAX, jp);
        ggml_set_name(node, "o55.npu_dit_lin");
        return node;
    }

    ggml_tensor *makeCausalConv(
        ggml_context *ctx, ggml_tensor *w, ggml_tensor *bias, ggml_tensor *cache_in, ggml_tensor *x)
    {
        if (!ready || !w || !cache_in || !x) return nullptr;
        const int Kt = int(w->ne[0]), Cin = int(w->ne[1]), Cout = int(w->ne[2]);
        const int dt = int(x->ne[1]), B = int(x->ne[2]);
        const int rows = dt * B, kEff = Kt * Cin;
        if (rows < 16 || rows > int(kMCap) || kEff % 128 || Cout % 128 ||
            kEff > int(kKMax) || Cout > int(kN1Max) || size_t(kEff) * Cout > kWCap) return nullptr;
        auto &slot = convJobs[w->data];
        if (!slot) {
            slot = std::make_unique<ConvJob>();
            slot->npu = this;
            slot->w = &getConv(w);
            slot->b = bias ? static_cast<const float *>(bias->data) : nullptr;
            slot->K = Kt; slot->Cin = Cin; slot->Cout = Cout;
        }
        ConvJob *jp = slot.get();
        ggml_tensor *args[3] = {cache_in, x, bias};
        auto *node = ggml_custom_4d(ctx, GGML_TYPE_F32, Cout, dt, B, 1,
                                    args, bias ? 3 : 2, runCausalConv, GGML_N_TASKS_MAX, jp);
        ggml_set_name(node, "o55.npu_dit_conv");
        return node;
    }
};

} // namespace o55
