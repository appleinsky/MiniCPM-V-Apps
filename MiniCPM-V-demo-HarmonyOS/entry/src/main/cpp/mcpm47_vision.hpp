#pragma once

// =================================================================================================
// mcpm47_vision.hpp: Streaming Zero-RAM-Impact Vision Encoder for MiniCPM-V-4.7-1B on Kirin 9050
//   - Accepts in-memory PNG/JPEG/BMP/WebP bytes (decoded via stb_image) or RGB pixel buffer
//   - Streams mcpm47_vision_s8.bin (535.8 MiB) layer-by-layer via pread() + POSIX_FADV_DONTNEED
//   - Executes ALL 27 SigLIP2 layers + vit_merger (after layer 6) + model.merger.mlp.0 on Kirin 9050
//     4-AIC NPU via qwen4_vision_s8s8_9050_m256.omc (reusing 1 single ~13.5 MiB ION workspace)
//   - Freed immediately upon return -> ZERO persistent RAM impact!
// =================================================================================================

#include "mcpm47_runtime.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace mcpm47 {

static inline void fastWht128(float * __restrict data, int totalDim) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int base = 0; base < totalDim; base += 128) {
        float * x = data + base;
        for (int i = 0; i < 128; i += 2) {
            float a = x[i], b = x[i + 1];
            x[i] = a + b; x[i + 1] = a - b;
        }
        for (int i = 0; i < 128; i += 4) {
            float a0 = x[i], a1 = x[i + 1], b0 = x[i + 2], b1 = x[i + 3];
            x[i] = a0 + b0; x[i + 1] = a1 + b1;
            x[i + 2] = a0 - b0; x[i + 3] = a1 - b1;
        }
        for (int len = 4; len < 128; len <<= 1) {
            const int step = len << 1;
            for (int i = 0; i < 128; i += step) {
                float * p0 = x + i;
                float * p1 = p0 + len;
#if defined(__aarch64__)
                for (int j = 0; j < len; j += 4) {
                    float32x4_t a = vld1q_f32(p0 + j);
                    float32x4_t b = vld1q_f32(p1 + j);
                    vst1q_f32(p0 + j, vaddq_f32(a, b));
                    vst1q_f32(p1 + j, vsubq_f32(a, b));
                }
#else
                for (int j = 0; j < len; ++j) {
                    float a = p0[j], b = p1[j];
                    p0[j] = a + b; p1[j] = a - b;
                }
#endif
            }
        }
#if defined(__aarch64__)
        const float32x4_t vS = vdupq_n_f32(kInvSqrt128);
        for (int i = 0; i < 128; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vS));
#else
        for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
#endif
    }
}

static inline void layerNormRows(const float * x, const float * w, const float * b, float * y,
                                 int M, int D, float eps = 1e-6f) {
    for (int r = 0; r < M; ++r) {
        const float * xr = x + (size_t)r * D;
        float * yr = y + (size_t)r * D;
        double sum = 0.0;
        for (int i = 0; i < D; ++i) sum += (double)xr[i];
        float mean = (float)(sum / (double)D);
        double var = 0.0;
        for (int i = 0; i < D; ++i) { float d = xr[i] - mean; var += (double)d * d; }
        float inv = 1.0f / sqrtf((float)(var / (double)D) + eps);
        for (int i = 0; i < D; ++i) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

static inline void geluTanhInPlace(float * x, size_t n) {
    constexpr float kC = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(kC * (v + 0.044715f * v * v * v)));
    }
}

static inline void geluExactInPlace(float * x, size_t n) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    }
}

static inline void resizeRgbToChwNorm(const uint8_t * rgb, int srcW, int srcH,
                                      int outH, int outW, std::vector<float> & chwOut) {
    chwOut.assign((size_t)3 * outH * outW, 0.0f);
    const size_t rowStride = (size_t)srcW * 3u;
    for (int y = 0; y < outH; ++y) {
        float fy = ((float)y + 0.5f) * (float)srcH / (float)outH - 0.5f;
        int y0 = std::max(0, std::min(srcH - 1, (int)floorf(fy)));
        int y1 = std::max(0, std::min(srcH - 1, y0 + 1));
        float wy = std::max(0.0f, std::min(1.0f, fy - (float)y0));
        const uint8_t * r0 = rgb + (size_t)y0 * rowStride;
        const uint8_t * r1 = rgb + (size_t)y1 * rowStride;
        for (int x = 0; x < outW; ++x) {
            float fx = ((float)x + 0.5f) * (float)srcW / (float)outW - 0.5f;
            int x0 = std::max(0, std::min(srcW - 1, (int)floorf(fx)));
            int x1 = std::max(0, std::min(srcW - 1, x0 + 1));
            float wx = std::max(0.0f, std::min(1.0f, fx - (float)x0));
            for (int c = 0; c < 3; ++c) {
                float p00 = (float)r0[x0 * 3 + c], p01 = (float)r0[x1 * 3 + c];
                float p10 = (float)r1[x0 * 3 + c], p11 = (float)r1[x1 * 3 + c];
                float v = (p00 * (1.0f - wx) + p01 * wx) * (1.0f - wy) +
                          (p10 * (1.0f - wx) + p11 * wx) * wy;
                chwOut[((size_t)c * outH + y) * outW + x] = v * (2.0f / 255.0f) - 1.0f;
            }
        }
    }
}

struct VisLinearDesc {
    int N = 0, K = 0, Np = 0, Kp = 0;
    uint64_t wOff = 0, scOff = 0, bOff = 0;
    static VisLinearDesc fromJson(const JVal * j) {
        VisLinearDesc d{};
        if (!j) return d;
        d.N = j->get("N")->asInt(); d.K = j->get("K")->asInt();
        d.Np = j->get("Np")->asInt(); d.Kp = j->get("Kp")->asInt();
        d.wOff = j->get("w_off")->asU64(); d.scOff = j->get("sc_off")->asU64(); d.bOff = j->get("b_off")->asU64();
        return d;
    }
};

// Self-contained Streaming Vision Encoder from decoded RGB buffer [srcH, srcW, 3]:
// Encodes image to [N_vis, 1024] FP16 and immediately destroys ALL Vision ION!
static inline bool encodeVisionRgbStreaming(
    size_t devId, const std::string & dataDir, const Mcpm47Banks & banks,
    const uint8_t * rgb, int srcW, int srcH,
    int gridPatches, // e.g. 24 -> 336x336 -> 576 patches -> vit_merger 144 -> merger 36 visual tokens
    std::vector<uint16_t> & outVisEmbFp16, int & outNumVisToks, double & outMs, double & outPeakVisIonMiB)
{
    double t0 = nowMs();
    if (!rgb || srcW <= 0 || srcH <= 0) return false;
    const int imgH = gridPatches * 14, imgW = gridPatches * 14;
    std::vector<float> imgChw;
    resizeRgbToChwNorm(rgb, srcW, srcH, imgH, imgW, imgChw);

    int vfd = open(banks.source(dataDir, "mcpm47_vision_s8.bin").c_str(), O_RDONLY);
    if (vfd < 0) return false;
    uint8_t magic[16];
    if (!preadAll(vfd, magic, 16, banks.vision) || memcmp(magic, "MCPM47V8", 8) != 0) {
        close(vfd); return false;
    }
    uint64_t jlen = 0; memcpy(&jlen, magic + 8, 8);
    if (jlen > (16u << 20)) { close(vfd); return false; }
    std::string jstr((size_t)jlen, '\0');
    if (!preadAll(vfd, &jstr[0], (size_t)jlen, banks.vision + 16)) { close(vfd); return false; }
    const uint64_t blobBase = banks.vision + ((16ULL + jlen + 4095ULL) / 4096ULL) * 4096ULL;

    JVal vman;
    { JParser jp{jstr.data(), 0, jstr.size()}; if (!jp.parse(vman)) { close(vfd); return false; } }

    NnModelHandle mVis;
    if (!mVis.load(devId, dataDir + "/qwen4_vision_s8s8_9050_m256.omc")) { close(vfd); return false; }
    size_t visIon = 0;
    IonTensor xIn, xSc, wI8, wRowD, bias, meta, yOut;
    bool ok = xIn.allocFromExec(devId, mVis.exec, 0, true, visIon) &&
              xSc.allocFromExec(devId, mVis.exec, 1, true, visIon) &&
              wI8.allocFromExec(devId, mVis.exec, 2, true, visIon) &&
              wRowD.allocFromExec(devId, mVis.exec, 3, true, visIon) &&
              bias.allocFromExec(devId, mVis.exec, 4, true, visIon) &&
              meta.allocFromExec(devId, mVis.exec, 5, true, visIon) &&
              yOut.allocFromExec(devId, mVis.exec, 0, false, visIon);
    auto cleanup = [&]() {
        xIn.freeTensor(); xSc.freeTensor(); wI8.freeTensor(); wRowD.freeTensor();
        bias.freeTensor(); meta.freeTensor(); yOut.freeTensor();
        mVis.destroy();
        posix_fadvise(vfd, 0, 0, POSIX_FADV_DONTNEED);
        close(vfd);
    };
    if (!ok) { cleanup(); return false; }
    outPeakVisIonMiB = (double)visIon / 1048576.0;

    ThreadPool pool(8);

    auto runVisLinear = [&](const VisLinearDesc & d, const float * xF, int M, float * yF, bool addRes) {
        const int maxNByW    = (int)((wI8.bytes / (size_t)std::min(d.Kp, 4608)) / 128u) * 128;
        const int maxNByOut  = (int)((yOut.bytes / (256u * 2u)) / 128u) * 128;
        const int maxNBySc   = (int)((wRowD.bytes / 4u) / 128u) * 128;
        const int maxNByBias = (int)((bias.bytes / 4u) / 128u) * 128;
        const int nChunk = std::max(128, std::min({d.Np, maxNByW, maxNByOut, maxNBySc, maxNByBias}));
        const int kChunk = 4608;

        int8_t  * xI8Ptr = (int8_t  *)xIn.ptr;
        float   * xScPtr = (float   *)xSc.ptr;
        int32_t * mPtr   = (int32_t *)meta.ptr;
        const uint16_t * yH = (const uint16_t *)yOut.ptr;

        for (int k0 = 0; k0 < d.Kp; k0 += kChunk) {
            const int curKp = std::min(kChunk, d.Kp - k0);
            const int curKValid = std::max(0, std::min(curKp, d.K - k0));
            const bool isFirstK = (k0 == 0);
            const bool accumIntoY = addRes || !isFirstK;

            // N-tiling loop (each 128 output rows = 128 * d.Kp bytes; each K-tile inside = 128 * curKp bytes!)
            for (int n0 = 0; n0 < d.Np; n0 += nChunk) {
                const int curNp = std::min(nChunk, d.Np - n0);
                const int curNValid = std::max(0, std::min(curNp, d.N - n0));
                if (curNValid <= 0) continue;

                if (k0 == 0 && curKp == d.Kp) {
                    const size_t wBytes = (size_t)curNp * (size_t)d.Kp;
                    preadAll(vfd, wI8.ptr, wBytes, blobBase + d.wOff + (uint64_t)n0 * (uint64_t)d.Kp);
                } else {
                    const int nTiles = curNp / 128;
                    for (int nt = 0; nt < nTiles; ++nt) {
                        uint64_t srcOff = blobBase + d.wOff +
                            ((uint64_t)(n0 / 128 + nt) * (uint64_t)d.Kp + (uint64_t)k0) * 128ULL;
                        preadAll(vfd, (uint8_t *)wI8.ptr + (size_t)nt * 128u * (size_t)curKp,
                                 128u * (size_t)curKp, srcOff);
                    }
                }
                preadAll(vfd, wRowD.ptr, (size_t)curNp * 4u, blobBase + d.scOff + (uint64_t)n0 * 4u);
                if (isFirstK) {
                    preadAll(vfd, bias.ptr, (size_t)curNp * 4u, blobBase + d.bOff + (uint64_t)n0 * 4u);
                } else {
                    memset(bias.ptr, 0, (size_t)curNp * 4u);
                }

                for (int r0 = 0; r0 < M; r0 += 256) {
                    const int curM = std::min(256, M - r0);
                    pool.parallelFor(curM, [&](int b0, int b1) {
                        alignas(64) float tmp[4608];
                        for (int r = b0; r < b1; ++r) {
                            if (curKValid > 0) {
                                memcpy(tmp, xF + (size_t)(r0 + r) * (size_t)d.K + (size_t)k0, (size_t)curKValid * 4u);
                            }
                            if (curKp > curKValid) {
                                memset(tmp + curKValid, 0, (size_t)(curKp - curKValid) * 4u);
                            }
                            fastWht128(tmp, curKp);
                            float am = 1e-12f;
                            for (int i = 0; i < curKp; ++i) am = std::max(am, fabsf(tmp[i]));
                            float sc = am / 127.0f, inv = 127.0f / am;
                            xScPtr[r] = sc;
                            int8_t * dst = xI8Ptr + (size_t)r * 4608u;
                            for (int i = 0; i < curKp; ++i) {
                                int q = (int)lrintf(tmp[i] * inv);
                                dst[i] = (int8_t)std::max(-127, std::min(127, q));
                            }
                        }
                    }, 8);

                    mPtr[0] = curM; mPtr[1] = curNp; mPtr[2] = curKp; mPtr[3] = 1; mPtr[4] = 0; mPtr[5] = curNp;
                    NN_Tensor * ins[6]  = { xIn.t, xSc.t, wI8.t, wRowD.t, bias.t, meta.t };
                    NN_Tensor * outs[1] = { yOut.t };
                    OH_NNExecutor_RunSync(mVis.exec, ins, 6, outs, 1);

                    for (int r = 0; r < curM; ++r) {
                        const uint16_t * srcR = yH + (size_t)r * (size_t)curNp;
                        float * dstR = yF + (size_t)(r0 + r) * (size_t)d.N + (size_t)n0;
                        if (!accumIntoY) {
                            fp16ToF32Vec(srcR, dstR, curNValid);
                        } else {
                            for (int c = 0; c < curNValid; ++c) dstR[c] += fp16ToF32(srcR[c]);
                        }
                    }
                }
            }
        }
        posix_fadvise(vfd, (off_t)(blobBase + d.wOff), (off_t)((size_t)d.Np * (size_t)d.Kp), POSIX_FADV_DONTNEED);
    };

    auto runBidirAttn = [&](const float * qkv, float * out, int nWin, int winLen) {
        constexpr int nH = 16, hD = 72, dim = 1152;
        const float scale = 1.0f / sqrtf((float)hD);
        pool.parallelFor(nWin * nH, [&](int task0, int task1) {
            std::vector<float> sc((size_t)winLen);
            for (int task = task0; task < task1; ++task) {
                int w = task / nH, h = task % nH;
                int baseTok = w * winLen;
                for (int i = 0; i < winLen; ++i) {
                    const float * qi = qkv + (size_t)(baseTok + i) * (3 * dim) + h * hD;
                    float mx = -1e30f;
                    for (int j = 0; j < winLen; ++j) {
                        const float * kj = qkv + (size_t)(baseTok + j) * (3 * dim) + dim + h * hD;
                        float s = 0.0f;
                        for (int d = 0; d < hD; ++d) s += qi[d] * kj[d];
                        s *= scale;
                        sc[(size_t)j] = s;
                        if (s > mx) mx = s;
                    }
                    float sm = 0.0f;
                    for (int j = 0; j < winLen; ++j) { sc[(size_t)j] = expf(sc[(size_t)j] - mx); sm += sc[(size_t)j]; }
                    float inv = 1.0f / (sm + 1e-12f);
                    float * oi = out + (size_t)(baseTok + i) * dim + h * hD;
                    memset(oi, 0, hD * 4u);
                    for (int j = 0; j < winLen; ++j) {
                        float p = sc[(size_t)j] * inv;
                        const float * vj = qkv + (size_t)(baseTok + j) * (3 * dim) + 2 * dim + h * hD;
                        for (int d = 0; d < hD; ++d) oi[d] += p * vj[d];
                    }
                }
            }
        }, 1);
    };

    int hP = gridPatches, wP = gridPatches;
    int nTok = hP * wP;
    std::vector<float> hidden((size_t)nTok * 1152u, 0.0f);
    {
        std::vector<float> pw(1152u * 3u * 14u * 14u), pb(1152u);
        std::vector<uint16_t> posH(4900u * 1152u);
        preadAll(vfd, pw.data(),   pw.size() * 4u,   blobBase + vman.get("patch_w")->asU64());
        preadAll(vfd, pb.data(),   pb.size() * 4u,   blobBase + vman.get("patch_b")->asU64());
        preadAll(vfd, posH.data(), posH.size() * 2u, blobBase + vman.get("pos_emb")->asU64());
        pool.parallelFor(nTok, [&](int p0, int p1) {
            for (int p = p0; p < p1; ++p) {
                int pr = p / wP, pc = p % wP;
                int sr = std::min(69, (int)floorf(((float)pr + 0.5f) * 70.0f / (float)hP));
                int sc = std::min(69, (int)floorf(((float)pc + 0.5f) * 70.0f / (float)wP));
                const uint16_t * pe = posH.data() + (size_t)(sr * 70 + sc) * 1152u;
                float * dst = hidden.data() + (size_t)p * 1152u;
                for (int d = 0; d < 1152; ++d) {
                    const float * wd = pw.data() + (size_t)d * 588u;
                    float acc = pb[(size_t)d] + fp16ToF32(pe[d]);
                    for (int c = 0; c < 3; ++c) {
                        for (int dy = 0; dy < 14; ++dy) {
                            const float * imgR = imgChw.data() + ((size_t)c * imgH + pr * 14 + dy) * imgW + pc * 14;
                            const float * wR   = wd + (c * 14 + dy) * 14;
                            for (int dx = 0; dx < 14; ++dx) acc += wR[dx] * imgR[dx];
                        }
                    }
                    dst[d] = acc;
                }
            }
        }, 4);
    }

    std::vector<float> lnW(4608), lnB(4608);
    std::vector<float> normBuf((size_t)nTok * 1152u);
    std::vector<float> qkvBuf((size_t)nTok * 3456u);
    std::vector<float> attBuf((size_t)nTok * 1152u);
    std::vector<float> mlpBuf((size_t)nTok * 4304u);

    const auto & layers = vman.get("layers")->arr;
    const int insertLayerId = vman.get("insert_layer_id")->asInt(6);

    for (int vl = 0; vl < (int)layers.size(); ++vl) {
        const JVal & lj = layers[(size_t)vl];
        preadAll(vfd, lnW.data(), 1152u * 4u, blobBase + lj.get("ln1_w")->asU64());
        preadAll(vfd, lnB.data(), 1152u * 4u, blobBase + lj.get("ln1_b")->asU64());
        layerNormRows(hidden.data(), lnW.data(), lnB.data(), normBuf.data(), nTok, 1152);
        runVisLinear(VisLinearDesc::fromJson(lj.get("qkv")), normBuf.data(), nTok, qkvBuf.data(), false);
        runBidirAttn(qkvBuf.data(), attBuf.data(), 1, nTok);
        runVisLinear(VisLinearDesc::fromJson(lj.get("out")), attBuf.data(), nTok, hidden.data(), true);

        preadAll(vfd, lnW.data(), 1152u * 4u, blobBase + lj.get("ln2_w")->asU64());
        preadAll(vfd, lnB.data(), 1152u * 4u, blobBase + lj.get("ln2_b")->asU64());
        layerNormRows(hidden.data(), lnW.data(), lnB.data(), normBuf.data(), nTok, 1152);
        runVisLinear(VisLinearDesc::fromJson(lj.get("fc1")), normBuf.data(), nTok, mlpBuf.data(), false);
        geluTanhInPlace(mlpBuf.data(), (size_t)nTok * 4304u);
        runVisLinear(VisLinearDesc::fromJson(lj.get("fc2")), mlpBuf.data(), nTok, hidden.data(), true);

        if (vl == insertLayerId) {
            const JVal * vm = vman.get("vit_merger");
            preadAll(vfd, lnW.data(), 1152u * 4u, blobBase + vm->get("ln1_w")->asU64());
            preadAll(vfd, lnB.data(), 1152u * 4u, blobBase + vm->get("ln1_b")->asU64());
            layerNormRows(hidden.data(), lnW.data(), lnB.data(), normBuf.data(), nTok, 1152);

            const int mh = hP / 2, mw = wP / 2, nWin = mh * mw;
            std::vector<float> winNorm((size_t)nTok * 1152u), winRes((size_t)nTok * 1152u);
            for (int r = 0; r < mh; ++r) {
                for (int c = 0; c < mw; ++c) {
                    int wIdx = r * mw + c;
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            int srcIdx = (r * 2 + dy) * wP + (c * 2 + dx);
                            int dstIdx = wIdx * 4 + dy * 2 + dx;
                            memcpy(winNorm.data() + (size_t)dstIdx * 1152u, normBuf.data() + (size_t)srcIdx * 1152u, 1152u * 4u);
                            memcpy(winRes.data()  + (size_t)dstIdx * 1152u, hidden.data()  + (size_t)srcIdx * 1152u, 1152u * 4u);
                        }
                    }
                }
            }
            runVisLinear(VisLinearDesc::fromJson(vm->get("qkv")), winNorm.data(), nTok, qkvBuf.data(), false);
            runBidirAttn(qkvBuf.data(), attBuf.data(), nWin, 4);
            runVisLinear(VisLinearDesc::fromJson(vm->get("out")), attBuf.data(), nTok, winRes.data(), true);

            std::vector<float> merged((size_t)nWin * 1152u, 0.0f);
            for (int w = 0; w < nWin; ++w) {
                float * mr = merged.data() + (size_t)w * 1152u;
                for (int k = 0; k < 4; ++k) {
                    const float * pk = winRes.data() + (size_t)(w * 4 + k) * 1152u;
                    for (int d = 0; d < 1152; ++d) mr[d] += 0.25f * pk[d];
                }
            }
            const VisLinearDesc vmLin1 = VisLinearDesc::fromJson(vm->get("lin1"));
            const VisLinearDesc vmLin2 = VisLinearDesc::fromJson(vm->get("lin2"));
            std::vector<float> flatNorm((size_t)nWin * 4608u), flatHid((size_t)nWin * (size_t)vmLin1.N, 0.0f);
            preadAll(vfd, lnW.data(), 4608u * 4u, blobBase + vm->get("pre_ln_w")->asU64());
            preadAll(vfd, lnB.data(), 4608u * 4u, blobBase + vm->get("pre_ln_b")->asU64());
            layerNormRows(winRes.data(), lnW.data(), lnB.data(), flatNorm.data(), nWin, 4608);
            runVisLinear(vmLin1, flatNorm.data(), nWin, flatHid.data(), false);
            geluTanhInPlace(flatHid.data(), flatHid.size());
            runVisLinear(vmLin2, flatHid.data(), nWin, merged.data(), true);

            hP = mh; wP = mw; nTok = nWin;
            hidden.swap(merged);
        }
    }

    preadAll(vfd, lnW.data(), 1152u * 4u, blobBase + vman.get("post_ln_w")->asU64());
    preadAll(vfd, lnB.data(), 1152u * 4u, blobBase + vman.get("post_ln_b")->asU64());
    layerNormRows(hidden.data(), lnW.data(), lnB.data(), normBuf.data(), nTok, 1152);

    const int mh = hP / 2, mw = wP / 2, nVis = mh * mw;
    std::vector<float> mFlat((size_t)nVis * 4608u);
    for (int r = 0; r < mh; ++r) {
        for (int c = 0; c < mw; ++c) {
            int wIdx = r * mw + c;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    int srcIdx = (r * 2 + dy) * wP + (c * 2 + dx);
                    memcpy(mFlat.data() + ((size_t)wIdx * 4 + dy * 2 + dx) * 1152u,
                           normBuf.data() + (size_t)srcIdx * 1152u, 1152u * 4u);
                }
            }
        }
    }
    const JVal * mm = vman.get("merger");
    std::vector<float> mNorm((size_t)nVis * 4608u), mHid((size_t)nVis * 4608u), mOut((size_t)nVis * 1024u);
    preadAll(vfd, lnW.data(), 4608u * 4u, blobBase + mm->get("pre_ln_w")->asU64());
    preadAll(vfd, lnB.data(), 4608u * 4u, blobBase + mm->get("pre_ln_b")->asU64());
    layerNormRows(mFlat.data(), lnW.data(), lnB.data(), mNorm.data(), nVis, 4608);
    runVisLinear(VisLinearDesc::fromJson(mm->get("lin1")), mNorm.data(), nVis, mHid.data(), false);
    geluExactInPlace(mHid.data(), (size_t)nVis * 4608u);
    runVisLinear(VisLinearDesc::fromJson(mm->get("lin2")), mHid.data(), nVis, mOut.data(), false);

    outNumVisToks = nVis;
    outVisEmbFp16.resize((size_t)nVis * 1024u);
    f32ToFp16Vec(mOut.data(), outVisEmbFp16.data(), nVis * 1024);

    cleanup();
    outMs = nowMs() - t0;
    return true;
}

} // namespace mcpm47
