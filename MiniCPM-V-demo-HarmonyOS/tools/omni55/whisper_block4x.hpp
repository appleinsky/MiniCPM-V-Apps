#pragma once
#include "ascend.hpp"
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace o55 {

// Kirin 9050 (dav-l510, 4-AIC) 4-Layer All-Fused Streaming Whisper Encoder SuperKernel Runtime (W8 s8s8):
//   - Executes 4 full Whisper layers (LN1 + WHT-512 + QKV s8s8 + Streaming KV-Cache FP8 Cube FlashAttn
//     + Out s8s8 + Res + LN2 + WHT-512 + FC1 s8s8 + GELU + FC2 s8s8 + Res) in ONE single NPU launch!
//   - Consumes whisper.s8 weights BIT-EXACT (ZERO re-quantization loss, ZERO disk cache, ZERO pack time)!
//   - Collapses 72+ Whisper launches + 24 CPU attention syncs -> ONLY 6 NPU launches/s!
struct WhisperBlock4xNpu {
    static constexpr int      kLayers      = 24;
    static constexpr int      kBlocks      = 6;         // 6 x 4 layers
    static constexpr int      kM           = 64;
    static constexpr int      kH           = 1024;
    static constexpr int      kQkv         = 3072;
    static constexpr int      kFfn         = 4096;
    static constexpr int      kHeads       = 16;
    static constexpr int      kHeadD       = 64;
    static constexpr int      kMaxKv       = 1500;
    static constexpr size_t   kWLayerBytes = 12582912u; // 12.00 MiB/layer (W8 s8s8)
    static constexpr size_t   kSLayerElems = 9216u;
    static constexpr size_t   kBLayerElems = 13312u;
    static constexpr size_t   kWBlockBytes = 4u * kWLayerBytes; // 48.0 MiB
    static constexpr size_t   kSBlockElems = 4u * kSLayerElems; // 36,864
    static constexpr size_t   kBBlockElems = 4u * kBLayerElems; // 53,248
    static constexpr size_t   kKvLayerElems = size_t(kHeads) * kMaxKv * kHeadD; // 1,536,000 half
    static constexpr size_t   kKvBlockElems = 4u * kKvLayerElems;               // 6,144,000 half
    static constexpr size_t   kScrI32Elems  = 524288u;                          // 2.0 MiB

    static constexpr size_t   kOffWQkv = 0u;
    static constexpr size_t   kOffWO   = 3145728u;
    static constexpr size_t   kOffWFc1 = 4194304u;
    static constexpr size_t   kOffWFc2 = 8388608u;

    OH_NNExecutor *ex = nullptr;
    NN_Tensor *inT[8]{};
    NN_Tensor *outT = nullptr;
    __fp16  *pHIn  = nullptr;
    uint8_t *pW    = nullptr;
    float   *pS    = nullptr;
    float   *pB    = nullptr;
    __fp16  *pK4x  = nullptr;
    __fp16  *pV4x  = nullptr;
    int32_t *pScr  = nullptr;
    int32_t *pMeta = nullptr;
    __fp16  *pHOut = nullptr;

    const Layer *layersPtr = nullptr;
    Team        *teamPtr   = nullptr;

    // Persistent host FP16 KV cache: [24, 16, 1500, 64] for K and V (replaces CpuKV::data 1:1!)
    std::vector<__fp16> hostK;
    std::vector<__fp16> hostV;

    int32_t  epoch = 0;
    double   ionMb = 0.0;
    double   verifyCos0 = 0.0;
    double   verifyCos50 = 0.0;
    double   verifyMs4L = 0.0;
    bool     ready = false;

    ~WhisperBlock4xNpu() { reset(); }

    void reset() {
        ready = false;
        for (int i = 0; i < 8; ++i) {
            if (inT[i]) OH_NNTensor_Destroy(&inT[i]);
            inT[i] = nullptr;
        }
        if (outT) { OH_NNTensor_Destroy(&outT); outT = nullptr; }
        if (ex)   { OH_NNExecutor_Destroy(&ex); ex = nullptr; }
        pHIn = nullptr; pW = nullptr; pS = nullptr; pB = nullptr;
        pK4x = nullptr; pV4x = nullptr; pScr = nullptr; pMeta = nullptr; pHOut = nullptr;
        layersPtr = nullptr; teamPtr = nullptr;
        epoch = 0; ionMb = 0.0;
    }

    static void f32ToF16(const float *src, __fp16 *dst, int n) {
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            vst1q_f16(dst + i, vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)),
                                            vcvt_f16_f32(vld1q_f32(src + i + 4))));
        }
        for (; i < n; ++i) dst[i] = __fp16(src[i]);
    }
    static void f16ToF32(const __fp16 *src, float *dst, int n) {
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            float16x8_t h = vld1q_f16(src + i);
            vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
        for (; i < n; ++i) dst[i] = float(src[i]);
    }

    void runBlock4(int blkIdx, int curM, int past, const float *inF32, float *outF32, int nL = 4) {
        const int baseL = blkIdx * 4;
        // 1. Parallel 4-thread stage of 4 layers bit-exact W8 weights/scales/biases + active [0..past) KV
        auto stageLayer = [&](int loc) {
            const auto &L = layersPtr[baseL + loc];
            uint8_t *wl = pW + size_t(loc) * kWLayerBytes;
            float   *sl = pS + size_t(loc) * kSLayerElems;
            float   *bl = pB + size_t(loc) * kBLayerElems;
            kirin_npu::memcpyNtArm64(wl + kOffWQkv, L.qkv.w.data(),  L.qkv.w.size());
            kirin_npu::memcpyNtArm64(wl + kOffWO,   L.out.w.data(),  L.out.w.size());
            kirin_npu::memcpyNtArm64(wl + kOffWFc1, L.up.w.data(),   L.up.w.size());
            kirin_npu::memcpyNtArm64(wl + kOffWFc2, L.down.w.data(), L.down.w.size());
            memcpy(sl + 0u,    L.qkv.scale.data(),  3072u * 4u);
            memcpy(sl + 3072u, L.out.scale.data(),  1024u * 4u);
            memcpy(sl + 4096u, L.up.scale.data(),   4096u * 4u);
            memcpy(sl + 8192u, L.down.scale.data(), 1024u * 4u);
            memcpy(bl + 0u,     L.qkv.bias.data(),  3072u * 4u);
            memcpy(bl + 3072u,  L.out.bias.data(),  1024u * 4u);
            memcpy(bl + 4096u,  L.up.bias.data(),   4096u * 4u);
            memcpy(bl + 8192u,  L.down.bias.data(), 1024u * 4u);
            memcpy(bl + 9216u,  L.n1.scale, kH * 4u);
            memcpy(bl + 10240u, L.n1.bias,  kH * 4u);
            memcpy(bl + 11264u, L.n2.scale, kH * 4u);
            memcpy(bl + 12288u, L.n2.bias,  kH * 4u);
            if (past > 0) {
                const size_t rowBytes = size_t(past) * kHeadD * 2u;
                for (int h = 0; h < kHeads; ++h) {
                    const size_t dstOff = size_t(loc) * kKvLayerElems + size_t(h) * kMaxKv * kHeadD;
                    const size_t srcOff = size_t(baseL + loc) * kKvLayerElems + size_t(h) * kMaxKv * kHeadD;
                    memcpy(pK4x + dstOff, hostK.data() + srcOff, rowBytes);
                    memcpy(pV4x + dstOff, hostV.data() + srcOff, rowBytes);
                }
            }
        };
        if (teamPtr && nL > 1) {
            teamPtr->run(nL, 1, [&](int lo, int hi) {
                for (int loc = lo; loc < hi; ++loc) stageLayer(loc);
            });
        } else {
            for (int loc = 0; loc < nL; ++loc) stageLayer(loc);
        }

        // 2. Convert input [curM, 1024] f32 -> fp16 and zero pad rows [curM..63]
        f32ToF16(inF32, pHIn, curM * kH);
        if (curM < kM) memset(pHIn + size_t(curM) * kH, 0, size_t(kM - curM) * kH * 2u);

        if (epoch == 0 || epoch > 1000000000) {
            memset(pScr, 0, 64u * sizeof(int32_t));
            epoch = 0;
        }
        pMeta[0] = curM;
        pMeta[1] = epoch;
        pMeta[2] = nL;
        pMeta[3] = past;
        epoch += 40;
#if defined(__aarch64__)
        asm volatile("dsb sy" ::: "memory");
#endif
        NN_Tensor *outs[1] = { outT };
        require(kirin_npu::kirinNpuRunSync(ex, inT, 8, outs, 1, 0x0Cu) == OH_NN_SUCCESS, "WhisperBlock4x run");

        // 3. Copy ONLY the newly written [past .. past+curM) KV slice back to hostK/hostV (0.8 MB!)
        const size_t newBytes = size_t(curM) * kHeadD * 2u;
        for (int loc = 0; loc < nL; ++loc) {
            for (int h = 0; h < kHeads; ++h) {
                const size_t locOff = size_t(loc) * kKvLayerElems + (size_t(h) * kMaxKv + size_t(past)) * kHeadD;
                const size_t gOff   = size_t(baseL + loc) * kKvLayerElems + (size_t(h) * kMaxKv + size_t(past)) * kHeadD;
                memcpy(hostK.data() + gOff, pK4x + locOff, newBytes);
                memcpy(hostV.data() + gOff, pV4x + locOff, newBytes);
            }
        }
        f16ToF32(pHOut, outF32, curM * kH);
    }

    bool init(const std::string &dir, Layer *layers, Npu &refNpu, CpuKV &refKv, FILE *log = nullptr) {
        if (!kirin_npu::isKirin9050()) return false;
        if (access((dir + "/no-whisper-b4").c_str(), F_OK) == 0) return false;
        const std::string omcPath = dir + "/whisper-block4x.omc";
        struct stat st{};
        if (stat(omcPath.c_str(), &st) != 0 || st.st_size <= 0) return false;
        // Remove obsolete W4 cache if present
        unlink((dir + "/whisper-b4-w4.bin").c_str());

        const size_t *ds = nullptr; uint32_t cnt = 0;
        if (OH_NNDevice_GetAllDevicesID(&ds, &cnt) != OH_NN_SUCCESS || cnt == 0) { reset(); return false; }
        ex = kirin_npu::loadSuperKernelOmc(ds[0], omcPath);
        if (!ex) { reset(); return false; }

        const size_t minIn[8] = {
            size_t(kM) * kH * 2u,
            kWBlockBytes,
            kSBlockElems * 4u,
            kBBlockElems * 4u,
            kKvBlockElems * 2u,
            kKvBlockElems * 2u,
            kScrI32Elems * 4u,
            16u * 4u
        };
        size_t sumBytes = 0;
        for (int i = 0; i < 8; ++i) {
            inT[i] = kirin_npu::allocSuperKernelTensor(ds[0], ex, i, true, sumBytes);
            size_t sz = 0;
            if (!inT[i] || OH_NNTensor_GetSize(inT[i], &sz) != OH_NN_SUCCESS || sz < minIn[i]) {
                reset(); return false;
            }
        }
        outT = kirin_npu::allocSuperKernelTensor(ds[0], ex, 0, false, sumBytes);
        size_t outSz = 0;
        if (!outT || OH_NNTensor_GetSize(outT, &outSz) != OH_NN_SUCCESS || outSz < size_t(kM) * kH * 2u) {
            reset(); return false;
        }
        pHIn  = static_cast<__fp16 *>(OH_NNTensor_GetDataBuffer(inT[0]));
        pW    = static_cast<uint8_t *>(OH_NNTensor_GetDataBuffer(inT[1]));
        pS    = static_cast<float *>(OH_NNTensor_GetDataBuffer(inT[2]));
        pB    = static_cast<float *>(OH_NNTensor_GetDataBuffer(inT[3]));
        pK4x  = static_cast<__fp16 *>(OH_NNTensor_GetDataBuffer(inT[4]));
        pV4x  = static_cast<__fp16 *>(OH_NNTensor_GetDataBuffer(inT[5]));
        pScr  = static_cast<int32_t *>(OH_NNTensor_GetDataBuffer(inT[6]));
        pMeta = static_cast<int32_t *>(OH_NNTensor_GetDataBuffer(inT[7]));
        pHOut = static_cast<__fp16 *>(OH_NNTensor_GetDataBuffer(outT));
        memset(pScr, 0, 64u * sizeof(int32_t));
        ionMb = double(sumBytes) / (1024.0 * 1024.0);
        layersPtr = layers;
        teamPtr   = &refNpu.team;

        hostK.resize(size_t(kLayers) * kKvLayerElems);
        hostV.resize(size_t(kLayers) * kKvLayerElems);

        // Self-verify 4 layers at past=0 AND past=50 against reference audio.omc + CpuKV!
        F x0(50 * kH), x1(50 * kH), refX(50 * kH), gotX(50 * kH), aTmp(50 * 3072), bTmp(50 * 4096);
        for (size_t i = 0; i < x0.size(); ++i) {
            x0[i] = 0.4f * std::sin(float(i) * 0.0173f) + 0.25f * std::cos(float(i) * 0.0089f);
            x1[i] = 0.35f * std::cos(float(i) * 0.0131f) - 0.3f * std::sin(float(i) * 0.0197f);
        }
        auto runRefN = [&](const F &inp, int past, int nL, F &out) {
            out = inp;
            for (int i = 0; i < nL; ++i) {
                auto &l = layers[i];
                l.n1.run(refNpu.team, out.data(), aTmp.data());
                refNpu.linear(l.qkv, aTmp.data(), bTmp.data(), 50, false, false);
                refKv.attend(refNpu.team, i, past, bTmp.data(), aTmp.data());
                refNpu.linear(l.out, aTmp.data(), out.data(), 50, false, true);
                l.n2.run(refNpu.team, out.data(), aTmp.data());
                refNpu.linear(l.up, aTmp.data(), bTmp.data(), 50, true, false);
                refNpu.linear(l.down, bTmp.data(), out.data(), 50, false, true);
            }
        };
        auto cosSim = [](const F &u, const F &v) {
            double dot = 0, nu = 0, nv = 0;
            for (size_t i = 0; i < u.size(); ++i) {
                dot += double(u[i]) * v[i]; nu += double(u[i]) * u[i]; nv += double(v[i]) * v[i];
            }
            return (nu > 0 && nv > 0) ? (dot / std::sqrt(nu * nv)) : 0.0;
        };

        runRefN(x0, 0, 4, refX);
        runBlock4(0, 50, 0, x0.data(), gotX.data(), 4);
        verifyCos0 = cosSim(refX, gotX);

        runRefN(x1, 50, 4, refX);
        double t0 = now();
        runBlock4(0, 50, 50, x1.data(), gotX.data(), 4);
        verifyMs4L = now() - t0;
        verifyCos50 = cosSim(refX, gotX);

        bool pass = std::isfinite(verifyCos0) && std::isfinite(verifyCos50) &&
                    verifyCos0 >= 0.990 && verifyCos50 >= 0.990;
        if (log) {
            fprintf(log, "[WhisperBlock4x] verify %s 4L-W8 cos0=%.5f cos50=%.5f ms4L=%.2f ion=%.1fMB\n",
                    pass ? "PASS" : "FAIL", verifyCos0, verifyCos50, verifyMs4L, ionMb);
            if (!pass) {
                F ref1(50 * kH), got1(50 * kH);
                runRefN(x0, 0, 1, ref1);
                runBlock4(0, 50, 0, x0.data(), got1.data(), 1);
                double cos1 = cosSim(ref1, got1);
                fprintf(log, "[WhisperBlock4x] diag 1L cos=%.5f ref=[%.3f,%.3f,%.3f,%.3f] got=[%.3f,%.3f,%.3f,%.3f]\n",
                        cos1, ref1[0], ref1[1], ref1[2], ref1[3], got1[0], got1[1], got1[2], got1[3]);
            }
            fflush(log);
        }
        if (!pass) {
            hostK.clear(); hostK.shrink_to_fit();
            hostV.clear(); hostV.shrink_to_fit();
            reset();
            return false;
        }
        memset(hostK.data(), 0, hostK.size() * 2u);
        memset(hostV.data(), 0, hostV.size() * 2u);
        ready = true;
        return true;
    }

    void runAll24(int curM, int past, float *x) {
        alignas(64) float tmp[kM * kH];
        for (int b = 0; b < kBlocks; ++b) {
            runBlock4(b, curM, past, (b & 1) ? tmp : x, (b & 1) ? x : tmp, 4);
        }
    }
};

} // namespace o55
