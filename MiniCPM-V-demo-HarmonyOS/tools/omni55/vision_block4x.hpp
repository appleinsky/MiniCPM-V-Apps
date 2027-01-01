#pragma once
#include "ascend.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace o55 {

// Kirin 9050 (dav-l510, 4-AIC) 4-Layer All-Fused SigLIP Vision ViT OMOK SuperKernel Runtime (W8 s8s8):
//   - Executes 4 full ViT layers (LN1 + WHT-128 + QKV s8s8 + 16H Native FP8 Cube FlashAttention
//     + Out s8s8 + Res + LN2 + WHT-128 + FC1 s8s8 + GELU + FC2 s8s8 + Res) in ONE single NPU launch!
//   - Supports BOTH T=256 (Layers 0..6: 2 launches, 2x64=128-row L1 weight reuse!) AND T=64 (Layers 7..26: 5 launches)!
//   - Bit-exact FC1 & FC2 directly from vision.s8 mmap; only padded QKV(72->96) & Out(72->96) cached in
//     vision-b4-qo-w8.bin mmap (MADV_DONTNEED'd after each frame -> zero persistent CPU RAM!).
struct VisionBlock4xNpu {
    static constexpr int    kLayers       = 27;
    static constexpr int    kMaxT         = 256;
    static constexpr int    kH            = 1152;
    static constexpr int    kHeads        = 16;
    static constexpr int    kHeadDOrig    = 72;
    static constexpr int    kHeadDPad     = 96;       // 72 active + 24 zero (192B = 3x64B aligned!)
    static constexpr int    kQkvH         = 1536;     // 16 x 96
    static constexpr int    kQkv          = 4608;     // 3 x 1536
    static constexpr int    kFfnOrig      = 4304;
    static constexpr int    kFfn          = 4352;
    static constexpr size_t kWQkvBytes    = 5308416u; // 4608 * 1152
    static constexpr size_t kWOBytes      = 1769472u; // 1152 * 1536
    static constexpr size_t kWFc1Bytes    = 5013504u; // 4352 * 1152
    static constexpr size_t kWFc2Bytes    = 5013504u; // 1152 * 4352
    static constexpr size_t kWQoLayerB    = kWQkvBytes + kWOBytes; // 7,077,888 B/layer
    static constexpr size_t kWLayerBytes  = kWQkvBytes + kWOBytes + kWFc1Bytes + kWFc2Bytes; // 17,104,896 B
    static constexpr size_t kSLayerElems  = 11264u;
    static constexpr size_t kBLayerElems  = 15872u;
    static constexpr size_t kWBlockBytes  = 4u * kWLayerBytes; // 65.25 MiB
    static constexpr size_t kSBlockElems  = 4u * kSLayerElems; // 45,056
    static constexpr size_t kBBlockElems  = 4u * kBLayerElems; // 63,488
    static constexpr size_t kScrI32Elems  = 2097152u;          // 8.0 MiB
    static constexpr size_t kFileHeader   = 64u;
    static constexpr size_t kFileBytes    = kFileHeader
                                          + size_t(kLayers) * kWQoLayerB
                                          + size_t(kLayers) * kSLayerElems * 4u
                                          + size_t(kLayers) * kBLayerElems * 4u;

    static constexpr size_t kOffWQkv = 0u;
    static constexpr size_t kOffWO   = 5308416u;
    static constexpr size_t kOffWFc1 = 7077888u;
    static constexpr size_t kOffWFc2 = 12091392u;

    OH_NNExecutor *ex = nullptr;
    NN_Tensor *inT[6]{};
    NN_Tensor *outT = nullptr;
    __fp16  *pHIn  = nullptr;
    uint8_t *pW    = nullptr;
    float   *pS    = nullptr;
    float   *pB    = nullptr;
    int32_t *pScr  = nullptr;
    int32_t *pMeta = nullptr;
    __fp16  *pHOut = nullptr;

    int      wFd = -1;
    void    *wMap = nullptr;
    const uint8_t *allQoW = nullptr; // [27, kWQoLayerB] (QKV + Out padded to 96)
    const float   *allS   = nullptr;
    const float   *allB   = nullptr;

    // Bit-exact FC1 & FC2 pointers directly into vision.s8 mmap (ZERO duplication!)
    const int8_t *fc1WPtr[kLayers]{};
    const int8_t *fc2WPtr[kLayers]{};
    Team         *teamPtr = nullptr;

    int32_t  epoch = 0;
    double   ionMb = 0.0;
    double   packMs = 0.0;
    bool     ready = false;

    ~VisionBlock4xNpu() { reset(); }

    void reset() {
        ready = false;
        for (int i = 0; i < 6; ++i) {
            if (inT[i]) OH_NNTensor_Destroy(&inT[i]);
            inT[i] = nullptr;
        }
        if (outT) { OH_NNTensor_Destroy(&outT); outT = nullptr; }
        if (ex)   { OH_NNExecutor_Destroy(&ex); ex = nullptr; }
        if (wMap && wMap != MAP_FAILED) munmap(wMap, kFileBytes);
        wMap = nullptr; allQoW = nullptr; allS = nullptr; allB = nullptr;
        if (wFd >= 0) { close(wFd); wFd = -1; }
        pHIn = nullptr; pW = nullptr; pS = nullptr; pB = nullptr;
        pScr = nullptr; pMeta = nullptr; pHOut = nullptr;
        teamPtr = nullptr;
        epoch = 0; ionMb = 0.0;
    }

    void releasePages() {
        if (wMap && wMap != MAP_FAILED) madvise(wMap, kFileBytes, MADV_DONTNEED);
    }

    static void fastWht128(float *x, int K) {
        const float invSqrt128 = 0.08838834764831845f;
        for (int base = 0; base < K; base += 128) {
            float *p = x + base;
            for (int len = 1; len < 128; len <<= 1) {
                for (int i = 0; i < 128; i += len * 2) {
                    for (int j = 0; j < len; ++j) {
                        float u = p[i + j], v = p[i + j + len];
                        p[i + j] = u + v;
                        p[i + j + len] = u - v;
                    }
                }
            }
            for (int i = 0; i < 128; ++i) p[i] *= invSqrt128;
        }
    }

    // Copy one bit-exact INT8 row from vision.s8 fractal [N/128, K/128, 4, 128, 32] into dst fractal
    static void copyS8RowExact(const int8_t *srcBase, int srcR, int8_t *dstBase, int dstR, int K) {
        const int kBlks = K / 128;
        const int sNt = srcR / 128, sR128 = srcR % 128;
        const int dNt = dstR / 128, dR128 = dstR % 128;
        for (int ks = 0; ks < kBlks; ++ks) {
            for (int kb = 0; kb < 4; ++kb) {
                const size_t sOff = (((size_t(sNt) * kBlks + ks) * 4u + kb) * 128u + sR128) * 32u;
                const size_t dOff = (((size_t(dNt) * kBlks + ks) * 4u + kb) * 128u + dR128) * 32u;
                memcpy(dstBase + dOff, srcBase + sOff, 32u);
            }
        }
    }

    static void zeroS8Row(int8_t *dstBase, int dstR, int K) {
        const int kBlks = K / 128;
        const int dNt = dstR / 128, dR128 = dstR % 128;
        for (int ks = 0; ks < kBlks; ++ks) {
            for (int kb = 0; kb < 4; ++kb) {
                const size_t dOff = (((size_t(dNt) * kBlks + ks) * 4u + kb) * 128u + dR128) * 32u;
                memset(dstBase + dOff, 0, 32u);
            }
        }
    }

    static void unpackVisionS8Row(const int8_t *wBase, const float *scale, int K, int r, float *dst, bool undoWht) {
        const int nt = r / 128;
        const int r128 = r % 128;
        const int kBlks = K / 128;
        const float sc = scale[r];
        for (int ks = 0; ks < kBlks; ++ks) {
            for (int kb = 0; kb < 4; ++kb) {
                const size_t off = (((size_t(nt) * kBlks + ks) * 4u + kb) * 128u + r128) * 32u;
                const int8_t *src = wBase + off;
                float *out = dst + ks * 128 + kb * 32;
                for (int j = 0; j < 32; ++j) out[j] = float(src[j]) * sc;
            }
        }
        if (undoWht && (K % 128) == 0) fastWht128(dst, K);
    }

    // Quantize one float row [K] to INT8 and pack into s8s8 fractal [N/128, K/128, 4, 128, 32]
    static void packRowS8(const float *wf, int K, int r, int8_t *wDst, float *sDst) {
        float amax = 1e-12f;
        for (int i = 0; i < K; ++i) {
            float a = std::fabs(wf[i]);
            if (a > amax) amax = a;
        }
        float sc = (amax > 1e-11f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
        sDst[r] = sc;
        const int kBlks = K / 128;
        const int nt = r / 128, r128 = r % 128;
        for (int ks = 0; ks < kBlks; ++ks) {
            for (int kb = 0; kb < 4; ++kb) {
                const size_t dOff = (((size_t(nt) * kBlks + ks) * 4u + kb) * 128u + r128) * 32u;
                int8_t *dst = wDst + dOff;
                const float *src = wf + ks * 128 + kb * 32;
                for (int j = 0; j < 32; ++j) {
                    int q = int(std::lrintf(src[j] * inv));
                    if (q < -127) q = -127; else if (q > 127) q = 127;
                    dst[j] = int8_t(q);
                }
            }
        }
    }

    template <class VitLayerT>
    bool ensurePackedWeights(const std::string &dir, const VitLayerT *layers, Team &team) {
        // Remove obsolete W4 cache if present
        unlink((dir + "/vision-b4-w4.bin").c_str());
        for (int li = 0; li < kLayers; ++li) {
            fc1WPtr[li] = layers[li].fc1.w;
            fc2WPtr[li] = layers[li].fc2.w;
        }
        const std::string path = dir + "/vision-b4-qo-w8.bin";
        auto tryMap = [&]() -> bool {
            int f = open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (f < 0) return false;
            struct stat st{};
            if (fstat(f, &st) != 0 || size_t(st.st_size) != kFileBytes) { close(f); return false; }
            void *m = mmap(nullptr, kFileBytes, PROT_READ, MAP_SHARED, f, 0);
            if (m == MAP_FAILED) { close(f); return false; }
            if (memcmp(m, "O55VB8V1", 8) != 0) { munmap(m, kFileBytes); close(f); return false; }
            wFd = f; wMap = m;
            auto *base = static_cast<const uint8_t *>(m) + kFileHeader;
            allQoW = base;
            allS   = reinterpret_cast<const float *>(base + size_t(kLayers) * kWQoLayerB);
            allB   = allS + size_t(kLayers) * kSLayerElems;
            return true;
        };
        if (tryMap()) return true;

        const std::string tmp = path + ".tmp";
        int fd = open(tmp.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_CLOEXEC, 0644);
        if (fd < 0) return false;
        if (ftruncate(fd, off_t(kFileBytes)) != 0) { close(fd); unlink(tmp.c_str()); return false; }
        void *wm = mmap(nullptr, kFileBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (wm == MAP_FAILED) { close(fd); unlink(tmp.c_str()); return false; }
        memset(wm, 0, kFileHeader);
        auto *wOut = static_cast<uint8_t *>(wm) + kFileHeader;
        auto *sOut = reinterpret_cast<float *>(wOut + size_t(kLayers) * kWQoLayerB);
        auto *bOut = sOut + size_t(kLayers) * kSLayerElems;

        for (int li = 0; li < kLayers; ++li) {
            const auto &L = layers[li];
            int8_t *wQkvDst = reinterpret_cast<int8_t *>(wOut + size_t(li) * kWQoLayerB + kOffWQkv);
            int8_t *wODst   = reinterpret_cast<int8_t *>(wOut + size_t(li) * kWQoLayerB + kOffWO);
            float  *sl = sOut + size_t(li) * kSLayerElems;
            float  *bl = bOut + size_t(li) * kBLayerElems;

            // 1. QKV: BIT-EXACT INT8 copy remapped [3, 16, 72] -> [3, 16, 96]!
            team.run(kQkv, 64, [&](int lo, int hi) {
                for (int r = lo; r < hi; ++r) {
                    const int qkvPart = r / kQkvH;
                    const int rem     = r % kQkvH;
                    const int head    = rem / kHeadDPad;
                    const int d       = rem % kHeadDPad;
                    if (d < kHeadDOrig) {
                        const int origR = qkvPart * kH + head * kHeadDOrig + d;
                        copyS8RowExact(L.qkv.w, origR, wQkvDst, r, kH);
                        sl[r] = L.qkv.scale[origR];
                        bl[r] = L.qkv.bias[origR];
                    } else {
                        zeroS8Row(wQkvDst, r, kH);
                        sl[r] = 0.0f;
                        bl[r] = 0.0f;
                    }
                }
            });

            // 2. Out: undo WHT-128 -> pad [16, 72] -> [16, 96] -> WHT-128 -> W8 INT8!
            team.run(kH, 64, [&](int lo, int hi) {
                alignas(64) float wfOrig[kH];
                alignas(64) float wfPad[kQkvH];
                for (int r = lo; r < hi; ++r) {
                    unpackVisionS8Row(L.out.w, L.out.scale, kH, r, wfOrig, true);
                    memset(wfPad, 0, sizeof(wfPad));
                    for (int h = 0; h < kHeads; ++h) {
                        memcpy(wfPad + h * kHeadDPad, wfOrig + h * kHeadDOrig, kHeadDOrig * sizeof(float));
                    }
                    fastWht128(wfPad, kQkvH);
                    packRowS8(wfPad, kQkvH, r, wODst, sl + 4608u);
                    bl[4608u + r] = L.out.bias[r];
                }
            });

            // 3. FC1 & FC2 scales/biases copied verbatim (weights come bit-exact from vision.s8!)
            memcpy(sl + 5760u,  L.fc1.scale, size_t(kFfn) * 4u);
            memcpy(bl + 5760u,  L.fc1.bias,  size_t(kFfn) * 4u);
            memcpy(sl + 10112u, L.fc2.scale, size_t(kH)   * 4u);
            memcpy(bl + 10112u, L.fc2.bias,  size_t(kH)   * 4u);

            memcpy(bl + 11264u, L.ln1.w, kH * 4u);
            memcpy(bl + 12416u, L.ln1.b, kH * 4u);
            memcpy(bl + 13568u, L.ln2.w, kH * 4u);
            memcpy(bl + 14720u, L.ln2.b, kH * 4u);
        }
        memcpy(wm, "O55VB8V1", 8);
        msync(wm, kFileBytes, MS_SYNC);
        munmap(wm, kFileBytes);
        close(fd);
        if (rename(tmp.c_str(), path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
        return tryMap();
    }

    template <class VitLayerT>
    bool init(size_t devId, const std::string &dir, const VitLayerT *layers, Team &team,
              size_t &totalIon, FILE *log = nullptr) {
        if (!kirin_npu::isKirin9050()) return false;
        if (access((dir + "/no-vision-b4").c_str(), F_OK) == 0) return false;
        const std::string omcPath = dir + "/vision-block4x.omc";
        struct stat st{};
        if (stat(omcPath.c_str(), &st) != 0 || st.st_size <= 0) return false;

        double tPack = now();
        if (!ensurePackedWeights(dir, layers, team)) {
            if (log) fprintf(log, "[VisionBlock4x] skip: pack failed\n");
            return false;
        }
        packMs = now() - tPack;

        ex = kirin_npu::loadSuperKernelOmc(devId, omcPath);
        if (!ex) { reset(); return false; }

        const size_t minIn[6] = {
            size_t(kMaxT) * kH * 2u,
            kWBlockBytes,
            kSBlockElems * 4u,
            kBBlockElems * 4u,
            kScrI32Elems * 4u,
            16u * 4u
        };
        size_t myIon = 0;
        for (int i = 0; i < 6; ++i) {
            inT[i] = kirin_npu::allocSuperKernelTensor(devId, ex, i, true, myIon);
            size_t sz = 0;
            if (!inT[i] || OH_NNTensor_GetSize(inT[i], &sz) != OH_NN_SUCCESS || sz < minIn[i]) {
                reset(); return false;
            }
        }
        outT = kirin_npu::allocSuperKernelTensor(devId, ex, 0, false, myIon);
        size_t outSz = 0;
        if (!outT || OH_NNTensor_GetSize(outT, &outSz) != OH_NN_SUCCESS || outSz < size_t(kMaxT) * kH * 2u) {
            reset(); return false;
        }
        pHIn  = static_cast<__fp16 *>(OH_NNTensor_GetDataBuffer(inT[0]));
        pW    = static_cast<uint8_t *>(OH_NNTensor_GetDataBuffer(inT[1]));
        pS    = static_cast<float *>(OH_NNTensor_GetDataBuffer(inT[2]));
        pB    = static_cast<float *>(OH_NNTensor_GetDataBuffer(inT[3]));
        pScr  = static_cast<int32_t *>(OH_NNTensor_GetDataBuffer(inT[4]));
        pMeta = static_cast<int32_t *>(OH_NNTensor_GetDataBuffer(inT[5]));
        pHOut = static_cast<__fp16 *>(OH_NNTensor_GetDataBuffer(outT));
        memset(pScr, 0, 64u * sizeof(int32_t));
        ionMb = double(myIon) / (1024.0 * 1024.0);
        totalIon += myIon;
        teamPtr = &team;
        ready = true;
        return true;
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

    // Run consecutive ViT layers [startLayer .. startLayer + count - 1] (count <= 4) at T in {64, 256}
    void runRange(int startLayer, int count, int T, float *buf) {
        require(ready && (T == 64 || T == 256) && count >= 1 && count <= 4, "vision b4 args");
        // Parallel 4-thread stage of QKV+Out (from vision-b4-qo-w8.bin) + bit-exact FC1+FC2 (from vision.s8)!
        auto stageOne = [&](int loc) {
            const int li = startLayer + loc;
            uint8_t *wl = pW + size_t(loc) * kWLayerBytes;
            kirin_npu::memcpyNtArm64(wl + kOffWQkv, allQoW + size_t(li) * kWQoLayerB, kWQoLayerB);
            kirin_npu::memcpyNtArm64(wl + kOffWFc1, fc1WPtr[li], kWFc1Bytes);
            kirin_npu::memcpyNtArm64(wl + kOffWFc2, fc2WPtr[li], kWFc2Bytes);
        };
        if (teamPtr && count > 1) {
            teamPtr->run(count, 1, [&](int lo, int hi) {
                for (int loc = lo; loc < hi; ++loc) stageOne(loc);
            });
        } else {
            for (int loc = 0; loc < count; ++loc) stageOne(loc);
        }
        memcpy(pS, allS + size_t(startLayer) * kSLayerElems, size_t(count) * kSLayerElems * 4u);
        memcpy(pB, allB + size_t(startLayer) * kBLayerElems, size_t(count) * kBLayerElems * 4u);

        f32ToF16(buf, pHIn, T * kH);
        if (epoch == 0 || epoch > 1000000000) {
            memset(pScr, 0, 64u * sizeof(int32_t));
            epoch = 0;
        }
        pMeta[0] = T;
        pMeta[1] = epoch;
        pMeta[2] = count;
        epoch += 40;
#if defined(__aarch64__)
        asm volatile("dsb sy" ::: "memory");
#endif
        NN_Tensor *outs[1] = { outT };
        require(kirin_npu::kirinNpuRunSync(ex, inT, 6, outs, 1, 0x0Cu) == OH_NN_SUCCESS, "VisionBlock4x run");
        f16ToF32(pHOut, buf, T * kH);
    }
};

} // namespace o55
