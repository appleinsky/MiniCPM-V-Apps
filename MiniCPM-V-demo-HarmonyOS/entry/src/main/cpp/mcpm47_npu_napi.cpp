// =================================================================================================
// mcpm47_npu_napi.cpp: HarmonyOS NAPI Integration for MiniCPM-V-4.7-1B on Kirin 9050 Pro NPU
//   - One 24-layer launch per target pass + W8-DSpark5x + GdnReplay18 + W4 LM Head + Markov
//   - Streaming 27L SigLIP2 Vision Encoder (PNG/JPG/BMP via stb_image -> 36 vis tokens, ~13.5 MiB ION freed!)
//   - Compact Binary BPE Tokenizer (<12 MiB RAM, <10 ms load)
//   - Throughput is measured per turn, including draft preparation and verification.
//   - Zero namespace-scope non-POD globals!
// =================================================================================================

#include <qos/qos.h>
#include "napi/native_api.h"
#include "hilog_log.h"
#include "qwen4_chat.hpp"
#include "mcpm47_runtime.hpp"
#include "mcpm47_gguf.hpp"
#include "mcpm47_vision.hpp"
#include "mcpm47_tokenizer.hpp"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <sys/stat.h>
#include <cerrno>
#include <cstdio>
#include <ctime>
#include <pthread.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace mcpm47;

#ifdef KIRIN_PAIR_CHECK
extern int kirin_check_pair_q2();
#endif

namespace {

constexpr int kH         = 1024;
constexpr int kNumLayers = 24;
constexpr int kNumBlocks = 6;
constexpr int kGroupsPerBank = 6;
constexpr int kBanks = kNumBlocks / kGroupsPerBank;
constexpr int kDfLayers  = 5;
constexpr int kVocab     = 248094;
constexpr int kDfMaskTok = 248076;
constexpr int kMaxCtx    = 1024;

constexpr size_t kTxtWBytes  = 13631488; // 13.00 MiB (W4 QKV/GU + W8 s8s8 OUT/DN)
constexpr size_t kDfLBytes   = 16252928; // 15.50 MiB/layer (ALL W8 s8s8)
constexpr size_t kDfFcBytes  = 5242880;  //  5.00 MiB fc.weight (W8 s8s8)
constexpr size_t kDfAllW     = 5 * kDfLBytes + kDfFcBytes; // 82.50 MiB
constexpr size_t kWScaleRows = 18432;
constexpr size_t kWAuxBytes  = 131072;

static inline float dotF32Int4_256(const float * w1, const uint8_t * p, float sc) {
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
    for (int b = 0; b < 128; b += 8) {
        uint8x8_t raw = vld1_u8(p + b);
        int8x8_t lo8 = vshr_n_s8(vshl_n_s8(vreinterpret_s8_u8(raw), 4), 4);
        int8x8_t hi8 = vshr_n_s8(vreinterpret_s8_u8(raw), 4);
        int8x8x2_t zp = vzip_s8(lo8, hi8);
        int16x8_t q0 = vmovl_s8(zp.val[0]);
        int16x8_t q1 = vmovl_s8(zp.val[1]);
        const float * wp = w1 + b * 2;
        acc0 = vfmaq_f32(acc0, vld1q_f32(wp + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))));
        acc1 = vfmaq_f32(acc1, vld1q_f32(wp + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0))));
        acc2 = vfmaq_f32(acc2, vld1q_f32(wp + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))));
        acc3 = vfmaq_f32(acc3, vld1q_f32(wp + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1))));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) * sc;
#else
    float s = 0.0f;
    for (int b = 0; b < 128; ++b) {
        int8_t lo = (int8_t)((int8_t)(p[b] << 4) >> 4);
        int8_t hi = (int8_t)((int8_t)(p[b]) >> 4);
        s += w1[2 * b + 0] * (float)lo + w1[2 * b + 1] * (float)hi;
    }
    return s * sc;
#endif
}

static bool isValidUtf8(const std::string & str) {
    const auto * bytes = reinterpret_cast<const unsigned char *>(str.data());
    size_t i = 0, len = str.size();
    while (i < len) {
        unsigned char c = bytes[i];
        size_t num = 0;
        if      ((c & 0x80u) == 0x00u) num = 1;
        else if ((c & 0xE0u) == 0xC0u) num = 2;
        else if ((c & 0xF0u) == 0xE0u) num = 3;
        else if ((c & 0xF8u) == 0xF0u) num = 4;
        else return false;
        if (i + num > len) return false;
        for (size_t j = 1; j < num; ++j) {
            if ((bytes[i + j] & 0xC0u) != 0x80u) return false;
        }
        i += num;
    }
    return true;
}

class Mcpm47V3Engine {
public:
    size_t devId = 0;
    size_t totalIonBytes = 0;
    bool initialized = false;
    std::string dataDir;
    Mcpm47Banks banks;

    NnModelHandle mPrefBlock4x;
    NnModelHandle mBlock4x, mDspark5x, mGdnReplay18, mLmHead;

    IonTensor wBlock4x[kBanks];
    IonTensor sBlock4x[kBanks];
    IonTensor aBlock4x[kBanks];
    IonTensor gdnAuxAll;

    IonTensor wDfLayer5x, sDfLayer5x, aDfLayer5x;
    IonTensor wLmQ2, wLmSc, normFinalIon, normDfFinalIon;

    IonTensor gdnStAll[2];
    IonTensor gdnCvAll[2];
    IonTensor gdnRepAll;
    int gdnAllSlot = 0;
    int snapAllSlot = 0;

    IonTensor qsaKvK[kBanks];
    IonTensor qsaKvV[kBanks];
    IonTensor dfKvK5x;
    IonTensor dfKvV5x;

    IonTensor ropeTbl64_1024;
    IonTensor ropeTbl256_1024;

    IonTensor prefH[2], prefScratch, prefBlk4Meta;
    int32_t prefEpoch = 1;

    IonTensor decH[2], decTap, decH5120, decScratch, lmArgOut;
    IonTensor blk4Meta, dfMeta, repMeta, lmMeta;
    int32_t gmEpoch = 1;

    int embFd = -1;
    int markovW1Fd = -1;
    std::vector<uint8_t> markovW2Q4;
    std::vector<float>   markovW2Sc;
    bool hasMarkov = false;

    // Time between completed turns (or load) and the next text prefill.
    // Includes user and UI delay. This is not a device frequency counter.
    double lastActivityMs = 0;
    static double workerCpuMs() {
        timespec ts{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return -1.0;
        return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
    }
    int totalSeen = 0;
    int dfSeen = 0;
    int npuErrCnt = 0;

    std::vector<uint16_t> dfTapsH;
    std::vector<uint16_t> maskEmbedding;

    // One RAM-only checkpoint. Long fresh text prefills skip all DSpark
    // taps before their final 16 rows, so this boundary has dfSeen == 0.
    // A GDN state without its convolution and all QSA K/V banks is invalid.
    struct PrefixBlock {
        static constexpr int rows = 512;
        std::vector<int32_t> ids;
        std::vector<uint8_t> state, conv, k[kBanks], v[kBanks];

        static void save(std::vector<uint8_t> & dst, const IonTensor & src) {
            auto * p = static_cast<const uint8_t *>(src.ptr);
            dst.assign(p, p + src.bytes);
        }
        void capture(Mcpm47V3Engine & e, const std::vector<int32_t> & tokens) {
            if (e.totalSeen != rows || e.dfSeen != 0) return;
            save(state, e.gdnStAll[e.gdnAllSlot]);
            save(conv, e.gdnCvAll[e.gdnAllSlot]);
            for (int i = 0; i < kBanks; ++i) {
                save(k[i], e.qsaKvK[i]);
                save(v[i], e.qsaKvV[i]);
            }
            ids.assign(tokens.begin(), tokens.begin() + rows);
        }
        bool restore(Mcpm47V3Engine & e, const std::vector<int32_t> & tokens) const {
            if (e.totalSeen || e.dfSeen || ids.size() != rows || tokens.size() < rows ||
                !std::equal(ids.begin(), ids.end(), tokens.begin())) return false;
            memcpy(e.gdnStAll[0].ptr, state.data(), state.size());
            memcpy(e.gdnCvAll[0].ptr, conv.data(), conv.size());
            for (int i = 0; i < kBanks; ++i) {
                memcpy(e.qsaKvK[i].ptr, k[i].data(), k[i].size());
                memcpy(e.qsaKvV[i].ptr, v[i].data(), v[i].size());
            }
            e.gdnAllSlot = 0;
            e.totalSeen = rows;
            return true;
        }
    } prefix;

    ~Mcpm47V3Engine() { destroy(); }

    static bool isQsa(int L) { return ((L + 1) % 4) == 0; }
    static int  gdnIdxOf(int L) { return (L / 4) * 3 + (L % 4); }

    void destroy() {
        prefix = PrefixBlock{};
        if (!initialized && totalIonBytes == 0 && embFd < 0 && markovW1Fd < 0) return;
        for (int b = 0; b < kBanks; ++b) {
            wBlock4x[b].freeTensor(); sBlock4x[b].freeTensor(); aBlock4x[b].freeTensor();
            qsaKvK[b].freeTensor();   qsaKvV[b].freeTensor();
        }
        gdnAuxAll.freeTensor();
        wDfLayer5x.freeTensor(); sDfLayer5x.freeTensor(); aDfLayer5x.freeTensor();
        wLmQ2.freeTensor(); wLmSc.freeTensor(); normFinalIon.freeTensor(); normDfFinalIon.freeTensor();
        gdnStAll[0].freeTensor(); gdnStAll[1].freeTensor();
        gdnCvAll[0].freeTensor(); gdnCvAll[1].freeTensor();
        gdnRepAll.freeTensor();
        dfKvK5x.freeTensor(); dfKvV5x.freeTensor();
        ropeTbl64_1024.freeTensor(); ropeTbl256_1024.freeTensor();
        prefH[0].freeTensor(); prefH[1].freeTensor(); prefScratch.freeTensor(); prefBlk4Meta.freeTensor();
        decH[0].freeTensor(); decH[1].freeTensor(); decTap.freeTensor();
        decH5120.freeTensor(); decScratch.freeTensor(); lmArgOut.freeTensor();
        blk4Meta.freeTensor(); dfMeta.freeTensor(); repMeta.freeTensor(); lmMeta.freeTensor();

        mPrefBlock4x.destroy();
        mBlock4x.destroy(); mDspark5x.destroy(); mGdnReplay18.destroy(); mLmHead.destroy();
        if (embFd >= 0) { close(embFd); embFd = -1; }
        if (markovW1Fd >= 0) { close(markovW1Fd); markovW1Fd = -1; }
        std::vector<uint8_t>().swap(markovW2Q4);
        std::vector<float>().swap(markovW2Sc);
        std::vector<uint16_t>().swap(dfTapsH);
        hasMarkov = false;
        totalIonBytes = 0;
        totalSeen = 0;
        dfSeen = 0;
        initialized = false;
    }

    int init(const std::string & dir) {
        if (initialized) return 0;
        dataDir = dir;
        devId = findKirinNpuDevice();
        if (!devId) {
            LOGe("[MCPM47] No Kirin NPU device found!");
            return 1;
        }

        double t0 = nowMs();
        if (!mPrefBlock4x.load(devId, dir + "/mcpm47_v3_pref_block4x.omc"))  { LOGe("[MCPM47] Load pref_block4x.omc failed"); destroy(); return 2; }
        if (!mBlock4x.load(devId,     dir + "/mcpm47_v3_block4x.omc"))       { LOGe("[MCPM47] Load block4x.omc failed"); destroy(); return 2; }
        if (!mDspark5x.load(devId,    dir + "/mcpm47_v3_dspark_5x.omc"))     { LOGe("[MCPM47] Load dspark_5x.omc failed"); destroy(); return 2; }
        if (!mGdnReplay18.load(devId, dir + "/mcpm47_v3_gdn_replay18.omc"))  { LOGe("[MCPM47] Load gdn_replay18.omc failed"); destroy(); return 2; }
        if (!mLmHead.load(devId,      dir + "/mcpm47_v3_lm_head.omc"))       { LOGe("[MCPM47] Load lm_head.omc failed"); destroy(); return 2; }
        LOGi("[MCPM47] Loaded 5 Kirin 9050 OMCs in %{public}.1f ms", nowMs() - t0);

        for (int b = 0; b < kBanks; ++b) {
            if (!wBlock4x[b].allocFromExec(devId, mBlock4x.exec, 1, true, totalIonBytes) ||
                !sBlock4x[b].allocFromExec(devId, mBlock4x.exec, 2, true, totalIonBytes) ||
                !aBlock4x[b].allocFromExec(devId, mBlock4x.exec, 3, true, totalIonBytes) ||
                !qsaKvK[b].allocFromExec(devId,   mBlock4x.exec, 6, true, totalIonBytes) ||
                !qsaKvV[b].allocFromExec(devId,   mBlock4x.exec, 7, true, totalIonBytes) ||
                wBlock4x[b].bytes != 24 * kTxtWBytes || sBlock4x[b].bytes != 24 * kWScaleRows * sizeof(float) ||
                aBlock4x[b].bytes != 24 * kWAuxBytes || qsaKvK[b].bytes != 6 * 1048576 ||
                qsaKvV[b].bytes != 6 * 1048576) {
                LOGe("[MCPM47] Alloc block4x ION failed at b=%{public}d", b); destroy(); return 3;
            }
        }
        if (!gdnAuxAll.allocFromExec(devId, mGdnReplay18.exec, 3, true, totalIonBytes) ||
            !wDfLayer5x.allocFromExec(devId, mDspark5x.exec, 1, true, totalIonBytes) ||
            !sDfLayer5x.allocFromExec(devId, mDspark5x.exec, 2, true, totalIonBytes) ||
            !aDfLayer5x.allocFromExec(devId, mDspark5x.exec, 3, true, totalIonBytes) ||
            !dfKvK5x.allocFromExec(devId,    mDspark5x.exec, 4, true, totalIonBytes) ||
            !dfKvV5x.allocFromExec(devId,    mDspark5x.exec, 5, true, totalIonBytes) ||
            !wLmQ2.allocFromExec(devId,          mLmHead.exec, 2, true, totalIonBytes) ||
            !wLmSc.allocFromExec(devId,          mLmHead.exec, 3, true, totalIonBytes) ||
            !normFinalIon.allocFromExec(devId,   mLmHead.exec, 1, true, totalIonBytes) ||
            !normDfFinalIon.allocFromExec(devId, mLmHead.exec, 1, true, totalIonBytes)) {
            LOGe("[MCPM47] Alloc DSpark/LM ION failed"); destroy(); return 3;
        }

        for (int s = 0; s < 2; ++s) {
            if (!gdnStAll[s].allocFromExec(devId, mBlock4x.exec, 4, true, totalIonBytes) ||
                !gdnCvAll[s].allocFromExec(devId, mBlock4x.exec, 5, true, totalIonBytes)) {
                LOGe("[MCPM47] Alloc GDN state ION failed"); destroy(); return 3;
            }
            memset(gdnStAll[s].ptr, 0, gdnStAll[s].bytes);
            memset(gdnCvAll[s].ptr, 0, gdnCvAll[s].bytes);
        }
        if (!gdnRepAll.allocFromExec(devId, mBlock4x.exec, 4, false, totalIonBytes) ||
            !ropeTbl64_1024.allocFromExec(devId,  mBlock4x.exec,  8, true, totalIonBytes) ||
            !ropeTbl256_1024.allocFromExec(devId, mDspark5x.exec, 6, true, totalIonBytes)) {
            LOGe("[MCPM47] Alloc Replay/RoPE ION failed"); destroy(); return 3;
        }

        {
            float invFreq64[32], invFreq256[128];
            for (int j = 0; j < 32; ++j)  invFreq64[j]  = powf(10000000.0f, -2.0f * (float)j / 64.0f);
            for (int j = 0; j < 128; ++j) invFreq256[j] = powf(10000000.0f, -2.0f * (float)j / 256.0f);
            float * rp64  = (float *)ropeTbl64_1024.ptr;
            float * rp256 = (float *)ropeTbl256_1024.ptr;
            for (int pos = 0; pos < kMaxCtx; ++pos) {
                for (int j = 0; j < 32; ++j) {
                    float ang = (float)pos * invFreq64[j];
                    rp64[pos * 64 + j]      = cosf(ang);
                    rp64[pos * 64 + j + 32] = sinf(ang);
                }
                for (int j = 0; j < 128; ++j) {
                    float ang = (float)pos * invFreq256[j];
                    rp256[pos * 256 + j]       = cosf(ang);
                    rp256[pos * 256 + j + 128] = sinf(ang);
                }
            }
        }

        if (!prefH[0].allocFromExec(devId,     mPrefBlock4x.exec, 0, true,  totalIonBytes) ||
            !prefH[1].allocFromExec(devId,     mPrefBlock4x.exec, 0, false, totalIonBytes) ||
            !prefScratch.allocFromExec(devId,  mPrefBlock4x.exec, 9, true,  totalIonBytes) ||
            prefScratch.bytes != 21 * 1048576 ||
            !prefBlk4Meta.allocFromExec(devId, mPrefBlock4x.exec, 10, true, totalIonBytes) ||
            !decH[0].allocFromExec(devId,      mBlock4x.exec,     0, true,  totalIonBytes) ||
            !decH[1].allocFromExec(devId,      mBlock4x.exec,     0, false, totalIonBytes) ||
            !decTap.allocFromExec(devId,       mBlock4x.exec,     1, false, totalIonBytes) ||
            !decH5120.allocFromExec(devId,     mDspark5x.exec,    0, true,  totalIonBytes) ||
            !decScratch.allocFromExec(devId,   mBlock4x.exec,     9, true,  totalIonBytes) ||
            !lmArgOut.allocFromExec(devId,     mLmHead.exec,      0, false, totalIonBytes) ||
            !blk4Meta.allocFromExec(devId,     mBlock4x.exec,    10, true,  totalIonBytes) ||
            !dfMeta.allocFromExec(devId,       mDspark5x.exec,    8, true,  totalIonBytes) ||
            !repMeta.allocFromExec(devId,      mGdnReplay18.exec, 4, true,  totalIonBytes) ||
            !lmMeta.allocFromExec(devId,       mLmHead.exec,      4, true,  totalIonBytes)) {
            LOGe("[MCPM47] Alloc Scratch/IO ION failed"); destroy(); return 3;
        }
        memset(prefScratch.ptr, 0, 512);
        memset(decScratch.ptr,  0, 512);

        double tLoad0 = nowMs();
        int fd = open(banks.source(dir, "mcpm47_v37_layers.bin").c_str(), O_RDONLY);
        if (fd < 0) { LOGe("[MCPM47] Cannot open mcpm47_v37_layers.bin"); destroy(); return 4; }
        uint8_t hdr[64];
        if (!preadAll(fd, hdr, 64, banks.layers) || memcmp(hdr, "MCPM4737", 8) != 0) {
            LOGe("[MCPM47] Bad magic in mcpm47_v37_layers.bin"); close(fd); destroy(); return 4;
        }
        uint64_t off = banks.layers + 4096;
        std::vector<float> gnorm(4096);
        if (!preadAll(fd, gnorm.data(), 4096 * sizeof(float), off)) { close(fd); destroy(); return 4; }
        off += 4096 * sizeof(float);
        memcpy(normFinalIon.ptr,   gnorm.data(),          kH * sizeof(float));
        memcpy(normDfFinalIon.ptr, gnorm.data() + 2 * kH, kH * sizeof(float));

        for (int L = 0; L < kNumLayers; ++L) {
            int blk = L / 24, loc = L % 24;
            uint8_t * wDst = (uint8_t *)wBlock4x[blk].ptr + (size_t)loc * kTxtWBytes;
            float   * sDst = (float   *)sBlock4x[blk].ptr + (size_t)loc * kWScaleRows;
            uint8_t * aDst = (uint8_t *)aBlock4x[blk].ptr + (size_t)loc * kWAuxBytes;
            if (!preadAll(fd, wDst, kTxtWBytes, off)) { close(fd); destroy(); return 4; }
            off += kTxtWBytes;
            if (!preadAll(fd, sDst, kWScaleRows * sizeof(float), off)) { close(fd); destroy(); return 4; }
            off += kWScaleRows * sizeof(float);
            if (!preadAll(fd, aDst, kWAuxBytes, off)) { close(fd); destroy(); return 4; }
            off += kWAuxBytes;
            if (!isQsa(L)) {
                int g = gdnIdxOf(L);
                memcpy((uint8_t *)gdnAuxAll.ptr + (size_t)g * kWAuxBytes, aDst, kWAuxBytes);
            }
        }
        if (!preadAll(fd, wDfLayer5x.ptr, kDfAllW, off)) { close(fd); destroy(); return 4; }
        off += kDfAllW;
        if (!preadAll(fd, sDfLayer5x.ptr, kDfLayers * kWScaleRows * sizeof(float), off)) { close(fd); destroy(); return 4; }
        off += kDfLayers * kWScaleRows * sizeof(float);
        if (!preadAll(fd, aDfLayer5x.ptr, kDfLayers * kWAuxBytes, off)) { close(fd); destroy(); return 4; }
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);

        // Untied checkpoint. Prefer the separately exported lm_head. Only older
        // deployments lack this file. A corrupt new export must fail closed.
        int q2fd = open(banks.source(dir, "mcpm47_v3_output_w4.bin").c_str(), O_RDONLY);
        if (q2fd < 0 && banks.path.empty() && errno == ENOENT) {
            LOGw("[MCPM47] Legacy W4 head, install mcpm47_v3_output_w4.bin");
            q2fd = open((dir + "/mcpm47_v3_lm_w4.bin").c_str(), O_RDONLY);
        }
        if (q2fd < 0) { LOGe("[MCPM47] Cannot open mcpm47_v3_lm_w4.bin"); destroy(); return 5; }
        uint32_t hdr2[2];
        if (!preadAll(q2fd, hdr2, 8, banks.head + 0) ||
            hdr2[0] != 248320u * 512u || hdr2[1] != 248320u ||
            hdr2[0] > wLmQ2.bytes || hdr2[1] > wLmSc.bytes / sizeof(float) ||
            !preadAll(q2fd, wLmQ2.ptr, hdr2[0], banks.head + 8) ||
            !preadAll(q2fd, wLmSc.ptr, (size_t)hdr2[1] * sizeof(float), banks.head + 8ULL + hdr2[0])) {
            LOGe("[MCPM47] Failed reading mcpm47_v3_lm_w4.bin"); close(q2fd); destroy(); return 5;
        }
        posix_fadvise(q2fd, 0, 0, POSIX_FADV_DONTNEED);
        close(q2fd);

        embFd = open(banks.source(dir, "mcpm47_embed_fp16.bin").c_str(), O_RDONLY);
        if (embFd < 0) { LOGe("[MCPM47] Cannot open mcpm47_embed_fp16.bin"); destroy(); return 6; }

        struct stat info{};
        if (fstat(embFd, &info) || info.st_size < static_cast<off_t>(kVocab) * kH * 2) {
            LOGe("[MCPM47] Truncated embedding table");
            destroy(); return 6;
        }
        markovW1Fd = open(banks.source(dir, "mcpm47_markov_w1_fp16.bin").c_str(), O_RDONLY);
        int mw2Fd  = open(banks.source(dir, "mcpm47_markov_w2_q4.bin").c_str(), O_RDONLY);
        if (markovW1Fd >= 0 && mw2Fd >= 0) {
            uint32_t mhdr[2] = {};
            if (preadAll(mw2Fd, mhdr, 8, banks.markov2 + 0) && mhdr[0] == (uint32_t)kVocab && mhdr[1] == 256u) {
                markovW2Q4.resize((size_t)kVocab * 128u);
                markovW2Sc.resize((size_t)kVocab);
                if (preadAll(mw2Fd, markovW2Q4.data(), markovW2Q4.size(), banks.markov2 + 8) &&
                    preadAll(mw2Fd, markovW2Sc.data(), markovW2Sc.size() * 4, banks.markov2 + 8ULL + markovW2Q4.size())) {
                    hasMarkov = true;
                }
            }
            posix_fadvise(mw2Fd, 0, 0, POSIX_FADV_DONTNEED);
            close(mw2Fd);
        } else if (mw2Fd >= 0) {
            close(mw2Fd);
        }

        dfTapsH.resize(512 * 5120);
        maskEmbedding.resize(kH);
        int32_t mask = kDfMaskTok;
        embedTokensFp16(&mask, 1, maskEmbedding.data());
        lastActivityMs = nowMs();
        initialized = true;
        double pssMiB = (double)readSmapsPssKB() / 1024.0;
        double ionMiB = (double)totalIonBytes / 1048576.0;
        LOGi("[MCPM47] Loaded weights (Markov=%{public}s) in %{public}.1f ms | ION=%{public}.1f MiB | PSS=%{public}.1f MiB | PSS+ION=%{public}.1f MiB",
             hasMarkov ? "ON" : "OFF", nowMs() - tLoad0, ionMiB, pssMiB, pssMiB + ionMiB);
        return 0;
    }

    void resetState() {
        totalSeen = 0;
        dfSeen = 0;
        gdnAllSlot = 0;
        snapAllSlot = 0;
        // NEVER reset gmEpoch / prefEpoch or CPU-zero evtGm! NPU SysCache holds prior epochs!
        if (gdnStAll[0].ptr) memset(gdnStAll[0].ptr, 0, gdnStAll[0].bytes);
        if (gdnCvAll[0].ptr) memset(gdnCvAll[0].ptr, 0, gdnCvAll[0].bytes);
    }

    void embedTokensFp16(const int32_t * toks, int T, uint16_t * dstH) {
        constexpr size_t rowBytes = kH * sizeof(uint16_t);
        auto readRow = [&](int t) {
            const auto id = std::clamp(toks[t], 0, kVocab - 1);
            return preadAll(embFd, dstH + (size_t)t * kH, rowBytes, banks.embedding + uint64_t(id) * rowBytes);
        };
        if (T <= 16 || T > kMaxCtx) {
            for (int t = 0; t < T; ++t) {
                readRow(t);
            }
            return;
        }
        // Resolve duplicates only within this call. Compare ids on collisions
        // and never read a destination until its producer has joined.
        int16_t rows[1024], source[kMaxCtx], unique[kMaxCtx];
        std::fill_n(rows, 1024, int16_t(-1));
        int count = 0;
        for (int t = 0; t < T; ++t) {
            auto & slot = rows[(uint32_t(toks[t]) * 2654435761u) >> 22];
            if (slot < 0 || toks[slot] != toks[t]) {
                slot = static_cast<int16_t>(t);
                unique[count++] = slot;
            }
            source[t] = slot;
        }

        // Long Chinese prompts can touch hundreds of unrelated 2 KiB rows.
        // Bound concurrent positional reads and let the caller drain the
        // queue even when the OS cannot provide any helper threads.
        std::atomic<int> cursor{0};
        auto drain = [&]() {
            for (;;) {
                const int first = cursor.fetch_add(4, std::memory_order_relaxed);
                if (first >= count) break;
                for (int j = first; j < std::min(count, first + 4); ++j) readRow(unique[j]);
            }
        };
        pthread_t helpers[3];
        int started = 0;
        if (count >= 128) {
            auto run = [](void * arg) -> void * {
                (*static_cast<decltype(drain) *>(arg))();
                return nullptr;
            };
            while (started < 3 && pthread_create(&helpers[started], nullptr, run, &drain) == 0)
                ++started;
        }
        drain();
        for (int i = 0; i < started; ++i) pthread_join(helpers[i], nullptr);
        for (int t = 0; t < T; ++t) {
            if (source[t] != t)
                memcpy(dstH + (size_t)t * kH, dstH + (size_t)source[t] * kH, rowBytes);
        }
    }

    // Per-turn synchronous executor time, including dispatch and waiting.
    // The two projections share an executor but have different workloads.
    struct Timing {
        double embed = 0, head = 0, draftHead = 0, prefill = 0, blocks = 0;
        double append = 0, draft = 0, replay = 0, markov = 0;
    } ms;

    void runLmHead(IonTensor & hIon, IonTensor & normIon, int T, int32_t * outTop1) {
        int32_t * m = (int32_t *)lmMeta.ptr;
        memset(m, 0, 64);
        m[0] = T; m[1] = kVocab; m[2] = (int32_t)0x0602FEFAu; m[3] = 0;
        NN_Tensor * ins[5]  = { hIon.t, normIon.t, wLmQ2.t, wLmSc.t, lmMeta.t };
        NN_Tensor * outs[1] = { lmArgOut.t };
        const double startNpu = nowMs();
        OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(mLmHead.exec, ins, 5, outs, 1);
        ms.head += nowMs() - startNpu;
        if (rc != OH_NN_SUCCESS && npuErrCnt++ < 10) LOGe("[MCPM47] mLmHead rc=%{public}d", (int)rc);

        const int32_t * pack = (const int32_t *)lmArgOut.ptr;
        for (int t = 0; t < T; ++t) {
            float bv = -1e30f; int32_t bi = 0;
            for (int c = 0; c < 4; ++c) {
                float v; memcpy(&v, &pack[c * 256 + t * 2 + 0], 4);
                int32_t idx = pack[c * 256 + t * 2 + 1];
                if (v > bv) { bv = v; bi = idx; }
            }
            outTop1[t] = bi;
        }
    }

    // On a confirmed output loop, re-score the validated row
    // with the full target head. The draft never chooses the replacement.
    int32_t alternativeTarget(int row, int32_t blocked) {
        if (lmArgOut.bytes < 4096 * sizeof(int32_t)) return blocked;
        auto * meta = static_cast<int32_t *>(lmMeta.ptr);
        memset(meta, 0, 64);
        meta[0] = row + 1;
        meta[1] = kVocab;
        meta[2] = 0x0602FEFA;
        meta[3] = 1;
        NN_Tensor * ins[] = { decH[kBanks & 1].t, normFinalIon.t, wLmQ2.t, wLmSc.t, lmMeta.t };
        NN_Tensor * outs[] = { lmArgOut.t };
        const double started = nowMs();
        const auto rc = OH_NNExecutor_RunSync(mLmHead.exec, ins, 5, outs, 1);
        ms.head += nowMs() - started;
        if (rc != OH_NN_SUCCESS) {
            ++npuErrCnt;
            return blocked;
        }
        float best = -1e15f;
        int32_t id = blocked;
        const auto * pack = static_cast<const int32_t *>(lmArgOut.ptr);
        for (int core = 0; core < 4; ++core) {
            const auto * pairs = pack + core * 1024 + row * 64;
            for (int i = 0; i < 16; ++i) {
                float score;
                memcpy(&score, pairs + 2*i, sizeof(score));
                const int32_t candidate = pairs[2*i + 1];
                if (candidate != blocked && candidate >= 0 && candidate < kVocab && score > best) {
                    best = score;
                    id = candidate;
                }
            }
        }
        return id;
    }

    // Only the speculative head uses a shortlist. Grow it monotonically
    // on target corrections, including a switch to the full vocabulary.
    // The target still verifies every position with all kVocab logits.
    int draftVocab = kVocab;
    void observeTarget(int32_t id) {
        if (id >= draftVocab) draftVocab = kVocab;
    }
    bool compactDraft = false;
    int projectionRows = 15;
    int verifyWidth = 16;
    void runLmHeadMarkov(IonTensor & hIon, IonTensor & normIon, int T, int32_t anchorTok, int32_t * outDraft) {
        verifyWidth = T + 1;
        if (!hasMarkov) {
            runLmHead(hIon, normIon, T, outDraft);
            return;
        }
        int32_t * m = (int32_t *)lmMeta.ptr;
        memset(m, 0, 64);
        m[0] = T; m[1] = draftVocab; m[2] = (int32_t)0x0602FEFAu; m[3] = 1;
        NN_Tensor * ins[5]  = { hIon.t, normIon.t, wLmQ2.t, wLmSc.t, lmMeta.t };
        NN_Tensor * outs[1] = { lmArgOut.t };
        const double startNpu = nowMs();
        OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(mLmHead.exec, ins, 5, outs, 1);
        ms.draftHead += nowMs() - startNpu;
        if (rc != OH_NN_SUCCESS && npuErrCnt++ < 10) LOGe("[MCPM47] mLmHead(Top64) rc=%{public}d", (int)rc);

        const double startMarkov = nowMs();
        alignas(64) int32_t packCache[4096];
        memcpy(packCache, lmArgOut.ptr, sizeof(packCache));

        int32_t prev = anchorTok;
        alignas(64) uint16_t w1H[256];
        alignas(64) float    w1F[256];
        for (int t = 0; t < T; ++t) {
            int32_t pid = std::max(0, std::min(kVocab - 1, prev));
            preadAll(markovW1Fd, w1H, sizeof(w1H), banks.markov1 + (uint64_t)pid * sizeof(w1H));
            fp16ToF32Vec(w1H, w1F, 256);

            float bestSc = -1e30f, second = -1e30f;
            int32_t bestId = 0;
            for (int c = 0; c < 4; ++c) {
                const int32_t * rowP = packCache + c * 1024 + t * 64;
                for (int k = 0; k < 16; ++k) {
                    float baseV; memcpy(&baseV, &rowP[k * 2 + 0], 4);
                    int32_t cid = rowP[k * 2 + 1];
                    if (cid < 0 || cid >= kVocab || baseV < -1e15f) continue;
                    float mBonus = dotF32Int4_256(w1F, markovW2Q4.data() + (size_t)cid * 128u, markovW2Sc[(size_t)cid]);
                    // The anchor is known, later rows condition on proposed
                    // tokens. Use separate weights on complete short contexts.
                    const float weight = compactDraft ? (t == 0 ? 0.95f : 1.2f)
                                                      : (projectionRows == 7 ? 1.4f : 1.0f);
                    float tot = baseV + weight * mBonus;
                    if (tot > bestSc) {
                        second = bestSc;
                        bestSc = tot;
                        bestId = cid;
                    } else if (tot > second) {
                        second = tot;
                    }
                }
            }
            outDraft[t] = bestId;
            // A low margin is a hint to shorten verification only. The next
            // token is always computed by the target, including at the cutoff.
            verifyWidth = (bestSc - second < (projectionRows == 7 ? 0.35f : 0.75f)) ? std::min(verifyWidth, std::max(4, t + 2)) : verifyWidth;
            if (t + 2 >= verifyWidth) {
                break;
            }
            prev = bestId;
        }
        ms.markov += nowMs() - startMarkov;
    }

    void forwardPrefill(const int32_t * toks, int T, bool captureTaps,
                        int32_t * outNextTok, const uint16_t * embedOverride = nullptr,
                        int tapStart = 0) {
        if (T <= 32 && embedOverride == nullptr) {
            std::vector<uint16_t> fullTaps;
            if (captureTaps) fullTaps.resize((size_t)T * 5120u);
            for (int off = 0; off < T; off += 16) {
                int cur = std::min(16, T - off);
                bool isLast = (off + cur >= T);
                int32_t tmpOut[16] = {};
                forwardDecode(toks + off, cur, captureTaps, false, isLast && outNextTok ? tmpOut : nullptr);
                if (captureTaps) {
                    memcpy(fullTaps.data() + (size_t)off * 5120u, dfTapsH.data(), (size_t)cur * 5120u * 2u);
                }
                if (isLast && outNextTok) *outNextTok = tmpOut[cur - 1];
            }
            if (captureTaps) memcpy(dfTapsH.data(), fullTaps.data(), (size_t)T * 5120u * 2u);
            return;
        }

        const double tEmbed = nowMs();
        if (embedOverride) memcpy(prefH[0].ptr, embedOverride, (size_t)T * kH * 2u);
        else               embedTokensFp16(toks, T, (uint16_t *)prefH[0].ptr);
        ms.embed += nowMs() - tEmbed;

        // Compute all final-layer rows: final-tile pruning did not pass the
        // full long-response comparison even with matching prefill hashes.
        const int pos0 = totalSeen;
        const int sIn  = gdnAllSlot;
        const int sOut = 1 - sIn;
        int hSlot = 0;

        for (int b = 0; b < kBanks; ++b) {
            int32_t * pm = (int32_t *)prefBlk4Meta.ptr;
            pm[0] = T; pm[1] = pos0; pm[2] = prefEpoch; pm[3] = b * kGroupsPerBank; pm[4] = 0;
            prefEpoch += 40 * kGroupsPerBank;
            NN_Tensor * ins[11] = { prefH[hSlot].t, wBlock4x[b].t, sBlock4x[b].t, aBlock4x[b].t,
                                    gdnStAll[sIn].t, gdnCvAll[sIn].t, qsaKvK[b].t, qsaKvV[b].t,
                                    ropeTbl64_1024.t, prefScratch.t, prefBlk4Meta.t };
            NN_Tensor * outs[3] = { prefH[1 - hSlot].t, gdnStAll[sOut].t, gdnCvAll[sOut].t };
            const double startNpu = nowMs();
            OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(mPrefBlock4x.exec, ins, 11, outs, 3);
            ms.prefill += nowMs() - startNpu;
            if (rc != OH_NN_SUCCESS && npuErrCnt++ < 10) {
                LOGe("[MCPM47] mPrefBlock4x(b%{public}d, T=%{public}d) rc=%{public}d", b, T, (int)rc);
            }
            hSlot = 1 - hSlot;

            if (captureTaps) {
                // Five post-QSA features, one for each non-final group.
                const auto * taps = (const uint16_t *)prefScratch.ptr + 16 * 524288;
                for (int tap = 0; tap < 5; ++tap) {
                    const auto * feature = taps + tap * 524288;
                    for (int t = tapStart; t < T; ++t)
                        memcpy(dfTapsH.data() + ((size_t)t * 5 + tap) * kH, feature + t * kH, kH * 2);
                }
            }
        }
        gdnAllSlot = sOut;
        totalSeen += T;

        if (outNextTok) {
            memcpy(decH[0].ptr, (const uint16_t *)prefH[hSlot].ptr + (size_t)(T - 1) * kH, kH * 2);
            runLmHead(decH[0], normFinalIon, 1, outNextTok);
        }
    }

    void forwardDecode(const int32_t * toks, int T, bool captureTaps, bool saveReplay,
                       int32_t * outTop1PerTok, bool checkpointAnchor = false) {
        const double tEmbed = nowMs();
        embedTokensFp16(toks, T, (uint16_t *)decH[0].ptr);
        ms.embed += nowMs() - tEmbed;

        const int pos0 = totalSeen;
        const int sIn  = gdnAllSlot;
        const int sOut = 1 - sIn;
        int hSlot = 0;

        for (int b = 0; b < kBanks; ++b) {
            int32_t * bm = (int32_t *)blk4Meta.ptr;
            bm[0] = T; bm[1] = pos0; bm[2] = gmEpoch; bm[3] = saveReplay ? (checkpointAnchor ? 2 : 1) : 0; bm[4] = b * kGroupsPerBank;
            gmEpoch += 20 * kGroupsPerBank;
            NN_Tensor * ins[11] = { decH[hSlot].t, wBlock4x[b].t, sBlock4x[b].t, aBlock4x[b].t,
                                    gdnStAll[sIn].t, gdnCvAll[sIn].t, qsaKvK[b].t, qsaKvV[b].t,
                                    ropeTbl64_1024.t, decScratch.t, blk4Meta.t };
            NN_Tensor * outs[5] = { decH[1 - hSlot].t, decTap.t, gdnStAll[sOut].t, gdnCvAll[sOut].t, gdnRepAll.t };
            const double startNpu = nowMs();
            OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(mBlock4x.exec, ins, 11, outs, 5);
            ms.blocks += nowMs() - startNpu;
            if (rc != OH_NN_SUCCESS && npuErrCnt++ < 10) {
                LOGe("[MCPM47] mBlock4x(b%{public}d, T=%{public}d) rc=%{public}d", b, T, (int)rc);
            }
            hSlot = 1 - hSlot;

            if (captureTaps) {
                // Five post-QSA features, one for each non-final group.
                const auto * taps = (const uint16_t *)gdnRepAll.ptr + 131072 - 16 * kH;
                for (int tap = 0; tap < 5; ++tap) {
                    const auto * feature = taps + tap * 131072;
                    for (int t = 0; t < T; ++t)
                        memcpy(dfTapsH.data() + ((size_t)t * 5 + tap) * kH, feature + t * kH, kH * 2);
                }
            }
        }
        gdnAllSlot = sOut;
        totalSeen += T;

        if (outTop1PerTok) {
            runLmHead(decH[hSlot], normFinalIon, T, outTop1PerTok);
        }
    }

    // Keep each full append in its own dispatch. Batching reduced wall time
    // but failed the end-to-end response equivalence gate.
    void appendDSparkContext(int T, int tapOffset = 0) {
        if (T <= 0) return;
        for (int off = 0; off < T; off += 16) {
            int curT = std::min(16, T - off);
            memcpy(decH5120.ptr, dfTapsH.data() + (size_t)(tapOffset + off) * 5120, (size_t)curT * 5120 * 2);
            int32_t * dm = (int32_t *)dfMeta.ptr;
            dm[0] = curT; dm[1] = dfSeen + off; dm[2] = gmEpoch; dm[3] = 1;
            gmEpoch += 2;
            NN_Tensor * ins[9]  = { decH5120.t, wDfLayer5x.t, sDfLayer5x.t, aDfLayer5x.t,
                                    dfKvK5x.t, dfKvV5x.t, ropeTbl256_1024.t, decScratch.t, dfMeta.t };
            NN_Tensor * outs[1] = { decH[0].t };
            const double startNpu = nowMs();
            OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(mDspark5x.exec, ins, 9, outs, 1);
            ms.append += nowMs() - startNpu;
            if (rc != OH_NN_SUCCESS && npuErrCnt++ < 10) LOGe("[MCPM47] mDspark5x(App) rc=%{public}d", (int)rc);
        }
        dfSeen += T;
    }

    void proposeDSpark(int32_t anchorTok, int B, int pendingAppN, int32_t * outDraft) {
        // DSpark is anchor-first. Position zero predicts the first draft
        // token (llama.cpp-omni/common/speculative.cpp, is_dspark branch).
        // B includes the target's bonus token, so only B-1 rows are needed.
        --B;
        auto * input = static_cast<uint16_t *>(decH5120.ptr);
        embedTokensFp16(&anchorTok, 1, input);
        for (int i = 1; i < B; ++i) memcpy(input + i * kH, maskEmbedding.data(), kH * 2u);

        int32_t * dm = (int32_t *)dfMeta.ptr;
        if (pendingAppN > 0 && pendingAppN <= 16) {
            memcpy((uint16_t *)decScratch.ptr + 2048u, dfTapsH.data(), (size_t)pendingAppN * 5120u * 2u);
            dm[0] = B; dm[1] = dfSeen + pendingAppN; dm[2] = gmEpoch; dm[3] = 2;
            dm[4] = pendingAppN; dm[5] = dfSeen;
            dfSeen += pendingAppN;
            gmEpoch += 36;
        } else {
            dm[0] = B; dm[1] = dfSeen; dm[2] = gmEpoch; dm[3] = 0;
            gmEpoch += 32;
        }
        NN_Tensor * ins[9]  = { decH5120.t, wDfLayer5x.t, sDfLayer5x.t, aDfLayer5x.t,
                                dfKvK5x.t, dfKvV5x.t, ropeTbl256_1024.t, decScratch.t, dfMeta.t };
        NN_Tensor * outs[1] = { decH[0].t };
        const double startNpu = nowMs();
        OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(mDspark5x.exec, ins, 9, outs, 1);
        ms.draft += nowMs() - startNpu;
        if (rc != OH_NN_SUCCESS && npuErrCnt++ < 10) LOGe("[MCPM47] mDspark5x(Prop) rc=%{public}d", (int)rc);

        // Preserve all bidirectional mask positions, project only the rows
        // likely to survive the target's first mismatch.
        runLmHeadMarkov(decH[0], normDfFinalIon, std::min(B, projectionRows), anchorTok, outDraft);
    }

    void snapshotGdn() { snapAllSlot = gdnAllSlot; }

    void rollbackAndCommit(int prevSeen, int nCommit, int checkpoint) {
        totalSeen = prevSeen + nCommit;
        // Any other prefix (including a full hit in anchor mode) must
        // replay from the untouched input bank, never from the checkpoint.
        if (nCommit == checkpoint) return;
        const int sIn = snapAllSlot, sOut = 1 - sIn;
        int32_t * rm = (int32_t *)repMeta.ptr;
        rm[0] = nCommit;
        NN_Tensor * ins[5]  = { gdnStAll[sIn].t, gdnCvAll[sIn].t, gdnRepAll.t, gdnAuxAll.t, repMeta.t };
        NN_Tensor * outs[2] = { gdnStAll[sOut].t, gdnCvAll[sOut].t };
        const double startNpu = nowMs();
        OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(mGdnReplay18.exec, ins, 5, outs, 2);
        ms.replay += nowMs() - startNpu;
        if (rc != OH_NN_SUCCESS && npuErrCnt++ < 10) LOGe("[MCPM47] mGdnReplay18 rc=%{public}d", (int)rc);
        gdnAllSlot = sOut;
    }
};

struct Mcpm47NpuState {
    Mcpm47V3Engine       eng;
    CompactBpeTokenizer  tok;
    std::vector<uint16_t> pendingVisEmb;
    int                  pendingVisToks = 0;
    double               lastVisMs = 0.0;
    bool                 enableThinking = false;
    bool                 sharePrefix = true;
    bool                 lastTurnEndedWithEosInKv = false;
    int32_t              pendingTailTok = -1;
    std::mutex           statsMu;
    std::string          lastStats;
};

static Qwen4Chat qwen;
static Mcpm47NpuState * g_mcpm = nullptr;
static std::atomic<bool> g_mcpmStreamRunning{false};
static std::atomic<bool> g_mcpmCancel{false};

static Mcpm47NpuState * ensureState() {
    if (!g_mcpm) g_mcpm = new Mcpm47NpuState();
    return g_mcpm;
}

static std::string getStringArg(napi_env env, napi_value v) {
    size_t len = 0;
    napi_get_value_string_utf8(env, v, nullptr, 0, &len);
    std::string s(len, '\0');
    if (len > 0) napi_get_value_string_utf8(env, v, &s[0], len + 1, &len);
    return s;
}

static napi_value makeInt(napi_env env, int v) {
    napi_value out = nullptr;
    napi_create_int32(env, v, &out);
    return out;
}

static napi_value makeUndef(napi_env env) {
    napi_value out = nullptr;
    napi_get_undefined(env, &out);
    return out;
}

// =================================================================================================
// Async Load: mcpm47Load(modelDir: string): Promise<number>
// =================================================================================================
struct LoadWork {
    napi_async_work work = nullptr;
    napi_deferred   deferred = nullptr;
    std::string     modelDir;
    int             rc = 0;
};

static void Mcpm47LoadExecute(napi_env, void * data) {
    auto * w = static_cast<LoadWork *>(data);
    Mcpm47NpuState * st = ensureState();
    KirinMetrics{}.publish();
    st->eng.destroy();
    st->tok.unload();
    st->pendingVisEmb.clear();
    st->pendingVisToks = 0;
    st->lastTurnEndedWithEosInKv = false;
    st->pendingTailTok = -1;

    double t0 = nowMs();
    qwen.unload();
    if (w->modelDir.find("/qwen4-35b-a3b-npu/") != std::string::npos) {
#ifdef KIRIN_PAIR_CHECK
        if (kirin_check_pair_q2() != 0) {
            std::lock_guard<std::mutex> lock(st->statsMu);
            st->lastStats = "Q2 comparison failed or I8MM unavailable";
            w->rc = 1;
            return;
        }
#endif
        w->rc = qwen.load(w->modelDir);
        std::lock_guard<std::mutex> lock(st->statsMu);
        st->lastStats = w->rc ? "Qwen4 init failed" : std::string(kirin_npu::kirinSocName()) + " · Qwen4 · DFlash2";
#ifdef KIRIN_PAIR_CHECK
        if (!w->rc) st->lastStats += " · Q2 check passed";
#endif
        return;
    }
    auto & banks = st->eng.banks;
    banks = Mcpm47Banks{};
    if (w->modelDir.size() >= 5 && w->modelDir.compare(w->modelDir.size()-5, 5, ".gguf") == 0) {
        if (!banks.inspect(w->modelDir)) { w->rc = 11; return; }
        w->modelDir.resize(w->modelDir.find_last_of('/'));
        LOGi("[MCPM47] GGUF validated, 7 banks, direct read");
    }
    if (!st->tok.load(banks.source(w->modelDir, "mcpm47_tok.bin"), banks.tokenizer)) {
        LOGe("[MCPM47] Failed to load tokenizer: %{public}s/mcpm47_tok.bin", w->modelDir.c_str());
        w->rc = 10;
        return;
    }
    LOGi("[MCPM47] Loaded mcpm47_tok.bin in %{public}.1f ms", nowMs() - t0);

    w->rc = st->eng.init(w->modelDir);
    if (w->rc == 0) {
        double pssMiB = (double)readSmapsPssKB() / 1024.0;
        double ionMiB = (double)st->eng.totalIonBytes / 1048576.0;
        char buf[160];
        snprintf(buf, sizeof(buf), "Kirin 9050 NPU · ION %.0fM · PSS+ION %.0fM", ionMiB, pssMiB + ionMiB);
        std::lock_guard<std::mutex> lk(st->statsMu);
        st->lastStats = buf;
    }
}

static void Mcpm47LoadComplete(napi_env env, napi_status, void * data) {
    auto * w = static_cast<LoadWork *>(data);
    napi_value rcVal = makeInt(env, w->rc);
    if (w->rc == 0) napi_resolve_deferred(env, w->deferred, rcVal);
    else            napi_reject_deferred(env, w->deferred, rcVal);
    napi_delete_async_work(env, w->work);
    delete w;
}

// =================================================================================================
// Async Vision Prefill: mcpm47PrefillImage(bytes: ArrayBuffer): Promise<number>
// =================================================================================================
struct VisWork {
    napi_async_work      work = nullptr;
    napi_deferred        deferred = nullptr;
    std::vector<uint8_t> bytes;
    int                  rc = 0;
};

static void Mcpm47VisExecute(napi_env, void * data) {
    auto * w = static_cast<VisWork *>(data);
    if (!g_mcpm || !g_mcpm->eng.initialized) {
        w->rc = 1;
        return;
    }
    int srcW = 0, srcH = 0, comp = 0;
    unsigned char * rgb = stbi_load_from_memory(w->bytes.data(), (int)w->bytes.size(), &srcW, &srcH, &comp, 3);
    if (!rgb || srcW <= 0 || srcH <= 0) {
        LOGe("[MCPM47] stbi_load_from_memory failed (len=%{public}zu)", w->bytes.size());
        if (rgb) stbi_image_free(rgb);
        w->rc = 3;
        return;
    }

    std::vector<uint16_t> visEmb;
    int numVisToks = 0;
    double visMs = 0.0, peakVisIon = 0.0;
    bool ok = encodeVisionRgbStreaming(g_mcpm->eng.devId, g_mcpm->eng.dataDir, g_mcpm->eng.banks,
                                       rgb, srcW, srcH, 24,
                                       visEmb, numVisToks, visMs, peakVisIon);
    stbi_image_free(rgb);
    if (!ok || numVisToks <= 0) {
        LOGe("[MCPM47] encodeVisionRgbStreaming failed");
        w->rc = 4;
        return;
    }
    g_mcpm->pendingVisEmb.swap(visEmb);
    g_mcpm->pendingVisToks = numVisToks;
    g_mcpm->lastVisMs = visMs;
    LOGi("[MCPM47] Vision encoded %{public}dx%{public}d -> %{public}d tok in %{public}.1f ms | PeakVisION=%{public}.1f MiB (FREED)",
         srcW, srcH, numVisToks, visMs, peakVisIon);
    {
        char buf[160];
        snprintf(buf, sizeof(buf), "Vision %d tok (%.2fs) · NPU Ready", numVisToks, visMs / 1000.0);
        std::lock_guard<std::mutex> lk(g_mcpm->statsMu);
        g_mcpm->lastStats = buf;
    }
    w->rc = 0;
}

static void Mcpm47VisComplete(napi_env env, napi_status, void * data) {
    auto * w = static_cast<VisWork *>(data);
    napi_value rcVal = makeInt(env, w->rc);
    if (w->rc == 0) napi_resolve_deferred(env, w->deferred, rcVal);
    else            napi_reject_deferred(env, w->deferred, rcVal);
    napi_delete_async_work(env, w->work);
    delete w;
}

// =================================================================================================
// Async Streaming Generation: mcpm47StreamUserPrompt(prompt, maxTokens, onToken, onDone): number
// =================================================================================================
struct McpmTokEvt {
    bool        isDone = false;
    bool        cancelled = false;
    std::string text;
};

struct McpmStreamCtx {
    napi_threadsafe_function tsfnToken = nullptr;
    napi_ref                 onDone = nullptr;
    std::string              prompt;
    int                      maxTokens = 512;
    bool                     les2 = false;
};

// Use one FIFO for text and completion. A separate TSFN can dispatch
// completion first, particularly when the UI resumes from suspension.
static void McpmStreamFinalize(napi_env env, void * data, void *) {
    auto * ctx = static_cast<McpmStreamCtx *>(data);
    if (env) napi_delete_reference(env, ctx->onDone);
    delete ctx;
}

static void McpmTokJsCb(napi_env env, napi_value jsCb, void * context, void * data) {
    auto * evt = static_cast<McpmTokEvt *>(data);
    if (env && jsCb) {
        napi_value arg, undef;
        if (evt->isDone) {
            auto * ctx = static_cast<McpmStreamCtx *>(context);
            napi_get_reference_value(env, ctx->onDone, &jsCb);
            napi_get_boolean(env, evt->cancelled, &arg);
        } else {
            napi_create_string_utf8(env, evt->text.c_str(), evt->text.size(), &arg);
        }
        napi_get_undefined(env, &undef);
        napi_call_function(env, undef, jsCb, 1, &arg, nullptr);
    }
    delete evt;
}

// Check generated tokens only. A repeated ideograph alone (laughter),
// indentation, numerical runs and fenced code must not trigger this rule.
static bool loopsInProse(const std::vector<int32_t> & ids, size_t prompt,
                         const std::string & text, int32_t next) {
    const size_t n = ids.size();
    if (n < prompt || n - prompt < 6) return false;
    for (size_t period = 1; period <= 12 && period * 6 <= n - prompt; ++period) {
        if (ids[n - period] != next ||
            !std::equal(ids.end() - 6 * period, ids.end() - period, ids.end() - 5 * period)) continue;
        // Require six identical UTF-8 phrases with CJK text and punctuation.
        // This also rejects partial byte tokens at the boundaries.
        for (size_t len = 6; len <= 48 && len * 6 <= text.size(); ++len) {
            const size_t off = text.size() - len;
            if (text.compare(text.size() - 6*len, 5*len, text, text.size() - 5*len, 5*len) != 0) continue;
            const auto unit = text.substr(off);
            if (!isValidUtf8(unit) || unit.find_first_of("\r\n") != std::string::npos) continue;
            if (unit.find("，") == std::string::npos && unit.find("。") == std::string::npos &&
                unit.find("、") == std::string::npos && unit.find("；") == std::string::npos) continue;
            bool han = false;
            for (size_t i = 0; i+2 < unit.size(); ++i) {
                const auto b = static_cast<unsigned char>(unit[i]);
                if ((b == 0xe4 && static_cast<unsigned char>(unit[i+1]) >= 0xb8) ||
                    (b >= 0xe5 && b <= 0xe9)) han = true;
            }
            if (!han) continue;
            bool code = false;
            for (size_t i = text.find("```"); i != std::string::npos; i = text.find("```", i + 3))
                code = !code;
            return !code;
        }
    }
    return false;
}

// Catch repeated mapping entries even when the next token is a
// separate indentation token. Never penalize indentation on its own.
static bool repeatsMapping(const std::string & text, const std::string & next) {
    if (text.size() < 18 || next.empty()) return false;
    const auto nl = text.rfind('\n');
    if (nl == std::string::npos || nl == 0 || text.size() - nl > 128) return false;
    const auto start = text.rfind('\n', nl - 1) + 1;
    const size_t width = nl + 1 - start;
    if (width < 6 || width > 256 || start < 2 * width) return false;
    if (text.compare(start - 2*width, 2*width, text, start - width, 2*width)) return false;
    const size_t offset = text.size() - nl - 1;
    if (offset >= width || text.compare(nl+1, offset, text, start, offset)) return false;
    const auto key = text.find_first_not_of(" \t", start);
    if (key >= nl || text.find(':', key) >= nl || text[nl - 1] != ',') return false;
    const auto pos = next.find_first_not_of(" \t");
    if (pos == std::string::npos || pos + offset != key - start) return false;
    return text.compare(key, next.size() - pos, next, pos) == 0;
}

// The same example may legitimately be shown twice. Intervene only if
// multiple complete top-level test statements recur in a short run.
// Do not treat a common indentation prefix or a repeated keyword as a loop.
static bool repeatsTestLines(const std::string & text, const std::string & next) {
    if (text.empty() || text.back() != '\n' ||
        (next.compare(0, 5, "print") != 0 && next.compare(0, 6, "assert") != 0)) return false;
    size_t start[12], len[12], end = text.size() - 1;
    int duplicates = 0;
    for (int i = 0; i < 12 && end; ++i) {
        const auto nl = text.rfind('\n', end - 1);
        start[i] = nl == std::string::npos ? 0 : nl + 1;
        len[i] = end - start[i];
        if (len[i] < 8 || (text.compare(start[i], 6, "print(") != 0 &&
                           text.compare(start[i], 7, "assert ") != 0)) break;
        for (int j = 0; j < i; ++j) {
            if (len[i] == len[j] && !text.compare(start[i], len[i], text, start[j], len[j])) {
                if (++duplicates == 2) return true;
                break;
            }
        }
        if (!start[i]) break;
        end = start[i] - 1;
    }
    return false;
}

// Speculate a numbered sequence only after three consecutive values with
// identical separators. Re-tokenize the continuation to handle digit carries.
// This path never emits tokens directly. A mismatch goes through GDN replay.
static bool proposeSequence(const CompactBpeTokenizer & tok, const std::string & text,
                            int count, int32_t * draft) {
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    size_t end = text.size();
    auto scan = [&](int & value, std::string & tail) {
        size_t limit = end;
        while (end && !digit(text[end - 1]) && limit - end < 64) --end;
        tail = text.substr(end, limit - end);
        size_t right = end;
        while (end && digit(text[end - 1])) --end;
        if (right == end || right - end > 7 || (right - end > 1 && text[end] == '0')) return false;
        value = 0;
        for (size_t j = end; j < right; ++j) value = value * 10 + text[j] - '0';
        return true;
    };
    int last, prev, first;
    std::string partial, sep, earlier;
    if (!scan(last, partial) || !scan(prev, sep) || !scan(first, earlier) ||
        sep.empty() || sep != earlier || sep.compare(0, partial.size(), partial) ||
        last != prev + 1 || prev != first + 1) return false;
    std::string next = sep.substr(partial.size());
    for (int i = 1; i <= count; ++i) next += std::to_string(last + i) + sep;
    std::vector<int32_t> ids;
    tok.encode(next, ids, false);
    if (ids.size() < (size_t)count) return false;
    std::copy_n(ids.data(), count, draft);
    return true;
}

static bool proposeLookup(const std::vector<int32_t> & history, int promptLen,
                          int count, int32_t * draft) {
    const int n = (int)history.size();
    int match = -1;
    int best = 5;
    for (int i = n - count - 1; i >= best; --i) {
        // Never copy across the boundary between the prompt and its answer.
        if (i < promptLen && i + count >= promptLen) continue;
        int len = 0;
        while (len <= i && len < 24 && history[i-len] == history[n-1-len]) ++len;
        if (len > best) {
            best = len;
            match = i;
            if (len == 24) break;
        }
    }
    if (match < 0) return false;
    std::copy_n(history.data() + match + 1, count, draft);
    return true;
}

static void mcpm47StreamWorker(McpmStreamCtx * ctx) {
    // A fresh detached thread owns each turn. A denied QoS request leaves
    // normal scheduling in place and does not affect the UI thread.
    (void)OH_QoS_SetThreadQoS(QOS_USER_INITIATED);
#if defined(__linux__)
    {
        cpu_set_t cs; CPU_ZERO(&cs);
        for (int c = 4; c < 16; ++c) CPU_SET(c, &cs);
        sched_setaffinity(0, sizeof(cs), &cs);
    }
#endif
    bool cancelled = false;

    auto emitChunk = [&](const std::string & s) {
        if (s.empty()) return;
        auto * evt = new McpmTokEvt();
        evt->text = s;
        if (napi_call_threadsafe_function(ctx->tsfnToken, evt, napi_tsfn_blocking) != napi_ok)
            delete evt;
    };

    if (g_mcpm && qwen.active()) {
        std::string stats;
        bool ok = qwen.stream(ctx->prompt, ctx->maxTokens, g_mcpm->enableThinking, ctx->les2, emitChunk, stats);
        cancelled = g_mcpmCancel.load();
        if (ok) {
            std::lock_guard<std::mutex> lk(g_mcpm->statsMu);
            g_mcpm->lastStats = stats;
            LOGi("[Qwen4] %{public}s", stats.c_str());
        } else if (!cancelled) {
            LOGe("[Qwen4] stream failed");
            emitChunk("Qwen4 inference failed");
        }
    } else if (g_mcpm && g_mcpm->eng.initialized && g_mcpm->tok.isLoaded()) {
        Mcpm47V3Engine & eng = g_mcpm->eng;
        CompactBpeTokenizer & tok = g_mcpm->tok;

        // Encode user text once
        std::vector<int32_t> userTextToks;
        tok.encode(ctx->prompt.empty() ? std::string(" ") : ctx->prompt, userTextToks, false);

        // Take ownership of any staged visual tokens
        std::vector<uint16_t> visEmb;
        int numVisToks = g_mcpm->pendingVisToks;
        if (numVisToks > 0) {
            visEmb.swap(g_mcpm->pendingVisEmb);
            g_mcpm->pendingVisToks = 0;
        }

        auto buildTurnTokens = [&](bool isFollowUp, std::vector<int32_t> & outToks, int & outImgStart) {
            outToks.clear();
            outImgStart = -1;
            if (isFollowUp) {
                if (g_mcpm->pendingTailTok >= 0) {
                    outToks.push_back(g_mcpm->pendingTailTok);
                }
                if (!g_mcpm->lastTurnEndedWithEosInKv) {
                    outToks.push_back(CompactBpeTokenizer::kTokImEnd);
                }
                outToks.push_back(198); // "\n"
            }
            outToks.push_back(CompactBpeTokenizer::kTokImStart);
            outToks.push_back(846); // "user"
            outToks.push_back(198); // "\n"
            if (numVisToks > 0) {
                outToks.push_back(CompactBpeTokenizer::kTokImgStart);
                outImgStart = (int)outToks.size();
                for (int k = 0; k < numVisToks; ++k) outToks.push_back(CompactBpeTokenizer::kTokImagePad);
                outToks.push_back(CompactBpeTokenizer::kTokImgEnd);
                outToks.push_back(198); // "\n"
            }
            for (int32_t id : userTextToks) outToks.push_back(id);
            outToks.push_back(CompactBpeTokenizer::kTokImEnd);
            outToks.push_back(198); // "\n"
            outToks.push_back(CompactBpeTokenizer::kTokImStart);
            outToks.push_back(74455); // "assistant"
            outToks.push_back(198); // "\n"
            outToks.push_back(CompactBpeTokenizer::kTokThinkOpen);
            if (g_mcpm->enableThinking) {
                outToks.push_back(198); // "\n"
            } else {
                outToks.push_back(271); // "\n\n"
                outToks.push_back(CompactBpeTokenizer::kTokThinkClose);
                outToks.push_back(271); // "\n\n"
            }
        };

        std::vector<int32_t> turnToks;
        int imgStart = -1;
        buildTurnTokens(eng.totalSeen > 0, turnToks, imgStart);

        // Stay safely inside kMaxCtx = 1024; auto-reset if multi-turn history would overflow
        if (eng.totalSeen > 0 && eng.totalSeen + (int)turnToks.size() + 64 >= kMaxCtx) {
            LOGw("[MCPM47] Context %{public}d + %{public}zu nearing %{public}d -> resetting KV for new turn",
                 eng.totalSeen, turnToks.size(), kMaxCtx);
            eng.resetState();
            g_mcpm->lastTurnEndedWithEosInKv = false;
            g_mcpm->pendingTailTok = -1;
            buildTurnTokens(false, turnToks, imgStart);
        }
        if ((int)turnToks.size() > kMaxCtx - 64) {
            size_t excess = turnToks.size() - (size_t)(kMaxCtx - 64);
            if (userTextToks.size() > excess) {
                // Keep the initial instructions and the final question when
                // the fixed NPU window cannot hold the entire document.
                const size_t head = (userTextToks.size() - excess) / 2;
                userTextToks.erase(userTextToks.begin() + head,
                                   userTextToks.begin() + head + excess);
                LOGw("[MCPM47] Context limit, omitted %{public}zu middle tokens", excess);
            } else {
                userTextToks.clear();
            }
            buildTurnTokens(eng.totalSeen > 0, turnToks, imgStart);
        }
        g_mcpm->pendingTailTok = -1;
        g_mcpm->lastTurnEndedWithEosInKv = false;

        const int T = (int)turnToks.size();
        std::vector<uint16_t> fullEmb;
        if (numVisToks > 0 && imgStart >= 0) {
            fullEmb.resize((size_t)T * kH);
            eng.embedTokensFp16(turnToks.data(), T, fullEmb.data());
            memcpy(fullEmb.data() + (size_t)imgStart * kH, visEmb.data(), (size_t)numVisToks * kH * 2u);
        }

        // The target sees the full turn. A 16-row draft tail fits with the
        // first proposal, but on short prompts truncation reduced accepted
        // tokens per round in both Chinese dialogue and code. Keep them whole.
        constexpr int draftTail = 16;
        const int draftStart = (eng.totalSeen == 0 && numVisToks == 0 && T > 128) ? T - draftTail : 0;
        int promptTail = 0;
        double draftMs = 0;
        const int errorsBefore = eng.npuErrCnt;
        int32_t firstTok = 0;
        eng.ms = {};
        const double cpu0 = eng.workerCpuMs();
        double tP0 = nowMs();
        const double gapMs = tP0 - eng.lastActivityMs;
        const int prior = eng.totalSeen;
        const bool fresh = prior == 0;
        const bool eligible = g_mcpm->sharePrefix && fresh && numVisToks == 0 &&
                              draftStart >= Mcpm47V3Engine::PrefixBlock::rows;
        const int reused = eligible && eng.prefix.restore(eng, turnToks) ? eng.totalSeen : 0;
        KirinMetrics live;
        live.phase = "prefill";
        live.mode = prior ? "live" : (reused ? "block_ram" : "cold");
        live.input = prior + T;
        live.cached = prior + reused;
        live.publish();
        for (int off = reused; off < T; off += 512) {
            int cur = std::min(512, T - off);
            bool isLast = (off + cur >= T);
            const uint16_t * embPtr = fullEmb.empty() ? nullptr : (fullEmb.data() + (size_t)off * kH);
            const int skip = std::clamp(draftStart - off, 0, cur);
            eng.forwardPrefill(turnToks.data() + off, cur, skip < cur,
                               isLast ? &firstTok : nullptr, embPtr, skip);
            const double tDraft = nowMs();
            // The first proposal can consume the final partial KV append
            // in the same dispatch. Keep the original block boundaries.
            const int count = cur - skip;
            if (isLast && count > 0 && ctx->maxTokens >= 4 &&
                firstTok != CompactBpeTokenizer::kTokImEnd && firstTok != CompactBpeTokenizer::kTokEot &&
                !g_mcpmCancel.load() && eng.totalSeen + 6 <= kMaxCtx)
                promptTail = (count - 1) % 16 + 1;
            eng.appendDSparkContext(count - promptTail, skip);
            if (promptTail && cur > promptTail) {
                memmove(eng.dfTapsH.data(), eng.dfTapsH.data() + (size_t)(cur - promptTail) * 5120,
                        (size_t)promptTail * 5120 * sizeof(uint16_t));
            }
            draftMs += nowMs() - tDraft;
            if (eligible && off == 0 && eng.npuErrCnt == errorsBefore && !g_mcpmCancel.load())
                eng.prefix.capture(eng, turnToks);
            live.computed = off + cur - reused;
            live.prefillMs = nowMs() - tP0;
            live.publish();
        }
        double prefMs = nowMs() - tP0;
        const double cpu1 = eng.workerCpuMs();
        const double cpuMs = cpu0 >= 0.0 && cpu1 >= cpu0 ? cpu1 - cpu0 : -1.0;
        const auto prefillTiming = eng.ms;
        eng.ms = {};

        if (g_mcpm->enableThinking) {
            emitChunk("<think>\n");
        }

        std::string utf8Buf, generated;
        auto pushToken = [&](int32_t tid) {
            if (tid == CompactBpeTokenizer::kTokImEnd || tid == CompactBpeTokenizer::kTokEot) return;
            std::string piece = tok.decodeToken(tid);
            if (piece.empty()) return;
            generated += piece;
            utf8Buf += piece;
            if (isValidUtf8(utf8Buf)) {
                emitChunk(utf8Buf);
                utf8Buf.clear();
            }
        };

        auto isEos = [](int32_t tid) {
            return tid == CompactBpeTokenizer::kTokImEnd || tid == CompactBpeTokenizer::kTokEot;
        };

        const int maxGen = std::max(1, std::min(ctx->maxTokens, kMaxCtx - eng.totalSeen - 2));
        // Search only the current request and committed output. Even an exact
        // suffix match is a proposal: the same target and rollback path apply.
        std::vector<int32_t> history = turnToks;
        history.reserve(T + maxGen);
        int loopCorrections = 0;
        const auto selectTarget = [&](int row, int32_t prediction) {
            if (isEos(prediction)) return prediction;
            if (!loopsInProse(history, T, generated, prediction)) {
                if (generated.size() < 18 ||
                    (generated.back() != '\n' && generated.back() != ' ' && generated.back() != '\t'))
                    return prediction;
                const auto piece = tok.decodeToken(prediction);
                if (!repeatsTestLines(generated, piece) && !repeatsMapping(generated, piece))
                    return prediction;
            }
            const int32_t choice = eng.alternativeTarget(row, prediction);
            if (choice != prediction) ++loopCorrections;
            return choice;
        };
        int verifyCalls = 0, verifyRows = 0, anchorChecks = 0, replays = 0;
        int anchorHits = 0, lostFullHits = 0;
        int recent = 0;
        int lookupRounds = 0, dsRounds = 0, dsAccepted = 0, dsProposed = 0;
        int produced = 0;
        int rounds = 0;
        int pendingAppN = promptTail;
        double tD0 = nowMs();
        live.phase = "decode";
        live.prefillMs = prefMs;
        auto publishDecode = [&](double elapsed) {
            live.output = produced;
            live.decodeTps = (produced > 1 && elapsed > 0.01) ? (produced - 1) * 1000.0 / elapsed : 0;
            live.hit = dsProposed ? 100.0 * dsAccepted / dsProposed : -1.0;
            live.acceptance = rounds ? (double)std::max(0, produced - 1) / rounds : 0;
            live.publish();
        };
        publishDecode(0);

        if (!g_mcpmCancel.load() && !isEos(firstTok)) {
            history.push_back(firstTok);
            // Short first turns retain all prompt taps. Never narrow the
            // target head, or shrink the draft again after a correction.
            eng.compactDraft = fresh && !numVisToks && T <= 128;
            eng.draftVocab = eng.compactDraft ? 131072 : 143360;
            eng.observeTarget(firstTok);
            pushToken(firstTok);
            produced = 1;
            int32_t anchor = firstTok;
            bool endedCleanly = false;

            while (produced < maxGen && !g_mcpmCancel.load()) {
                publishDecode(nowMs() - tD0);
                int avail = kMaxCtx - eng.totalSeen - 2;
                if (avail <= 1) break;

                int curB = std::min(16, std::min(maxGen - produced + 1, avail));
                if (curB >= 4) {
                    bool usedDSpark = false;
                    int32_t draft[16];
                    if (proposeSequence(tok, generated, curB - 1, draft) ||
                        proposeLookup(history, T, curB - 1, draft)) {
                        if (pendingAppN) eng.appendDSparkContext(pendingAppN);
                        ++lookupRounds;
                    } else {
                        // Keep all bidirectional inputs. A low hit rate alone
                        // is not evidence that the correct ids are outside the
                        // shortlist. Only observeTarget expands the vocabulary.
                        eng.projectionRows = dsRounds >= 4 && recent < 5 ? 7 : 15;
                        eng.proposeDSpark(anchor, curB, pendingAppN, draft);
                        curB = eng.verifyWidth;
                        usedDSpark = true;
                    }
                    pendingAppN = 0;

                    int32_t blk[16];
                    blk[0] = anchor;
                    for (int j = 0; j < curB - 1; ++j) blk[j + 1] = draft[j];

                    const int prevSeen = eng.totalSeen;
                    eng.snapshotGdn();
                    int32_t verOut[16];
                    // On low-acceptance turns a rejection at position zero
                    // is much more common than accepting the entire draft.
                    const bool checkpointAnchor = usedDSpark && dsAccepted < 2 * dsRounds;
                    eng.forwardDecode(blk, curB, true, true, verOut, checkpointAnchor);

                    int nAcc = 0;
                    int32_t afterTok = verOut[0];
                    bool hitEosInDraft = false;
                    bool hitMaxInDraft = false;
                    for (int j = 0; j < curB - 1; ++j) {
                        verOut[j] = selectTarget(j, verOut[j]);
                        if (verOut[j] == draft[j]) {
                            nAcc++;
                            if (isEos(draft[j])) {
                                hitEosInDraft = true;
                                break;
                            }
                            history.push_back(draft[j]);
                            pushToken(draft[j]);
                            produced++;
                            afterTok = verOut[j + 1];
                            if (produced >= maxGen) {
                                hitMaxInDraft = true;
                                break;
                            }
                        } else {
                            afterTok = verOut[j];
                            break;
                        }
                    }

                    if (usedDSpark) {
                        recent = (recent * 3 + 2) / 4 + nAcc;
                        ++dsRounds;
                        dsAccepted += nAcc;
                        dsProposed += curB - 1;
                    }
                    if (nAcc == curB - 1 && !hitEosInDraft && !hitMaxInDraft)
                        afterTok = selectTarget(nAcc, afterTok);
                    eng.observeTarget(afterTok);
                    int nCommit = nAcc + 1;
                    eng.rollbackAndCommit(prevSeen, nCommit, checkpointAnchor ? 1 : curB);
                    ++verifyCalls;
                    verifyRows += curB;
                    if (checkpointAnchor) {
                        ++anchorChecks;
                        if (nCommit == 1) ++anchorHits;
                        if (nCommit == curB) ++lostFullHits;
                    }
                    if (nCommit != (checkpointAnchor ? 1 : curB)) ++replays;
                    pendingAppN = nCommit;
                    rounds++;

                    if (hitEosInDraft) {
                        g_mcpm->lastTurnEndedWithEosInKv = true;
                        g_mcpm->pendingTailTok = -1;
                        endedCleanly = true;
                        break;
                    }
                    if (hitMaxInDraft) {
                        g_mcpm->lastTurnEndedWithEosInKv = false;
                        g_mcpm->pendingTailTok = -1; // draft[nAcc-1] already committed in KV!
                        endedCleanly = true;
                        break;
                    }
                    if (isEos(afterTok)) {
                        g_mcpm->lastTurnEndedWithEosInKv = false;
                        g_mcpm->pendingTailTok = -1;
                        endedCleanly = true;
                        break;
                    }
                    if (produced < maxGen && !g_mcpmCancel.load()) {
                        history.push_back(afterTok);
                        pushToken(afterTok);
                        produced++;
                        anchor = afterTok;
                    } else {
                        g_mcpm->lastTurnEndedWithEosInKv = false;
                        g_mcpm->pendingTailTok = -1;
                        endedCleanly = true;
                        break;
                    }
                } else {
                    if (pendingAppN > 0) {
                        eng.appendDSparkContext(pendingAppN);
                        pendingAppN = 0;
                    }
                    int32_t nt = 0;
                    eng.forwardDecode(&anchor, 1, true, false, &nt);
                    nt = selectTarget(0, nt);
                    eng.appendDSparkContext(1);
                    rounds++;
                    if (isEos(nt)) {
                        g_mcpm->lastTurnEndedWithEosInKv = false;
                        g_mcpm->pendingTailTok = -1;
                        endedCleanly = true;
                        break;
                    }
                    history.push_back(nt);
                    pushToken(nt);
                    produced++;
                    anchor = nt;
                }
            }

            if (pendingAppN > 0) {
                eng.appendDSparkContext(pendingAppN);
                pendingAppN = 0;
            }
            if (!endedCleanly) {
                g_mcpm->pendingTailTok = anchor;
                g_mcpm->lastTurnEndedWithEosInKv = false;
            }
        } else if (promptTail) {
            // A cancellation can race with the first-token callback.
            eng.appendDSparkContext(promptTail);
        } else if (isEos(firstTok)) {
            g_mcpm->lastTurnEndedWithEosInKv = false;
            g_mcpm->pendingTailTok = -1;
        }

        if (g_mcpmCancel.load()) {
            cancelled = true;
        }
        if (!utf8Buf.empty() && isValidUtf8(utf8Buf)) {
            emitChunk(utf8Buf);
            utf8Buf.clear();
        }

        eng.lastActivityMs = nowMs();
        double decMs = eng.lastActivityMs - tD0;
        live.phase = cancelled ? "stopped" : "done";
        publishDecode(decMs);
        const int computed = T - reused;
        double prefTps = (prefMs > 0.01) ? (computed * 1000.0 / prefMs) : 0.0;
        double decTps  = (decMs > 0.01 && produced > 1) ? ((produced - 1) * 1000.0 / decMs) : 0.0;
        double accX    = (rounds > 0) ? ((double)std::max(0, produced - 1) / (double)rounds) : 1.0;
        double pssMiB  = (double)readSmapsPssKB() / 1024.0;
        double ionMiB  = (double)eng.totalIonBytes / 1048576.0;

        LOGi("[MCPM47] Turn done: Prefill %{public}d tok (%{public}.1f ms, %{public}.0f t/s) | Decode %{public}d tok (%{public}.1f ms, %{public}.1f t/s, acc=%{public}.2fx) | ctx=%{public}d/%{public}d | PSS+ION=%{public}.1f MiB",
             computed, prefMs, prefTps, std::max(0, produced - 1), decMs, decTps, accX, eng.totalSeen, kMaxCtx, pssMiB + ionMiB);
        {
            char buf[512];
            snprintf(buf, sizeof(buf), "%s %.0f t/s · Dec %.1f t/s (%.2fx) · RAM %.0fM | pp=%d/%.2f cached=%d df=%.2f tg=%d/%.2f lookup=%d/%d err=%d ds=%d/%d/%d"
                     " pp_ops=%.2f/%.2f/%.2f/%.2f tg_ops=%.2f/%.2f/%.2f/%.2f/%.2f/%.2f/%.2f verify=%d/%d/%d/%d/%d/%d embed=%.2f/%.2f cpu=%.2f gap=%.0f loops=%d",
                     "Pref", prefTps, decTps, accX, pssMiB + ionMiB,
                     computed, prefMs, live.cached, draftMs, std::max(0, produced-1), decMs, lookupRounds, rounds, eng.npuErrCnt-errorsBefore, dsAccepted, dsProposed, dsRounds,
                     prefillTiming.prefill, prefillTiming.blocks, prefillTiming.head, prefillTiming.append,
                     eng.ms.blocks, eng.ms.head, eng.ms.draft, eng.ms.draftHead, eng.ms.replay, eng.ms.append, eng.ms.markov,
                     verifyCalls, verifyRows, anchorChecks, replays, anchorHits, lostFullHits, prefillTiming.embed, eng.ms.embed, cpuMs, gapMs, loopCorrections);
            std::lock_guard<std::mutex> lk(g_mcpm->statsMu);
            g_mcpm->lastStats = buf;
        }
    }

    auto * doneEvt = new McpmTokEvt();
    doneEvt->isDone = true;
    doneEvt->cancelled = cancelled;
    // No model access after this point. The JS callback can synchronously
    // start a new turn. Never clear a newer worker's busy flag on exit.
    g_mcpmStreamRunning.store(false);
    if (napi_call_threadsafe_function(ctx->tsfnToken, doneEvt, napi_tsfn_blocking) != napi_ok)
        delete doneEvt;
    napi_release_threadsafe_function(ctx->tsfnToken, napi_tsfn_release);
}

} // namespace

// =================================================================================================
// Exported NAPI Entrypoints (registered in napi_init.cpp)
// =================================================================================================

napi_value Mcpm47Load(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);

    napi_value promise;
    napi_deferred deferred;
    napi_create_promise(env, &deferred, &promise);

    if (argc < 1) {
        napi_reject_deferred(env, deferred, makeInt(env, 1));
        return promise;
    }

    auto * w = new LoadWork();
    w->deferred = deferred;
    w->modelDir = getStringArg(env, argv[0]);

    napi_value resName;
    napi_create_string_utf8(env, "Mcpm47.Load", NAPI_AUTO_LENGTH, &resName);
    if (napi_create_async_work(env, nullptr, resName, Mcpm47LoadExecute, Mcpm47LoadComplete, w, &w->work) != napi_ok ||
        napi_queue_async_work(env, w->work) != napi_ok) {
        if (w->work) napi_delete_async_work(env, w->work);
        delete w;
        napi_reject_deferred(env, deferred, makeInt(env, 9));
        return promise;
    }
    return promise;
}

napi_value Mcpm47PrefillImage(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);

    napi_value promise;
    napi_deferred deferred;
    napi_create_promise(env, &deferred, &promise);

    if (!g_mcpm || !g_mcpm->eng.initialized) {
        napi_reject_deferred(env, deferred, makeInt(env, 1));
        return promise;
    }
    void * data = nullptr;
    size_t length = 0;
    if (argc < 1 || napi_get_arraybuffer_info(env, argv[0], &data, &length) != napi_ok || !data || length == 0) {
        napi_reject_deferred(env, deferred, makeInt(env, 2));
        return promise;
    }

    auto * w = new VisWork();
    w->deferred = deferred;
    w->bytes.assign(reinterpret_cast<const uint8_t *>(data), reinterpret_cast<const uint8_t *>(data) + length);

    napi_value resName;
    napi_create_string_utf8(env, "Mcpm47.PrefillImage", NAPI_AUTO_LENGTH, &resName);
    if (napi_create_async_work(env, nullptr, resName, Mcpm47VisExecute, Mcpm47VisComplete, w, &w->work) != napi_ok ||
        napi_queue_async_work(env, w->work) != napi_ok) {
        if (w->work) napi_delete_async_work(env, w->work);
        delete w;
        napi_reject_deferred(env, deferred, makeInt(env, 6));
        return promise;
    }
    return promise;
}

napi_value Mcpm47StreamUserPrompt(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value argv[5];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    if (argc < 4) return makeInt(env, 1);
    if (!g_mcpm || (!qwen.active() && !g_mcpm->eng.initialized)) return makeInt(env, 5);
    if (g_mcpmStreamRunning.exchange(true)) return makeInt(env, 2);
    g_mcpmCancel.store(false);

    auto * ctx = new McpmStreamCtx();
    ctx->prompt = getStringArg(env, argv[0]);
    int32_t maxTok = 512;
    napi_get_value_int32(env, argv[1], &maxTok);
    ctx->maxTokens = maxTok;
    if (argc >= 5 && qwen.active()) napi_get_value_bool(env, argv[4], &ctx->les2);

    napi_value nTok;
    napi_create_string_utf8(env, "mcpm47StreamToken", NAPI_AUTO_LENGTH, &nTok);
    if (napi_create_reference(env, argv[3], 1, &ctx->onDone) != napi_ok) {
        delete ctx;
        g_mcpmStreamRunning.store(false);
        return makeInt(env, 4);
    }
    if (napi_create_threadsafe_function(env, argv[2], nullptr, nTok, 0, 1, ctx, McpmStreamFinalize, ctx,
                                        McpmTokJsCb, &ctx->tsfnToken) != napi_ok) {
        napi_delete_reference(env, ctx->onDone);
        delete ctx;
        g_mcpmStreamRunning.store(false);
        return makeInt(env, 3);
    }

    KirinMetrics{"prefill"}.publish();
    std::thread(mcpm47StreamWorker, ctx).detach();
    return makeInt(env, 0);
}

napi_value Mcpm47SetEnableThinking(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    bool en = false;
    if (argc >= 1) napi_get_value_bool(env, argv[0], &en);
    ensureState()->enableThinking = en;
    return makeUndef(env);
}

napi_value Mcpm47FullReset(napi_env env, napi_callback_info) {
    if (qwen.active()) qwen.reset();
    KirinMetrics{}.publish();
    if (g_mcpm) {
        std::lock_guard<std::mutex> lk(g_mcpm->statsMu);
        g_mcpm->lastStats.clear();
    }
    if (g_mcpm && g_mcpm->eng.initialized) {
        g_mcpm->eng.resetState();
        g_mcpm->pendingVisEmb.clear();
        g_mcpm->pendingVisToks = 0;
        g_mcpm->lastTurnEndedWithEosInKv = false;
        g_mcpm->pendingTailTok = -1;
        LOGi("[MCPM47] Context reset complete");
    }
    return makeUndef(env);
}

napi_value Mcpm47CancelGeneration(napi_env env, napi_callback_info) {
    g_mcpmCancel.store(true);
    if (qwen.active()) ggml_qwen4_phase3_cancel();
    return makeUndef(env);
}

napi_value Mcpm47Unload(napi_env env, napi_callback_info) {
    g_mcpmCancel.store(true);
    if (qwen.active()) ggml_qwen4_phase3_cancel();
    for (int i = 0; i < 200 && g_mcpmStreamRunning.load(); ++i) {
        usleep(10000);
    }
    qwen.unload();
    if (g_mcpm) {
        g_mcpm->eng.destroy();
        g_mcpm->tok.unload();
        std::vector<uint16_t>().swap(g_mcpm->pendingVisEmb);
        g_mcpm->pendingVisToks = 0;
        g_mcpm->lastTurnEndedWithEosInKv = false;
        g_mcpm->pendingTailTok = -1;
        {
            std::lock_guard<std::mutex> lk(g_mcpm->statsMu);
            g_mcpm->lastStats.clear();
        }
        LOGi("[MCPM47] Unloaded Kirin 9050 NPU engine (all ION freed)");
    }
    return makeUndef(env);
}

napi_value Mcpm47SetPrefixCache(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    bool on = true;
    if (argc && napi_get_value_bool(env, argv[0], &on) == napi_ok && !g_mcpmStreamRunning.load()) {
        auto * st = ensureState();
        st->sharePrefix = on;
        if (!on) st->eng.prefix = Mcpm47V3Engine::PrefixBlock{};
        if (qwen.active()) ggml_qwen4_phase3_set_system_prefix_cache(on ? 1 : 0);
    }
    return makeUndef(env);
}

napi_value Mcpm47GetTelemetry(napi_env env, napi_callback_info) {
    auto data = KirinMetrics::json();
    napi_value out = nullptr;
    napi_create_string_utf8(env, data.c_str(), data.size(), &out);
    return out;
}

napi_value Mcpm47GetLastStats(napi_env env, napi_callback_info) {
    std::string s;
    if (g_mcpm) {
        std::lock_guard<std::mutex> lk(g_mcpm->statsMu);
        s = g_mcpm->lastStats;
    }
    napi_value out = nullptr;
    napi_create_string_utf8(env, s.c_str(), s.size(), &out);
    return out;
}
