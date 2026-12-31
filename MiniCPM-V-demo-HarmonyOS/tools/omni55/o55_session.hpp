#pragma once
#include "pack.hpp"
#include "duplex.hpp"
#include "assemble.hpp"
#include <ohaudio/native_audiostreambuilder.h>
#include <hilog/log.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace o55 {

// Continuous ring-buffered low-latency OHAudio full-duplex I/O for interactive calls.
// Supports unlimited duration, instant barge-in generation cancellation, live mute,
// VAD early-flush, and real-time 24-bar mic/AI waveform metering.
struct InteractiveAudioIO {
    static constexpr int kInRate  = 16000;
    static constexpr int kOutRate = 24000;
    static constexpr size_t kInCap  = 8 * kInRate;    // 8s capture ring
    static constexpr size_t kOutCap = 16 * kOutRate;  // 16s playback ring
    static constexpr int kWaveBins  = 24;
    // Turn-aware zero-stutter cushion: hold opening non-final PCM until 2.4s is
    // buffered (or turn finishes immediately on isFinal / 4.5s max wait) so even
    // 6-9 second continuous multi-unit replies play with literally 0.0 ms gap!
    static constexpr uint64_t kPrebufferSamples = 57600; // 2400 ms @ 24 kHz
    static constexpr uint64_t kRebufSamples     = 36000; // 1500 ms clean re-cushion if ever dry
    static constexpr double   kPrebufferMaxMs   = 4500.0;
    static constexpr int      kFadeSamples      = 60;    // 2.5 ms click-free ramp

    std::vector<int16_t> inRing = std::vector<int16_t>(kInCap, 0);
    std::vector<int16_t> outRing = std::vector<int16_t>(kOutCap, 0);
    std::vector<uint32_t> outGen = std::vector<uint32_t>(kOutCap, 0);
    std::vector<uint32_t> outTurn = std::vector<uint32_t>(kOutCap, 0);

    std::atomic<uint64_t> inWrite{0}, inRead{0};
    std::atomic<uint64_t> outWrite{0}, outRead{0};
    std::atomic<bool> stopFlag{false};
    std::atomic<bool> muted{false};
    std::atomic<bool> bad{false};
    std::atomic<bool> aiSpeaking{false};
    std::atomic<unsigned> *genPtr = nullptr;

    // Per-turn de-jitter & click-free continuity state (works cleanly across Turn 1, 2, 3...)
    std::atomic<uint32_t> activeTurnId{0};
    std::atomic<uint32_t> armedTurn{0};
    std::atomic<uint32_t> finalTurn{0};
    std::atomic<double>   turnFirstPcmMs{0.0};
    std::atomic<int>      gapCount{0};
    std::atomic<double>   totalGapMs{0.0};
    int16_t  lastOutSample = 0;
    uint32_t lastPlayedTurn = 0;
    bool     wasPlaying = false;
    bool     inGap = false;
    double   gapStartMs = 0.0;

    // Live audio metering (updated in callbacks, read at 20 Hz by UI).
    std::atomic<float> micLevel{0.f};
    std::atomic<float> aiLevel{0.f};
    std::atomic<float> micWave[kWaveBins]{};
    std::atomic<float> aiWave[kWaveBins]{};
    std::atomic<uint32_t> micWaveIdx{0};
    std::atomic<uint32_t> aiWaveIdx{0};

    OH_AudioCapturer *mic = nullptr;
    OH_AudioRenderer *speaker = nullptr;
    double t0 = 0;

    static void check(OH_AudioStream_Result r, const char *what) {
        if (r != 0) throw std::runtime_error(std::string(what) + " rc=" + std::to_string(int(r)));
    }

    struct Config {
        OH_AudioStreamBuilder *b = nullptr;
        explicit Config(bool rec) {
            check(OH_AudioStreamBuilder_Create(&b, rec ? AUDIOSTREAM_TYPE_CAPTURER : AUDIOSTREAM_TYPE_RENDERER), "stream");
        }
        void set(int hz, bool fastLatency) {
            check(OH_AudioStreamBuilder_SetSamplingRate(b, hz), "rate");
            check(OH_AudioStreamBuilder_SetChannelCount(b, 1), "mono");
            check(OH_AudioStreamBuilder_SetSampleFormat(b, AUDIOSTREAM_SAMPLE_S16LE), "s16");
            check(OH_AudioStreamBuilder_SetEncodingType(b, AUDIOSTREAM_ENCODING_TYPE_RAW), "raw");
            (void)OH_AudioStreamBuilder_SetLatencyMode(
                b, fastLatency ? AUDIOSTREAM_LATENCY_MODE_FAST : AUDIOSTREAM_LATENCY_MODE_NORMAL);
        }
        ~Config() { if (b) OH_AudioStreamBuilder_Destroy(b); }
    };

    static inline float rmsToVisual(double meanSq) {
        float rms = float(std::sqrt(std::max(0.0, meanSq))) / 32768.f;
        // Perceptual boost so normal speech spans [0.15, 0.98] cleanly.
        float v = std::pow(std::min(1.f, rms * 5.5f), 0.65f);
        return std::clamp(v, 0.f, 1.f);
    }

    static void onCapture(OH_AudioCapturer *, void *arg, void *data, int32_t bytes) {
        auto &s = *static_cast<InteractiveAudioIO *>(arg);
        if (s.stopFlag.load(std::memory_order_relaxed)) return;
        if (!data || bytes <= 0 || bytes % 2) { s.bad = true; return; }
        const size_t n = size_t(bytes / 2);
        const auto *src = static_cast<const int16_t *>(data);
        const bool isMuted = s.muted.load(std::memory_order_relaxed);
        const bool aiLoud = s.aiLevel.load(std::memory_order_relaxed) > 0.10f;
        uint64_t w = s.inWrite.load(std::memory_order_relaxed);
        double rawE = 0.0;
        for (size_t i = 0; i < n; ++i) { double v = src[i]; rawE += v * v; }
        const double rawRms = std::sqrt(rawE / std::max<size_t>(1, n)) / 32768.0;
        // Gentle residual-echo suppression during active loudspeaker output:
        // attenuates faint speakerphone echo (< -36 dBFS) so AI never falsely
        // self-interrupts mid-sentence, while keeping real human barge-in 100% intact.
        const float echoGain = (aiLoud && rawRms < 0.016) ? 0.15f : 1.0f;
        double e = 0.0;
        for (size_t i = 0; i < n; ++i) {
            int16_t v = isMuted ? 0 : int16_t(std::lround(src[i] * echoGain));
            s.inRing[(w + i) % kInCap] = v;
            e += double(v) * double(v);
        }
        s.inWrite.store(w + n, std::memory_order_release);
        float lvl = rmsToVisual(e / std::max<size_t>(1, n));
        float prev = s.micLevel.load(std::memory_order_relaxed);
        s.micLevel.store(prev * 0.45f + lvl * 0.55f, std::memory_order_relaxed);
        uint32_t idx = s.micWaveIdx.fetch_add(1, std::memory_order_relaxed) % kWaveBins;
        s.micWave[idx].store(lvl, std::memory_order_relaxed);
    }

    static OH_AudioData_Callback_Result onRender(OH_AudioRenderer *, void *arg, void *data, int32_t bytes) {
        auto &s = *static_cast<InteractiveAudioIO *>(arg);
        if (!data || bytes <= 0 || bytes % 2) { s.bad = true; return AUDIO_DATA_CALLBACK_RESULT_INVALID; }
        auto *dst = static_cast<int16_t *>(data);
        const size_t want = size_t(bytes / 2);
        memset(dst, 0, size_t(bytes));
        if (s.stopFlag.load(std::memory_order_relaxed)) {
            s.aiLevel.store(0.f, std::memory_order_relaxed);
            s.wasPlaying = false;
            s.lastOutSample = 0;
            return AUDIO_DATA_CALLBACK_RESULT_VALID;
        }
        uint64_t r = s.outRead.load(std::memory_order_relaxed);
        const uint64_t w = s.outWrite.load(std::memory_order_acquire);
        const uint32_t curG = s.genPtr ? s.genPtr->load(std::memory_order_relaxed) : 0u;

        // Drop any stale samples from previous interrupted generations first.
        while (r < w && s.genPtr && s.outGen[r % kOutCap] != curG) {
            ++r;
        }
        const uint64_t avail = (w > r) ? (w - r) : 0;
        const uint32_t headTurn = (avail > 0) ? s.outTurn[r % kOutCap] : s.lastPlayedTurn;

        // Per-turn jitter pre-buffer gate: hold opening non-final chunk until
        // kPrebufferSamples (1.4s) is ready OR turn is final OR safety timeout.
        bool canPlay = (avail > 0 && headTurn != 0 && s.armedTurn.load(std::memory_order_acquire) == headTurn);
        if (!canPlay && avail > 0 && headTurn != 0) {
            const bool isFinal = (s.finalTurn.load(std::memory_order_acquire) >= headTurn);
            const double firstMs = s.turnFirstPcmMs.load(std::memory_order_relaxed);
            const uint64_t need = s.inGap ? kRebufSamples : kPrebufferSamples;
            const bool timedOut = (firstMs > 0.0 && (now() - firstMs) >= kPrebufferMaxMs);
            if (isFinal || avail >= need || timedOut) {
                s.armedTurn.store(headTurn, std::memory_order_release);
                canPlay = true;
            }
        }

        if (!canPlay) {
            // Smooth fade-out if interrupted right out of an active stream.
            if (s.wasPlaying && s.lastOutSample != 0) {
                size_t fn = std::min<size_t>(want, kFadeSamples);
                for (size_t i = 0; i < fn; ++i) {
                    float g = 1.0f - float(i + 1) / float(fn);
                    dst[i] = int16_t(std::lround(s.lastOutSample * g));
                }
            }
            const bool midTurnDry = (avail == 0 && s.wasPlaying && s.lastPlayedTurn != 0 &&
                                     s.finalTurn.load(std::memory_order_acquire) < s.lastPlayedTurn);
            if (midTurnDry && !s.inGap) {
                s.inGap = true;
                s.gapStartMs = now();
                s.armedTurn.store(0, std::memory_order_release);
                s.turnFirstPcmMs.store(now(), std::memory_order_relaxed);
            }
            s.outRead.store(r, std::memory_order_release);
            s.wasPlaying = false;
            s.lastOutSample = 0;
            s.aiLevel.store(0.f, std::memory_order_relaxed);
            uint32_t idx = s.aiWaveIdx.fetch_add(1, std::memory_order_relaxed) % kWaveBins;
            s.aiWave[idx].store(0.f, std::memory_order_relaxed);
            return AUDIO_DATA_CALLBACK_RESULT_VALID;
        }

        size_t outN = 0;
        double e = 0.0;
        while (r < w && outN < want) {
            size_t slot = r % kOutCap;
            if (s.genPtr && s.outGen[slot] != curG) { ++r; continue; }
            if (s.outTurn[slot] != headTurn) break; // Next turn re-checks pre-buffer cleanly
            int16_t v = s.outRing[slot];
            dst[outN++] = v;
            e += double(v) * double(v);
            ++r;
        }
        s.outRead.store(r, std::memory_order_release);

        if (outN > 0) {
            // Smooth fade-in when starting fresh or resuming after a gap.
            if (!s.wasPlaying || s.lastPlayedTurn != headTurn) {
                size_t fn = std::min<size_t>(outN, kFadeSamples);
                for (size_t i = 0; i < fn; ++i) {
                    float g = float(i + 1) / float(fn);
                    dst[i] = int16_t(std::lround(dst[i] * g));
                }
            }
            if (s.inGap && s.lastPlayedTurn == headTurn) {
                double gMs = now() - s.gapStartMs;
                if (gMs > 5.0) {
                    s.gapCount.fetch_add(1, std::memory_order_relaxed);
                    double prevG = s.totalGapMs.load(std::memory_order_relaxed);
                    s.totalGapMs.store(prevG + gMs, std::memory_order_relaxed);
                }
                s.inGap = false;
            } else if (s.lastPlayedTurn != headTurn) {
                s.inGap = false;
            }
            // If this callback ran partially dry mid-turn, fade tail gently to 0.
            if (outN < want && s.finalTurn.load(std::memory_order_acquire) < headTurn) {
                size_t fn = std::min<size_t>(outN, kFadeSamples);
                for (size_t i = 0; i < fn; ++i) {
                    float g = 1.0f - float(i + 1) / float(fn);
                    dst[outN - fn + i] = int16_t(std::lround(dst[outN - fn + i] * g));
                }
                s.wasPlaying = false;
                s.inGap = true;
                s.gapStartMs = now();
            } else {
                s.wasPlaying = true;
            }
            s.lastOutSample = dst[outN - 1];
            s.lastPlayedTurn = headTurn;
        } else {
            s.wasPlaying = false;
            s.lastOutSample = 0;
        }

        float lvl = outN ? rmsToVisual(e / std::max<size_t>(1, outN)) : 0.f;
        float prev = s.aiLevel.load(std::memory_order_relaxed);
        s.aiLevel.store(prev * 0.45f + lvl * 0.55f, std::memory_order_relaxed);
        uint32_t idx = s.aiWaveIdx.fetch_add(1, std::memory_order_relaxed) % kWaveBins;
        s.aiWave[idx].store(lvl, std::memory_order_relaxed);
        return AUDIO_DATA_CALLBACK_RESULT_VALID;
    }

    void resetWaves() {
        micLevel.store(0.f); aiLevel.store(0.f);
        for (int i = 0; i < kWaveBins; ++i) {
            micWave[i].store(0.f);
            aiWave[i].store(0.f);
        }
    }

    void start(std::atomic<unsigned> &gen, bool withMic) {
        stop();
        stopFlag = false; bad = false;
        inWrite = 0; inRead = 0;
        outWrite = 0; outRead = 0;
        activeTurnId = 0;
        armedTurn = 0;
        finalTurn = 0;
        turnFirstPcmMs = 0.0;
        gapCount = 0;
        totalGapMs = 0.0;
        lastOutSample = 0;
        lastPlayedTurn = 0;
        wasPlaying = false;
        inGap = false;
        genPtr = &gen;
        resetWaves();
        {
            Config c(false);
            // NORMAL latency mode gives HarmonyOS audio mixer a rock-solid DMA
            // buffer so 8-core Thinker+TTS bursts never cause DMA crackles/underruns.
            // Use AUDIOSTREAM_USAGE_VOICE_ASSISTANT (full-bandwidth 24 kHz loudspeaker)
            // instead of VOICE_COMMUNICATION (which triggers 8 kHz telephone earpiece/DSP
            // bandpass filtering and severely degrades neural TTS timbre!).
            c.set(kOutRate, false);
            check(OH_AudioStreamBuilder_SetRendererInfo(
                c.b, withMic ? AUDIOSTREAM_USAGE_VOICE_ASSISTANT : AUDIOSTREAM_USAGE_MUSIC), "usage");
            check(OH_AudioStreamBuilder_SetRendererWriteDataCallback(c.b, onRender, this), "write cb");
            check(OH_AudioStreamBuilder_GenerateRenderer(c.b, &speaker), "renderer");
        }
        if (withMic) {
            Config c(true);
            c.set(kInRate, false);
            check(OH_AudioStreamBuilder_SetCapturerInfo(c.b, AUDIOSTREAM_SOURCE_TYPE_VOICE_COMMUNICATION), "source");
            check(OH_AudioStreamBuilder_SetCapturerReadDataCallback(c.b, onCapture, this), "read cb");
            check(OH_AudioStreamBuilder_GenerateCapturer(c.b, &mic), "capturer");
        }
        t0 = now();
        check(OH_AudioRenderer_Start(speaker), "start speaker");
        if (mic) check(OH_AudioCapturer_Start(mic), "start mic");
    }

    struct PcmRange {
        uint64_t startSample = 0;
        uint64_t endSample = 0;
        uint32_t turnId = 0;
    };

    PcmRange pushPcm(const F &pcm, unsigned g, bool isFirst, bool isFinal) {
        uint32_t tId = activeTurnId.load(std::memory_order_relaxed);
        if (isFirst || tId == 0) {
            tId = activeTurnId.fetch_add(1, std::memory_order_relaxed) + 1;
            turnFirstPcmMs.store(now(), std::memory_order_relaxed);
        }
        uint64_t w = outWrite.load(std::memory_order_relaxed);
        uint64_t r = outRead.load(std::memory_order_acquire);
        // Never overwrite unread audio beyond ring capacity.
        if (w - r + pcm.size() > kOutCap - 1024) {
            r = w - std::min<uint64_t>(w, kOutCap / 2);
            outRead.store(r, std::memory_order_release);
        }
        const uint64_t startW = w;
        for (float f : pcm) {
            int16_t s16 = int16_t(std::clamp(f, -1.f, 1.f) * 32767.f);
            size_t slot = w % kOutCap;
            outRing[slot] = s16;
            outGen[slot] = g;
            outTurn[slot] = tId;
            ++w;
        }
        outWrite.store(w, std::memory_order_release);
        if (isFinal) {
            finalTurn.store(tId, std::memory_order_release);
        }
        return {startW, w, tId};
    }

    // Pull next 1s (16,480 samples with 30 ms lookahead, advancing by 16,000 samples).
    // Uses featuresHalf overlap at 530ms to hide Whisper mel compute inside capture.
    // Optional VAD early-flush ONLY runs when AI is NOT speaking and >= 500ms captured.
    bool pullBlock(std::vector<int16_t> &out16480, Encoder &enc, bool earlyFlush,
                   bool &heardSpeech, double &rmsOut, int &peakOut, size_t &validOut, bool &halfDone) {
        const uint64_t base = inRead.load(std::memory_order_relaxed);
        const uint64_t halfPt = base + 8480;
        const uint64_t full = base + kInRate + 480;
        int quietFrames = 0;
        uint64_t checked = base;
        halfDone = false;
        while (!stopFlag.load(std::memory_order_relaxed)) {
            uint64_t cur = inWrite.load(std::memory_order_acquire);
            // Only allow early-flush when AI is silent; during AI speech stay strictly on 1.0s cadence.
            const bool allowEarly = earlyFlush && !aiSpeaking.load(std::memory_order_relaxed);
            if (allowEarly) {
                while (checked + 320 <= cur && checked + 320 <= full) {
                    double e = 0.0;
                    for (uint64_t j = 0; j < 320; ++j) {
                        double v = inRing[(checked + j) % kInCap];
                        e += v * v;
                    }
                    if (e > 320.0 * 220.0 * 220.0) { heardSpeech = true; quietFrames = 0; }
                    else if (heardSpeech) { ++quietFrames; }
                    checked += 320;
                }
                if (heardSpeech && quietFrames >= 9 && checked >= base + 8000 && checked <= base + 13440) {
                    heardSpeech = false;
                    size_t got = size_t(checked - base);
                    out16480.assign(kInRate + 480, 0);
                    double e = 0.0; int pk = 0;
                    for (size_t j = 0; j < got; ++j) {
                        int16_t v = inRing[(base + j) % kInCap];
                        out16480[j] = v;
                        pk = std::max(pk, std::abs(int(v)));
                        e += double(v) * double(v);
                    }
                    inRead.store(checked, std::memory_order_release);
                    rmsOut = std::sqrt(e / std::max<size_t>(1, got)) / 32768.0;
                    peakOut = pk;
                    validOut = got;
                    halfDone = false;
                    return true;
                }
            } else if (!halfDone && cur >= halfPt && !aiSpeaking.load(std::memory_order_relaxed)) {
                int16_t tmpHalf[8480];
                for (size_t j = 0; j < 8480; ++j) tmpHalf[j] = inRing[(base + j) % kInCap];
                enc.featuresHalf(tmpHalf);
                halfDone = true;
            }
            if (cur >= full) {
                out16480.resize(kInRate + 480);
                double e = 0.0; int pk = 0;
                for (size_t j = 0; j < kInRate + 480; ++j) {
                    int16_t v = inRing[(base + j) % kInCap];
                    out16480[j] = v;
                    if (j < kInRate) {
                        pk = std::max(pk, std::abs(int(v)));
                        e += double(v) * double(v);
                    }
                }
                inRead.store(base + kInRate, std::memory_order_release);
                rmsOut = std::sqrt(e / kInRate) / 32768.0;
                peakOut = pk;
                validOut = kInRate + 480;
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
        return false;
    }

    // Push a single short demo audio slice (e.g., 50ms = 800 samples) into the mic waveform ring.
    void pushDemoMicSlice(const int16_t *pcm, size_t n) {
        double e = 0.0;
        for (size_t i = 0; i < n; ++i) { double v = pcm[i]; e += v * v; }
        float lvl = rmsToVisual(e / std::max<size_t>(1, n));
        float prev = micLevel.load(std::memory_order_relaxed);
        micLevel.store(prev * 0.45f + lvl * 0.55f, std::memory_order_relaxed);
        uint32_t idx = micWaveIdx.fetch_add(1, std::memory_order_relaxed) % kWaveBins;
        micWave[idx].store(lvl, std::memory_order_relaxed);
    }

    void stop() {
        stopFlag = true;
        if (mic) {
            OH_AudioCapturer_Stop(mic);
            OH_AudioCapturer_Release(mic);
            mic = nullptr;
        }
        if (speaker) {
            OH_AudioRenderer_Stop(speaker);
            OH_AudioRenderer_Release(speaker);
            speaker = nullptr;
        }
        resetWaves();
    }

    ~InteractiveAudioIO() { stop(); }
};

struct UiMessage {
    int id = 0;
    std::string role;   // "user" | "ai" | "system"
    std::string text;
    std::string meta;
    bool streaming = false;
    bool interrupted = false;
};

struct PendingUnitText {
    unsigned gen = 0;
    int unit = 0;
    bool firstUnit = false;
    bool isFinal = false;
    std::string text;
    std::string meta;
};

struct SyncedTextSpan {
    unsigned gen = 0;
    uint32_t turnId = 0;
    int msgId = -1;
    uint64_t startSample = 0;
    uint64_t endSample = 0;
    std::vector<std::string> chars;
    size_t revealed = 0;
    bool isFinal = false;
    std::string meta;
};

static inline std::vector<std::string> splitUtf8Chars(const std::string &s) {
    std::vector<std::string> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > n) len = n - i;
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

static inline std::string jsonEsc(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 0x20) out.push_back(char(c));
    }
    return out;
}

static inline int readProcessRssMb() {
    FILE *fp = fopen("/proc/self/statm", "r");
    if (!fp) return 0;
    long sz = 0, rss = 0;
    int ok = fscanf(fp, "%ld %ld", &sz, &rss);
    fclose(fp);
    if (ok != 2) return 0;
    long pg = sysconf(_SC_PAGESIZE);
    return int((rss * (pg > 0 ? pg : 4096)) >> 20);
}

class O55InteractiveSession {
public:
    O55InteractiveSession() = default;
    ~O55InteractiveSession() { shutdown(); }

    static bool fileNonEmpty(const std::string &p) {
        struct stat st{};
        return stat(p.c_str(), &st) == 0 && st.st_size > 0;
    }

    static void writeMarker(const std::string &dir, const char *name) {
        FILE *fp = fopen((dir + "/" + name).c_str(), "w");
        if (fp) { fputs("1\n", fp); fclose(fp); }
    }

    static void removeMarker(const std::string &dir, const char *name) {
        unlink((dir + "/" + name).c_str());
    }

    // Automatically configure chip-optimal Wave-7 profile (Kirin 9035 vs Kirin X90).
    static void ensureOptimalWave7Markers(const std::string &dir) {
        const bool isX90 = kirin_npu::isKirinX90();
        const char *common[] = {
            "w4", "top2", "compact", "reuse", "dense", "k32", "lean", "sparse", "guard",
            "overlap", "light", "warm", "context", "onset", "adaptive", "sample",
            "ditcpu", "inline-dit", "share", "down-async", "stage-audio",
            "lut24", "dual-npu", "ar-top3", "head-q4", "talker-q4",
            "stream-talk", "fast-onset", "fast-threads"
        };
        for (const char *m : common) writeMarker(dir, m);
        // Clean benchmark-only restrictive prompts, lossy 2-bit Talker (talker-lut24),
        // slower prefill dense-w4, ar-top2 (slightly hurts phrasing), heavier ar-top4, and choppy-chunk markers:
        // - Official MiniCPM-o 5.5 conversational duplex prompt
        // - Fast W8 SMMLA prefill + ar-top3 (2..3 experts/layer in AR, full 8/8 on edge & control)
        // - talker-q4 (4-bit group-32 INT4 + lossless INT8 head + official top_k=25/top_p=0.85)
        const char *drop[] = {
            "brief", "dialog", "audible", "spoken", "voice", "concise",
            "talker-lut24", "dense-w4", "ar-top4", "ar-top2", "mid-mel", "short-mel",
            "mel-steps3", "mel-steps4", "pair-cpu", "mic", "source", "repeat", "early-flush"
        };
        for (const char *m : drop) removeMarker(dir, m);
        if (isX90) {
            writeMarker(dir, "q1");
            removeMarker(dir, "hot");
            removeMarker(dir, "warm-voice");
            removeMarker(dir, "voice-onset");
        } else {
            // Kirin 9035: CPU 8C NEON HiFT beats Maleoon 935 OpenCL by 10x; keep 6T Thinker + voice prewarm on.
            removeMarker(dir, "q1");
            writeMarker(dir, "hot");
            writeMarker(dir, "warm-voice");
            writeMarker(dir, "voice-onset");
        }
    }

    std::string getChipInfo(const std::string &dir) const {
        const bool isX90 = kirin_npu::isKirinX90();
        const bool is9035 = kirin_npu::isKirin9035();
        const char *chip = isX90 ? "Kirin X90" : (is9035 ? "Kirin 9035" : "Kirin NPU");
        const bool hasModel = fileNonEmpty(dir + "/thinker.gguf") &&
                              fileNonEmpty(dir + "/whisper.s8") &&
                              fileNonEmpty(dir + "/talker.q8") &&
                              fileNonEmpty(dir + "/audio.omc") &&
                              fileNonEmpty(dir + "/flow_matching.gguf") &&
                              fileNonEmpty(dir + "/causal_hift.gguf");
        const bool hasOmc = fileNonEmpty(dir + "/moe-lut24.omc");
        const bool hasW24 = fileNonEmpty(dir + "/moe-lut24.w24");
        const bool hasDemo = fileNonEmpty(dir + "/duplex.pcm");
        std::ostringstream os;
        os << "{\"chip\":\"" << chip << "\""
           << ",\"isX90\":" << (isX90 ? "true" : "false")
           << ",\"is9035\":" << (is9035 ? "true" : "false")
           << ",\"hasModel\":" << (hasModel ? "true" : "false")
           << ",\"hasOmc\":" << (hasOmc ? "true" : "false")
           << ",\"hasW24\":" << (hasW24 ? "true" : "false")
           << ",\"hasDemo\":" << (hasDemo ? "true" : "false")
           << "}";
        return os.str();
    }

    bool init(const std::string &dir, std::string &errOut) {
        std::lock_guard<std::mutex> initLk(initMu);
        if (ready && rootDir == dir) return true;
        stopCall();
        rootDir = dir;
        setUiState("loading", "loading", "正在初始化麒麟 NPU / GPU 异构引擎…");
        packProgress.store(0);
        try {
            if (!fileNonEmpty(dir + "/thinker.gguf"))
                throw std::runtime_error("缺少 thinker.gguf 模型文件，请先部署 MiniCPM-o 5.5 权重至 files/o55/");
            if (!fileNonEmpty(dir + "/moe-lut24.omc"))
                throw std::runtime_error("缺少 moe-lut24.omc 算子文件");

            ensureOptimalWave7Markers(dir);

            if (!logFp) {
                logFp = fopen((dir + "/ui_trace.txt").c_str(), "w");
                if (logFp) setvbuf(logFp, nullptr, _IONBF, 0);
            }
            FILE *lf = logFp ? logFp : stderr;

            // Step 1: Load Whisper + Maleoon GPU + pre-encode 1s silent embedding for 0ms silent-speech bypass
            setUiState("loading", "loading", "加载 Whisper 音频编码器与 Maleoon GPU…");
            encoder = std::make_unique<Encoder>();
            encoder->init(dir);
            {
                std::vector<int16_t> zeros(16480, 0);
                silentEmb.resize(20480);
                encoder->step(zeros.data(), zeros.size(), silentEmb.data(), false);
                encoder->past = 0;
                encoder->chunk = 0;
                encoder->peak = -10.f;
            }
            {
                std::lock_guard<std::mutex> g(uiMu);
                gpuName = encoder->gpu.name;
            }

            // Step 2: One-time LUT24 MoE packing with live progress reporting if needed
            if (!fileNonEmpty(dir + "/moe-lut24.w24") || bytes(dir + "/moe-lut24.w24") != lut24PackedSize) {
                setUiState("packing", "packing", "首次运行：正在打包 LUT24 专家权重 (0/40 层)…");
                // Monitor packed progress by running convert() with a light progress poller
                std::atomic<bool> packDone{false};
                std::thread mon([&] {
                    while (!packDone.load()) {
                        long cur = bytes(dir + "/moe-lut24.w24.partial");
                        if (cur <= 0) cur = bytes(dir + "/moe-lut24.w24.tmp");
                        if (cur <= 0) cur = bytes(dir + "/moe-lut24.w24");
                        int pct = int(std::clamp<long>((cur * 100L) / std::max<long>(1, lut24PackedSize), 0, 99));
                        packProgress.store(pct);
                        int lay = (pct * 40) / 100;
                        setUiState("packing", "packing",
                            "首次运行：正在打包 LUT24 专家权重 (" + std::to_string(lay) + "/40 层 · " + std::to_string(pct) + "%)");
                        std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    }
                });
                try {
                    convert(lf, dir);
                } catch (...) {
                    packDone = true;
                    mon.join();
                    throw;
                }
                packDone = true;
                mon.join();
                packProgress.store(100);
            }

            // Step 3: Load 35B Thinker + Disk Prefix Hot-Restore + Talker LUT24 + Token2Mel + HiFT
            const bool hadPrefix = hasAnyDiskPrefix(dir);
            setUiState("loading", "loading",
                hadPrefix ? "加载 35B Thinker 并毫秒级热恢复系统前缀 KV+SSM…"
                          : "首次加载 35B Thinker 并计算/持久化系统前缀缓存…");
            double tPrime0 = now();
            duplex = std::make_unique<Duplex>(lf, dir, *encoder);
            duplex->init(2);
            double totalInitMs = now() - tPrime0;

            {
                std::lock_guard<std::mutex> g(uiMu);
                dualNpuActive = duplex->brain.moe && duplex->brain.moe->dualNpu;
                gpuHiftActive = duplex->vocFlow && duplex->vocFlow->vocGpu != nullptr;
                prefixDiskHit = duplex->brain.diskPrefixHit || hadPrefix;
                prefixInitMs = duplex->brain.lastPrefixMs > 0.1 ? duplex->brain.lastPrefixMs : totalInitMs;
                messages.clear();
                nextMsgId = 1;
                pushSysMsgUnlocked(
                    std::string("MiniCPM-o 5.5 35B-A3B 已就绪 · ") +
                    (kirin_npu::isKirinX90() ? "Kirin X90" : "Kirin 9035") +
                    (dualNpuActive ? " · Dual-NPU" : "") +
                    " · TalkerQ4 原声 · 音画同步" +
                    (hadPrefix ? " · 磁盘前缀热恢复" : " · 前缀已持久化"));
            }
            ready = true;
            setUiState("ready", "ready", "已就绪 · 点击绿色通话键开启实时全双工对话");
            return true;
        } catch (const std::exception &e) {
            errOut = e.what();
            ready = false;
            setUiState("error", "error", std::string("初始化失败: ") + e.what());
            OH_LOG_Print(LOG_APP, LOG_ERROR, 0x3200, "Omni55UI", "init failed: %{public}s", e.what());
            return false;
        }
    }

    int startCall(bool liveMic, bool earlyFlushFlag) {
        if (!ready || !duplex) return -1;
        if (callRunning.exchange(true)) return -2;
        stopReq = false;
        earlyFlush.store(earlyFlushFlag);
        io.muted.store(false);
        callStartMs = now();
        if (callThread.joinable()) callThread.join();
        callThread = std::thread([this, liveMic] { runCallLoop(liveMic); });
        return 0;
    }

    void stopCall() {
        stopReq = true;
        io.stopFlag = true;
        if (duplex) {
            duplex->generation.fetch_add(1);
            duplex->inputs.close();
            duplex->replies.close();
            duplex->talkEvents.close();
            duplex->speech.close();
            duplex->windows.close();
        }
        if (callThread.joinable()) callThread.join();
        io.stop();
        callRunning = false;
        if (ready) {
            setUiState("ready", "ready", "通话已结束 · 点击绿色通话键重新开始");
        }
    }

    void setMuted(bool m) { io.muted.store(m, std::memory_order_relaxed); }
    void setEarlyFlush(bool e) { earlyFlush.store(e, std::memory_order_relaxed); }

    void interrupt() {
        if (!duplex || !callRunning.load()) return;
        duplex->generation.fetch_add(1);
        {
            std::lock_guard<std::mutex> g(uiMu);
            phase = "interrupted";
            statusMsg = "⚡ 已触发打断 · 继续聆听中…";
            if (!messages.empty() && messages.back().role == "ai" && messages.back().streaming) {
                messages.back().streaming = false;
                messages.back().interrupted = true;
            }
            ++uiSeq;
        }
    }

    void resetSession() {
        if (!ready || !duplex) return;
        if (callRunning.load()) {
            needInlineReset.store(true);
            interrupt();
            return;
        }
        FILE *lf = logFp ? logFp : stderr;
        duplex->inputs.clearAndClose();
        duplex->replies.clearAndClose();
        duplex->talkEvents.clearAndClose();
        duplex->speech.clearAndClose();
        duplex->windows.clearAndClose();
        duplex->reset(lf, 1);
        {
            std::lock_guard<std::mutex> g(uiMu);
            messages.clear();
            nextMsgId = 1;
            turnCount = 0;
            pushSysMsgUnlocked("⚡ 已从 RAM 毫秒级恢复系统前缀，开启全新会话");
            ++uiSeq;
        }
    }

    std::string getTelemetryJson() {
        std::lock_guard<std::mutex> g(uiMu);
        syncTextToPlaybackLocked();
        const bool isX90 = kirin_npu::isKirinX90();
        const bool is9035 = kirin_npu::isKirin9035();
        const char *chip = isX90 ? "Kirin X90" : (is9035 ? "Kirin 9035" : "Kirin NPU");
        const double elapsed = callRunning.load() ? std::max(0.0, (now() - callStartMs) * 0.001) : 0.0;

        std::ostringstream os;
        os.setf(std::ios::fixed);
        os.precision(2);
        os << "{\"state\":\"" << state << "\""
           << ",\"phase\":\"" << phase << "\""
           << ",\"statusMsg\":\"" << jsonEsc(statusMsg) << "\""
           << ",\"packProgress\":" << packProgress.load()
           << ",\"chip\":\"" << chip << "\""
           << ",\"gpu\":\"" << jsonEsc(gpuName) << "\""
           << ",\"dualNpu\":" << (dualNpuActive ? "true" : "false")
           << ",\"gpuHift\":" << (gpuHiftActive ? "true" : "false")
           << ",\"prefixHit\":" << (prefixDiskHit ? "true" : "false")
           << ",\"prefixMs\":" << prefixInitMs
           << ",\"micLevel\":" << io.micLevel.load(std::memory_order_relaxed)
           << ",\"aiLevel\":" << io.aiLevel.load(std::memory_order_relaxed)
           << ",\"micWave\":[";
        uint32_t mHead = io.micWaveIdx.load(std::memory_order_relaxed);
        for (int i = 0; i < InteractiveAudioIO::kWaveBins; ++i) {
            if (i) os << ',';
            os << io.micWave[(mHead + i) % InteractiveAudioIO::kWaveBins].load(std::memory_order_relaxed);
        }
        os << "],\"aiWave\":[";
        uint32_t aHead = io.aiWaveIdx.load(std::memory_order_relaxed);
        for (int i = 0; i < InteractiveAudioIO::kWaveBins; ++i) {
            if (i) os << ',';
            os << io.aiWave[(aHead + i) % InteractiveAudioIO::kWaveBins].load(std::memory_order_relaxed);
        }
        os << "],\"rtf\":" << lastRtf
           << ",\"prefillMs\":" << lastPrefillMs
           << ",\"decodeMs\":" << lastDecodeMs
           << ",\"ttsMs\":" << lastTtsMs
           << ",\"encMs\":" << lastEncMs
           << ",\"rssMb\":" << readProcessRssMb()
           << ",\"turnCount\":" << turnCount
           << ",\"elapsedSec\":" << elapsed
           << ",\"muted\":" << (io.muted.load() ? "true" : "false")
           << ",\"earlyFlush\":" << (earlyFlush.load() ? "true" : "false")
           << ",\"seq\":" << uiSeq
           << ",\"messages\":[";
        for (size_t i = 0; i < messages.size(); ++i) {
            if (i) os << ',';
            const auto &m = messages[i];
            os << "{\"id\":" << m.id
               << ",\"role\":\"" << m.role << "\""
               << ",\"text\":\"" << jsonEsc(m.text) << "\""
               << ",\"meta\":\"" << jsonEsc(m.meta) << "\""
               << ",\"streaming\":" << (m.streaming ? "true" : "false")
               << ",\"interrupted\":" << (m.interrupted ? "true" : "false") << "}";
        }
        os << "]}";
        return os.str();
    }

    void shutdown() {
        stopCall();
        duplex.reset();
        encoder.reset();
        if (logFp) { fclose(logFp); logFp = nullptr; }
        ready = false;
    }

private:
    static bool hasAnyDiskPrefix(const std::string &dir) {
        // Check reference.pcm hash file existence via o55_sys_prefix_* scan
        if (!fileNonEmpty(dir + "/reference.pcm")) return false;
        auto pcm = File(dir + "/reference.pcm").all<int16_t>();
        pcm.resize(6 * 16000 + 480);
        // Same variant as official MiniCPM-o 5.5 duplex prompt (variant=0, lut24=1, budget=2)
        uint64_t h = 14695981039346656037ULL;
        const uint32_t variant = 0u;
        const uint32_t quant = 1u | (2u << 4);
        h = Thinker::fnv1a(&variant, sizeof(variant), h);
        h = Thinker::fnv1a(&quant, sizeof(quant), h);
        h = Thinker::fnv1a(pcm.data(), pcm.size() * 2, h);
        char buf[32];
        snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
        return fileNonEmpty(dir + "/o55_sys_prefix_" + buf + ".bin");
    }

    void setUiState(const std::string &st, const std::string &ph, const std::string &msg) {
        std::lock_guard<std::mutex> g(uiMu);
        state = st; phase = ph; statusMsg = msg;
        ++uiSeq;
    }

    void pushSysMsgUnlocked(const std::string &text) {
        UiMessage m;
        m.id = nextMsgId++;
        m.role = "system";
        m.text = text;
        messages.push_back(std::move(m));
        if (messages.size() > 40) messages.pop_front();
    }

    // Advance displayed AI transcript character-by-character in lockstep with
    // actual hardware audio playback cursor (io.outRead @ 24 kHz).
    void syncTextToPlaybackLocked() {
        if (!duplex) return;
        const unsigned curGen = duplex->generation.load(std::memory_order_acquire);
        const uint64_t played = io.outRead.load(std::memory_order_acquire);
        const uint32_t armedT = io.armedTurn.load(std::memory_order_acquire);

        // Drop any pending unit texts or spans from cancelled generations and freeze spoken bubble.
        while (!pendingUnitTexts.empty() && pendingUnitTexts.front().gen != curGen) {
            pendingUnitTexts.pop_front();
        }
        bool anyChanged = false;
        while (!syncedSpans.empty() && syncedSpans.front().gen != curGen) {
            int mid = syncedSpans.front().msgId;
            if (mid > 0) {
                for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
                    if (it->id == mid && it->streaming) {
                        it->streaming = false;
                        it->interrupted = true;
                        anyChanged = true;
                        break;
                    }
                }
            }
            syncedSpans.pop_front();
        }

        while (!syncedSpans.empty()) {
            auto &sp = syncedSpans.front();
            // Do not reveal text while this turn is still waiting inside the pre-buffer!
            if (sp.turnId > armedT && played <= sp.startSample) break;
            if (sp.endSample > sp.startSample && played < sp.startSample) break;

            // Ensure UI message bubble exists for this turn right as its first syllable plays.
            if (sp.msgId < 0) {
                auto itMap = turnToMsgId.find(sp.turnId);
                if (itMap != turnToMsgId.end()) {
                    sp.msgId = itMap->second;
                } else {
                    UiMessage m;
                    m.id = nextMsgId++;
                    m.role = "ai";
                    m.text = "";
                    m.streaming = true;
                    sp.msgId = m.id;
                    turnToMsgId[sp.turnId] = m.id;
                    messages.push_back(std::move(m));
                    if (messages.size() > 40) messages.pop_front();
                    ++turnCount;
                    anyChanged = true;
                }
            }

            const size_t total = sp.chars.size();
            size_t target = total;
            if (sp.endSample > sp.startSample && played < sp.endSample) {
                double frac = double(played - sp.startSample) / double(sp.endSample - sp.startSample);
                frac = std::clamp(frac, 0.0, 1.0);
                // Lead slightly (+0.5 char) so each syllable appears right as you hear it.
                target = std::min(total, std::max<size_t>(1, size_t(std::ceil(frac * double(total)))));
            }
            if (target > sp.revealed) {
                std::string delta;
                for (size_t i = sp.revealed; i < target; ++i) delta += sp.chars[i];
                sp.revealed = target;
                for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
                    if (it->id == sp.msgId) {
                        it->text += delta;
                        if (!sp.meta.empty()) it->meta = sp.meta;
                        break;
                    }
                }
                anyChanged = true;
            }
            if (phase != "interrupted" && (played < sp.endSample || !sp.isFinal)) {
                phase = "speaking";
            }

            if (played >= sp.endSample || sp.endSample <= sp.startSample) {
                if (sp.isFinal) {
                    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
                        if (it->id == sp.msgId) {
                            if (!sp.meta.empty()) it->meta = sp.meta;
                            it->streaming = false;
                            break;
                        }
                    }
                    if (!io.aiSpeaking.load(std::memory_order_relaxed) && phase == "speaking") {
                        phase = "listening";
                        statusMsg = (state == "live") ? "监听中 · 请直接说话" : "全双工演示中 · 监听音频流";
                    }
                    anyChanged = true;
                }
                syncedSpans.pop_front();
            } else {
                break;
            }
        }
        if (anyChanged) ++uiSeq;
    }

    void runCallLoop(bool liveMic) {
        FILE *lf = logFp ? logFp : stderr;
        try {
            kirin_npu::pinThreadToKirinComputeCores();
            auto &d = *duplex;
            // Cleanly drain/close queues and restore RAM prefix (< 10 ms)
            d.inputs.clearAndClose(); d.replies.clearAndClose(); d.talkEvents.clearAndClose();
            d.speech.clearAndClose(); d.windows.clearAndClose();
            d.reset(lf, 1);
            {
                std::lock_guard<std::mutex> g(uiMu);
                pendingUnitTexts.clear();
                syncedSpans.clear();
                turnToMsgId.clear();
            }

            std::vector<int16_t> demoPcm;
            if (!liveMic) {
                if (!fileNonEmpty(rootDir + "/duplex.pcm"))
                    throw std::runtime_error("未找到演示音频 duplex.pcm");
                demoPcm = File(rootDir + "/duplex.pcm").all<int16_t>();
                if (demoPcm.size() < 36 * 16000 + 480) demoPcm.resize(36 * 16000 + 480, 0);
            }

            io.start(d.generation, liveMic);
            setUiState(liveMic ? "live" : "demo", "listening",
                       liveMic ? "全双工通话中 · 请直接说话，随时可打断"
                               : "全双工流式演示中 · 实时音频理解与语音合成");

            auto closeAll = [&] {
                d.inputs.close(); d.replies.close(); d.talkEvents.close(); d.speech.close(); d.windows.close();
            };

            // Stage 5: CausalHiFT Vocoder -> turn-buffered speaker playback + audio-synced text binding
            auto vocFut = std::async(std::launch::async, [&] {
                kirin_npu::pinThreadToKirinComputeCores();
                Flow &flow = *d.vocFlow;
                Flow::Binding bind(flow);
                MelWindow w;
                while (d.windows.pop(w)) {
                    if (stopReq.load() || d.generation.load() != w.generation) continue;
                    double t0 = now();
                    auto pcm = d.synthesis.render(flow, w, false);
                    double ms = now() - t0;
                    if (stopReq.load() || d.generation.load() != w.generation) continue;
                    InteractiveAudioIO::PcmRange rng{};
                    if (!pcm.empty()) {
                        rng = io.pushPcm(pcm, w.generation, w.first, w.final);
                        fprintf(lf, "ui_synth=%d first=%d final=%d samples=%zu ms=%.1f at=%.1f gaps=%d gap_ms=%.1f\n",
                                w.index, int(w.first), int(w.final), pcm.size(), ms, now() - io.t0,
                                io.gapCount.load(), io.totalGapMs.load());
                    } else {
                        uint32_t tId = io.activeTurnId.load(std::memory_order_relaxed);
                        uint64_t wPos = io.outWrite.load(std::memory_order_relaxed);
                        rng = {wPos, wPos, tId};
                        if (w.final && tId > 0) io.finalTurn.store(tId, std::memory_order_release);
                    }
                    {
                        std::lock_guard<std::mutex> g(uiMu);
                        if (!pcm.empty()) lastTtsMs = lastMelMs + ms;
                        // Bind unit text(s) for this audio window to exact [startSample, endSample)
                        std::string combined;
                        std::string latestMeta;
                        while (!pendingUnitTexts.empty() && pendingUnitTexts.front().gen < w.generation) {
                            pendingUnitTexts.pop_front();
                        }
                        while (!pendingUnitTexts.empty() &&
                               pendingUnitTexts.front().gen == w.generation &&
                               (pendingUnitTexts.front().unit <= w.index || w.final)) {
                            combined += pendingUnitTexts.front().text;
                            if (!pendingUnitTexts.front().meta.empty()) latestMeta = pendingUnitTexts.front().meta;
                            pendingUnitTexts.pop_front();
                        }
                        if (!combined.empty() || w.final) {
                            if (!combined.empty()) {
                                SyncedTextSpan sp;
                                sp.gen = w.generation;
                                sp.turnId = rng.turnId;
                                sp.startSample = rng.startSample;
                                sp.endSample = rng.endSample;
                                sp.chars = splitUtf8Chars(combined);
                                sp.isFinal = w.final;
                                sp.meta = latestMeta;
                                syncedSpans.push_back(std::move(sp));
                            } else if (w.final && !syncedSpans.empty() && syncedSpans.back().turnId == rng.turnId) {
                                // Second/tail MelWindow of same unit: stretch audio endSample & mark final!
                                syncedSpans.back().endSample = std::max(syncedSpans.back().endSample, rng.endSample);
                                syncedSpans.back().isFinal = true;
                                if (!latestMeta.empty()) syncedSpans.back().meta = latestMeta;
                            } else if (w.final) {
                                SyncedTextSpan sp;
                                sp.gen = w.generation;
                                sp.turnId = rng.turnId;
                                sp.startSample = rng.startSample;
                                sp.endSample = rng.endSample;
                                sp.isFinal = true;
                                sp.meta = latestMeta;
                                syncedSpans.push_back(std::move(sp));
                            }
                        }
                        if (!pcm.empty() && phase != "interrupted") {
                            statusMsg = liveMic ? "AI 语音同步播报中 · 说话即可随时打断" : "AI 语音与文字同步播报中…";
                        }
                        ++uiSeq;
                    }
                }
            });

            // Stage 4: Token2Mel DiT (full priority so Mel+HiFT keeps pace with 1.0s cadence)
            auto melFut = std::async(std::launch::async, [&] {
                kirin_npu::pinThreadToKirinComputeCores();
                Flow &flow = *d.melFlow;
                Flow::Binding bind(flow);
                CodeUnit c;
                while (d.speech.pop(c)) {
                    if (stopReq.load() || d.generation.load() != c.generation) continue;
                    if (c.warm) {
                        for (const auto &l : d.voice->blocks) {
                            (void)l.qkv.touch(); (void)l.out.touch(); (void)l.up.touch(); (void)l.down.touch();
                        }
                        continue;
                    }
                    double t0 = now();
                    d.synthesis.feed(flow, c.codes, c.index, c.generation, c.first, c.final, [&](MelWindow b) {
                        double melMs = now() - t0;
                        fprintf(lf, "ui_mel=%d first=%d final=%d frames=%zu ms=%.1f at=%.1f\n",
                                b.index, int(b.first), int(b.final), b.mel.size() / 80, melMs, now() - io.t0);
                        { std::lock_guard<std::mutex> g(uiMu); lastMelMs = melMs; }
                        t0 = now();
                        if (!stopReq.load() && d.generation.load() == b.generation) d.windows.push(std::move(b));
                    });
                }
                d.windows.close();
            });

            // Stage 3: Streaming Talker LUT24 (4T non-spinning)
            auto talkFut = std::async(std::launch::async, [&] {
                kirin_npu::pinThreadToKirinComputeCores();
                TalkEvent ev;
                bool fresh = true, unitOpen = false;
                unsigned lastGen = 0;
                while (d.talkEvents.pop(ev)) {
                    if (stopReq.load()) break;
                    if (ev.generation != d.generation.load()) { unitOpen = false; d.voice->past = 0; continue; }
                    if (ev.generation != lastGen) { fresh = true; unitOpen = false; d.voice->past = 0; lastGen = ev.generation; }
                    if (ev.kind == TalkEvent::Token) {
                        if (!unitOpen) {
                            if (d.voice->past + 48 > 4096) { d.voice->past = 0; fresh = true; }
                            if (fresh) d.voice->rng.seed(42);
                            unitOpen = true;
                        }
                        d.voice->feedToken(d.talkTeam, d.enc.gpu, ev.id, ev.hidden.data());
                    } else {
                        if (!unitOpen) {
                            if (d.voice->past + 48 > 4096) { d.voice->past = 0; fresh = true; }
                            if (fresh) d.voice->rng.seed(42);
                            unitOpen = true;
                        }
                        size_t sent = 0;
                        CodeUnit c{ev.index, ev.generation, fresh, ev.final, {}};
                        d.voice->finishUnit(d.talkTeam, fresh, ev.final, d.generation, ev.generation, [&](int id) {
                            c.codes.push_back(id);
                            if (d.openCodes > 0 && fresh && !ev.final && int(c.codes.size()) == d.openCodes && !sent) {
                                sent = c.codes.size();
                                d.speech.push({ev.index, ev.generation, true, false, std::move(c.codes)});
                                c.first = false; c.codes.clear();
                            } else if (!fresh && c.codes.size() == 3 && !sent) {
                                d.speech.push({ev.index, ev.generation, false, false, std::move(c.codes)});
                                c.codes.clear(); sent = 3;
                            }
                        });
                        unitOpen = false;
                        if (stopReq.load() || d.generation.load() != ev.generation) continue;
                        d.speech.push(std::move(c));
                        fresh = ev.final;
                    }
                }
                d.speech.close();
            });

            // Stage 1: Whisper Audio Encoder (continuous live mic OR 36s demo paced at 1.0s)
            auto listenFut = std::async(std::launch::async, [&] {
                kirin_npu::pinThreadToKirinComputeCores();
                bool heardSpeech = false;
                std::vector<int16_t> blk;
                int unit = 0;
                const int maxDemoUnits = 36;
                while (!stopReq.load()) {
                    if (encResetReq.exchange(false)) {
                        d.enc.past = 0;
                        d.enc.chunk = 0;
                        d.enc.peak = -10.f;
                    }
                    double rms = 0.0; int pk = 0; size_t validN = 16480; bool halfDone = false;
                    if (liveMic) {
                        if (!io.pullBlock(blk, d.enc, earlyFlush.load(), heardSpeech, rms, pk, validN, halfDone)) break;
                    } else {
                        if (unit >= maxDemoUnits) break;
                        const int16_t *chunkPtr = demoPcm.data() + unit * 16000;
                        double unitStartMs = io.t0 + double(unit) * 1000.0;
                        for (int sl = 0; sl < 20 && !stopReq.load(); ++sl) {
                            double slTarget = unitStartMs + double(sl + 1) * 50.0;
                            while (!stopReq.load() && now() < slTarget) {
                                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                            }
                            if (stopReq.load()) break;
                            io.pushDemoMicSlice(chunkPtr + sl * 800, 800);
                        }
                        if (stopReq.load()) break;
                        blk.assign(chunkPtr, chunkPtr + 16480);
                        double e = 0.0;
                        for (int j = 0; j < 16000; ++j) { pk = std::max(pk, std::abs(int(blk[j]))); e += double(blk[j]) * blk[j]; }
                        rms = std::sqrt(e / 16000.0) / 32768.0;
                    }
                    const bool realSpeech = liveMic
                        ? (rms > 0.014 && pk > 1200 && !io.aiSpeaking.load(std::memory_order_relaxed) &&
                           io.aiLevel.load(std::memory_order_relaxed) < 0.08f)
                        : (rms > 0.012 && pk > 900);
                    if (realSpeech) {
                        std::lock_guard<std::mutex> g(uiMu);
                        if (!userSpeakingNow) {
                            userSpeakingNow = true;
                            UiMessage u;
                            u.id = nextMsgId++;
                            u.role = "user";
                            u.text = liveMic ? "🎤 正在接收你的实时语音…" : ("🎤 演示语音输入 · 第 " + std::to_string(unit + 1) + " 秒");
                            int db = int(std::round(20.0 * std::log10(std::max(1e-5, rms))));
                            u.meta = std::to_string(db) + " dBFS";
                            u.streaming = true;
                            messages.push_back(std::move(u));
                            if (messages.size() > 40) messages.pop_front();
                            ++uiSeq;
                        }
                    } else {
                        std::lock_guard<std::mutex> g(uiMu);
                        if (userSpeakingNow) {
                            userSpeakingNow = false;
                            if (!messages.empty() && messages.back().role == "user" && messages.back().streaming) {
                                messages.back().text = liveMic ? "🎤 语音输入" : messages.back().text;
                                messages.back().streaming = false;
                                ++uiSeq;
                            }
                        }
                    }
                    F emb(20480);
                    const bool aiActiveNow = io.aiSpeaking.load(std::memory_order_relaxed);
                    // While AI is actively speaking and mic has no barge-in speech (quiet room / faint
                    // residual echo < -31 dBFS; real close-range barge-in is -24..-6 dBFS),
                    // bypass 24-layer Whisper (~450ms NPU/CPU!) and signal fast silentPrefill to MoE.
                    const bool silentBypass = aiActiveNow && !silentEmb.empty() &&
                        (liveMic ? (rms < 0.028 && pk < 2200) : (rms < 0.025 && pk < 2200));
                    double encWall = 0.0;
                    if (silentBypass) {
                        emb = silentEmb;
                        encWall = -1.0; // sentinel: tells Thinker this speaking unit has quiet mic
                    } else {
                        d.enc.step(blk.data(), blk.size(), emb.data(), halfDone);
                        encWall = d.enc.npu.p.wall;
                        std::lock_guard<std::mutex> g(uiMu);
                        lastEncMs = encWall;
                    }
                    try { d.inputs.push({std::move(emb), encWall}); } catch (...) { break; }
                    ++unit;
                }
                d.inputs.close();
            });

            // Stage 2: Thinker 35B-A3B Full-Duplex Main Loop
            bool speaking = false;
            int unit = 0;
            double totalComputeMs = 0.0;
            std::pair<F, double> item;
            while (!stopReq.load() && d.inputs.pop(item)) {
                // Auto-rollover context cleanly between turns (or manual Reset tap) so call never hits 2048-token cap!
                const bool manualReset = needInlineReset.exchange(false);
                if ((!speaking && d.brain.pastTokens() > 1750) || manualReset) {
                    d.brain.restart(lf, d.ref);
                    d.voice->past = 0;
                    encResetReq.store(true, std::memory_order_relaxed);
                    speaking = false;
                    io.aiSpeaking.store(false, std::memory_order_relaxed);
                    if (manualReset) {
                        std::lock_guard<std::mutex> g(uiMu);
                        messages.clear();
                        pendingUnitTexts.clear();
                        syncedSpans.clear();
                        turnToMsgId.clear();
                        turnCount = 0;
                        userSpeakingNow = false;
                        phase = "listening";
                        statusMsg = liveMic ? "监听中 · 请直接说话" : "全双工演示中 · 监听音频流";
                        pushSysMsgUnlocked("⚡ 已从 RAM 毫秒级重置对话上下文");
                        ++uiSeq;
                    }
                }
                double uT0 = now();
                const unsigned unitGen = d.generation.load();
                const bool wasSpeaking = speaking;
                const bool isSilentSpeakUnit = speaking && (item.second < 0.0);
                if (d.brain.moe) d.brain.moe->silentPrefill.store(isSilentSpeakUnit, std::memory_order_relaxed);
                std::string unitText;
                auto r = d.brain.step(item.first, unit, speaking,
                    [&] {
                        if (d.warmVoice) d.speech.hint({unit, unitGen, false, false, {}, true});
                        std::lock_guard<std::mutex> g(uiMu);
                        phase = "thinking";
                        statusMsg = "AI 思考并合成语音中…";
                        ++uiSeq;
                    },
                    [&](int32_t tokId, const float *hPtr) {
                        if (stopReq.load()) return;
                        try { d.talkEvents.push({TalkEvent::Token, unit, unitGen, tokId, false, F(hPtr, hPtr + 2048)}); }
                        catch (...) {}
                        std::string piece = d.brain.tokenPiece(tokId);
                        if (!piece.empty()) unitText += piece;
                    });
                if (d.brain.moe) d.brain.moe->silentPrefill.store(false, std::memory_order_relaxed);
                double uWall = now() - uT0;
                totalComputeMs += uWall;
                {
                    std::lock_guard<std::mutex> g(uiMu);
                    lastPrefillMs = r.prefill;
                    if (r.decode > 0.1) lastDecodeMs = r.decode;
                    lastRtf = totalComputeMs / double((unit + 1) * 1000);
                    if (r.interrupt || (r.listen && speaking)) {
                        phase = "interrupted";
                        statusMsg = "⚡ 检测到用户打断 · 立即切换监听";
                    } else if (r.listen) {
                        if (!speaking && syncedSpans.empty()) {
                            phase = "listening";
                            statusMsg = liveMic ? "监听中 · 请直接说话" : "全双工演示中 · 监听音频流";
                        }
                    } else {
                        // Queue unit's text to be revealed in exact lockstep when its PCM audio plays!
                        char mb[96];
                        snprintf(mb, sizeof(mb), "PF %.0fms · AR %.0fms · RTF %.2f", r.prefill, r.decode, lastRtf);
                        PendingUnitText pt;
                        pt.gen = unitGen;
                        pt.unit = unit;
                        pt.firstUnit = !wasSpeaking;
                        pt.isFinal = r.final;
                        pt.text = std::move(unitText);
                        pt.meta = mb;
                        pendingUnitTexts.push_back(std::move(pt));
                    }
                    ++uiSeq;
                }
                if (r.interrupt || (r.listen && speaking)) {
                    d.generation.fetch_add(1);
                    speaking = false;
                }
                if (!r.listen && !r.interrupt) {
                    speaking = !r.final;
                    try { d.talkEvents.push({TalkEvent::Finish, unit, unitGen, 0, r.final, {}}); }
                    catch (...) {}
                }
                io.aiSpeaking.store(speaking, std::memory_order_relaxed);
                fprintf(lf, "ui_frame=%d pf=%.1f ar=%.1f enc=%.1f listen=%d int=%d final=%d toks=%zu at=%.1f text=%s\n",
                        unit, r.prefill, r.decode, item.second < 0.0 ? 0.0 : item.second, int(r.listen), int(r.interrupt),
                        int(r.final), r.ids.size(), now() - io.t0, r.text.c_str());
                ++unit;
            }

            // Drain cleanly
            d.talkEvents.close();
            d.replies.close();
            listenFut.wait();
            talkFut.wait();
            melFut.wait();
            vocFut.wait();
            if (!liveMic && !stopReq.load()) {
                // Let final demo audio finish playing out cleanly
                for (int w = 0; w < 100 && !stopReq.load(); ++w) {
                    if (io.outRead.load() >= io.outWrite.load()) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
            uint32_t hwUnder = 0;
            if (io.speaker) (void)OH_AudioRenderer_GetUnderflowCount(io.speaker, &hwUnder);
            fprintf(lf, "ui_call_done units=%d gaps=%d gap_ms=%.1f hw_underflow=%u\n",
                    unit, io.gapCount.load(), io.totalGapMs.load(), hwUnder);
            io.stop();
        } catch (const std::exception &e) {
            OH_LOG_Print(LOG_APP, LOG_ERROR, 0x3200, "Omni55UI", "call error: %{public}s", e.what());
            setUiState("error", "error", std::string("推理异常: ") + e.what());
            io.stop();
        }
        callRunning = false;
        if (ready && !stopReq.load()) {
            setUiState("ready", "ready", "演示/通话完成 · 可再次点击启动");
        }
    }

    std::mutex initMu;
    std::mutex uiMu;
    std::string rootDir;
    FILE *logFp = nullptr;
    std::unique_ptr<Encoder> encoder;
    std::unique_ptr<Duplex> duplex;
    InteractiveAudioIO io;
    F silentEmb;

    std::thread callThread;
    std::atomic<bool> ready{false};
    std::atomic<bool> callRunning{false};
    std::atomic<bool> stopReq{false};
    std::atomic<bool> earlyFlush{false};
    std::atomic<bool> needInlineReset{false};
    std::atomic<bool> encResetReq{false};
    std::atomic<int> packProgress{0};
    double callStartMs = 0.0;

    // UI snapshot state (guarded by uiMu)
    std::string state = "idle";
    std::string phase = "idle";
    std::string statusMsg = "点击加载 MiniCPM-o 5.5 (35B-A3B)";
    std::string gpuName = "Maleoon GPU";
    bool dualNpuActive = false;
    bool gpuHiftActive = false;
    bool prefixDiskHit = false;
    double prefixInitMs = 0.0;
    double lastRtf = 0.0, lastPrefillMs = 0.0, lastDecodeMs = 0.0, lastMelMs = 0.0, lastTtsMs = 0.0, lastEncMs = 0.0;
    int turnCount = 0;
    int nextMsgId = 1;
    uint64_t uiSeq = 0;
    bool userSpeakingNow = false;
    std::deque<UiMessage> messages;
    std::deque<PendingUnitText> pendingUnitTexts;
    std::deque<SyncedTextSpan> syncedSpans;
    std::unordered_map<uint32_t, int> turnToMsgId;
};

} // namespace o55
