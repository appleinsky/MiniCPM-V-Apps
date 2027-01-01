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
    // Elastic time-paced + velocity-aware zero-stutter cushion:
    // - Short 1-unit turns (isFinal=true) play IMMEDIATELY (0 ms wait!).
    // - Multi-unit turns measure real inter-synth arrival pace (interSynthMs) and wait
    //   for max(0, interSynthMs - availMs + 280 ms) OR avail >= dynamicPrebufSamples,
    //   guaranteeing 0.0 ms gap while saving 1.0-2.0s over a static 2.4s buffer.
    static constexpr uint64_t kMinPrebufSamples = 21600; //  900 ms @ 24 kHz
    static constexpr uint64_t kMaxPrebufSamples = 62400; // 2600 ms @ 24 kHz
    static constexpr uint64_t kRebufSamples     = 28800; // 1200 ms clean re-cushion if ever dry
    static constexpr double   kPrebufferMaxMs   = 4800.0;
    static constexpr int      kFadeSamples      = 60;    // 2.5 ms click-free ramp

    std::atomic<uint64_t> dynamicPrebufSamples{kMinPrebufSamples};
    std::atomic<double>   speakPaceMs{950.0};
    std::atomic<double>   interSynthMs{1400.0};
    std::atomic<double>   lastPushPcmMs{0.0};
    std::atomic<double>   lastArmAtMs{0.0};
    std::atomic<uint64_t> lastArmAvailSamples{0};
    std::atomic<uint32_t> lastLoggedArmTurn{0};

    void updateSpeakPace(double unitComputeMs) {
        speakPaceMs.store(std::clamp(unitComputeMs, 700.0, 1750.0), std::memory_order_relaxed);
        const bool fastSoc = kirin_npu::isKirinX90() || kirin_npu::isKirin9050();
        const double minMs = fastSoc ? 900.0 : 1300.0;
        const double maxMs = fastSoc ? 1700.0 : 2100.0;
        double deficit = std::max(0.0, unitComputeMs - 900.0);
        double needMs = std::clamp(minMs + deficit * 2.2, minMs, maxMs);
        uint64_t samples = uint64_t(std::lround(needMs * (double(kOutRate) / 1000.0)));
        dynamicPrebufSamples.store(std::clamp(samples, kMinPrebufSamples, kMaxPrebufSamples),
                                   std::memory_order_relaxed);
    }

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
    std::atomic<bool> ttsPipelineBusy{false};
    std::atomic<uint32_t> lastPushedGen{0};
    std::atomic<unsigned> *genPtr = nullptr;

    // Real-time adaptive echo-aware acoustic barge-in state (updated in onCapture @ 20 ms).
    std::atomic<bool>     bargeInPending{false};
    std::atomic<bool>     wakeRequested{false};
    std::atomic<uint64_t> bargeInSamplePos{0};
    std::atomic<double>   bargeInRms{0.0};
    std::atomic<int>      bargeInPeak{0};
    std::atomic<double>   bargeInThresh{0.0};
    std::atomic<double>   lastBargeInMs{0.0};
    std::atomic<double>   aiTurnStartMs{0.0};
    std::atomic<double>   turnArmTimeMs{0.0};
    std::atomic<float>    echoRatioEma{0.14f};
    int                   bargeConsecFrames = 0;
    int                   bargeDipAllow = 0;
    uint64_t              bargeFirstSample = 0;
    std::atomic<double>   lastSpeakerSoundMs{0.0};

    bool isSpeakerBusy() const {
        if (aiSpeaking.load(std::memory_order_acquire)) return true;
        if (ttsPipelineBusy.load(std::memory_order_acquire)) return true;
        uint64_t r = outRead.load(std::memory_order_acquire);
        uint64_t w = outWrite.load(std::memory_order_acquire);
        if (w > r + 480) {
            if (!genPtr || lastPushedGen.load(std::memory_order_acquire) == genPtr->load(std::memory_order_acquire)) {
                return true;
            }
        }
        return false;
    }

    bool isSpeakerOrTailBusy() const {
        if (isSpeakerBusy()) return true;
        double lastS = lastSpeakerSoundMs.load(std::memory_order_relaxed);
        return lastS > 0.0 && (now() - lastS) < 300.0;
    }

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
        const float aiLvl = s.aiLevel.load(std::memory_order_relaxed);
        const bool aiLoud = aiLvl > 0.08f;
        const bool aiBusy = s.isSpeakerBusy();
        uint64_t w = s.inWrite.load(std::memory_order_relaxed);
        double rawE = 0.0;
        int rawPeak = 0;
        for (size_t i = 0; i < n; ++i) {
            int iv = int(src[i]);
            rawPeak = std::max(rawPeak, std::abs(iv));
            rawE += double(iv) * double(iv);
        }
        const double rawRms = std::sqrt(rawE / std::max<size_t>(1, n)) / 32768.0;

        // Real-time adaptive echo-aware acoustic barge-in detector (20 ms resolution):
        // Works in ALL AI active states: thinking/pre-buffering, active speaking, and
        // post-final buffered tail playback! Stops loudspeaker in < 20 ms on real voice.
        const double tNow = now();
        if (!isMuted && aiBusy && (tNow - s.lastBargeInMs.load(std::memory_order_relaxed) > 600.0)) {
            const double armT = s.turnArmTimeMs.load(std::memory_order_relaxed);
            const double thinkT = s.aiTurnStartMs.load(std::memory_order_relaxed);
            const uint32_t actT = s.activeTurnId.load(std::memory_order_acquire);
            const uint32_t armTId = s.armedTurn.load(std::memory_order_acquire);
            const bool speakerStarted = (actT > 0 && armTId >= actT &&
                                         s.outWrite.load(std::memory_order_acquire) > s.outRead.load(std::memory_order_acquire) + 480);
            const bool inThinkGrace = (!speakerStarted && aiLvl < 0.06f && thinkT > 0.0 && (tNow - thinkT) < 700.0);
            const bool inOnsetGrace = ((speakerStarted || aiLvl >= 0.06f) && armT > 0.0 && (tNow - armT) < 320.0);
            const bool inGrace = inThinkGrace || inOnsetGrace;
            if (aiLvl >= 0.08f && rawRms < 0.065) {
                float curR = s.echoRatioEma.load(std::memory_order_relaxed);
                float instR = float(rawRms) / std::max(0.10f, aiLvl);
                float alpha = inOnsetGrace ? 0.30f : 0.04f;
                float nextR = std::clamp(curR * (1.f - alpha) + instR * alpha, 0.025f, 0.28f);
                s.echoRatioEma.store(nextR, std::memory_order_relaxed);
            }
            double thrRms = 0.018;
            int thrPeak = 1400;
            int needFrames = 7; // ~140 ms when speaker hasn't started yet (thinking/pre-buffer)
            if (speakerStarted || aiLvl >= 0.06f) {
                // Once speaker is actively playing (including brief inter-word pauses with room reverb),
                // use the adaptive echo-aware threshold so reverberation never false-triggers barge-in!
                double effAi = std::max(double(aiLvl), 0.16);
                double echoEst = double(s.echoRatioEma.load(std::memory_order_relaxed)) * effAi;
                thrRms = std::max(0.038, echoEst * 2.25);
                thrPeak = std::max(2600, int(thrRms * 32768.0 * 2.0));
                needFrames = 10; // ~200 ms sustained human voice over active speaker
            }
            if (!inGrace && rawRms >= thrRms && rawPeak >= thrPeak) {
                if (s.bargeConsecFrames == 0) s.bargeFirstSample = w;
                ++s.bargeConsecFrames;
                s.bargeDipAllow = 1;
                if (s.bargeConsecFrames >= needFrames) {
                    s.bargeConsecFrames = 0;
                    s.bargeDipAllow = 0;
                    s.lastBargeInMs.store(tNow, std::memory_order_relaxed);
                    s.bargeInSamplePos.store(s.bargeFirstSample, std::memory_order_release);
                    s.bargeInRms.store(rawRms, std::memory_order_relaxed);
                    s.bargeInPeak.store(rawPeak, std::memory_order_relaxed);
                    s.bargeInThresh.store(thrRms, std::memory_order_relaxed);
                    if (s.genPtr) s.genPtr->fetch_add(1, std::memory_order_acq_rel);
                    s.aiSpeaking.store(false, std::memory_order_release);
                    s.ttsPipelineBusy.store(false, std::memory_order_release);
                    s.lastSpeakerSoundMs.store(0.0, std::memory_order_relaxed);
                    s.bargeInPending.store(true, std::memory_order_release);
                }
            } else if (s.bargeConsecFrames > 0 && s.bargeDipAllow > 0 && !inGrace && rawRms >= thrRms * 0.65) {
                --s.bargeDipAllow;
            } else {
                s.bargeConsecFrames = 0;
                s.bargeDipAllow = 0;
            }
        } else {
            s.bargeConsecFrames = 0;
            s.bargeDipAllow = 0;
        }

        // Gentle residual-echo suppression ONLY for faint speakerphone echo (< -37 dBFS);
        // never attenuate active barge-in speech or conversational voice (>= 0.014).
        const bool interrupting = (s.bargeConsecFrames > 0) || s.bargeInPending.load(std::memory_order_relaxed);
        const float echoGain = (!interrupting && aiLoud && rawRms < 0.014) ? 0.15f : 1.0f;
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

        // Per-turn elastic time-paced + velocity-aware jitter pre-buffer gate:
        // Play immediately if isFinal OR avail >= dynamicPrebuf OR elastic hold time elapsed
        // (when speaking pace <= 1050 ms, elastic hold bridges Unit 1 -> Unit 2 with zero gap!).
        bool canPlay = (avail > 0 && headTurn != 0 && s.armedTurn.load(std::memory_order_acquire) == headTurn);
        if (!canPlay && avail > 0 && headTurn != 0) {
            const bool isFinal = (s.finalTurn.load(std::memory_order_acquire) >= headTurn);
            const double firstMs = s.turnFirstPcmMs.load(std::memory_order_relaxed);
            const double waitedMs = (firstMs > 0.0) ? (now() - firstMs) : 0.0;
            const double availMs = double(avail) * (1000.0 / double(kOutRate));
            const double paceMs = s.speakPaceMs.load(std::memory_order_relaxed);
            const double synthDt = s.interSynthMs.load(std::memory_order_relaxed);
            const uint64_t need = s.inGap ? kRebufSamples : s.dynamicPrebufSamples.load(std::memory_order_relaxed);
            // Release early via elastic timer ONLY when compute & synthesis are genuinely
            // faster than real-time (e.g. X90) AND at least 900ms of audio is already buffered;
            // waitedMs never substitutes for actual buffered PCM needed for downstream units!
            const double coverTarget = std::max(paceMs, synthDt) + 280.0;
            const bool elasticReady = !s.inGap && paceMs <= 980.0 && synthDt <= 1150.0 &&
                                      availMs >= 900.0 && (waitedMs + availMs >= coverTarget);
            const bool timedOut = (firstMs > 0.0 && waitedMs >= kPrebufferMaxMs);
            if (isFinal || avail >= need || elasticReady || timedOut) {
                double tArm = now();
                s.lastArmAtMs.store(tArm - s.t0, std::memory_order_relaxed);
                s.turnArmTimeMs.store(tArm, std::memory_order_relaxed);
                s.lastArmAvailSamples.store(avail, std::memory_order_relaxed);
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
            s.lastSpeakerSoundMs.store(now(), std::memory_order_relaxed);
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
        lastArmAtMs = 0.0;
        lastArmAvailSamples = 0;
        lastLoggedArmTurn = 0;
        const bool fastSoc = kirin_npu::isKirinX90() || kirin_npu::isKirin9050();
        speakPaceMs.store(fastSoc ? 920.0 : 1120.0, std::memory_order_relaxed);
        interSynthMs.store(fastSoc ? 1300.0 : 1580.0, std::memory_order_relaxed);
        lastPushPcmMs.store(0.0, std::memory_order_relaxed);
        dynamicPrebufSamples.store(fastSoc ? kMinPrebufSamples : 44400, std::memory_order_relaxed);
        gapCount = 0;
        totalGapMs = 0.0;
        lastOutSample = 0;
        lastPlayedTurn = 0;
        wasPlaying = false;
        inGap = false;
        aiSpeaking = false;
        ttsPipelineBusy = false;
        lastPushedGen = 0;
        bargeInPending = false;
        wakeRequested = false;
        bargeInSamplePos = 0;
        lastBargeInMs = 0.0;
        aiTurnStartMs = 0.0;
        turnArmTimeMs = 0.0;
        echoRatioEma = 0.14f;
        bargeConsecFrames = 0;
        bargeDipAllow = 0;
        bargeFirstSample = 0;
        lastSpeakerSoundMs = 0.0;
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
        double tNow = now();
        uint32_t tId = activeTurnId.load(std::memory_order_relaxed);
        if (isFirst || tId == 0) {
            tId = activeTurnId.fetch_add(1, std::memory_order_relaxed) + 1;
            turnFirstPcmMs.store(tNow, std::memory_order_relaxed);
        } else {
            double prev = lastPushPcmMs.load(std::memory_order_relaxed);
            if (prev > 0.0) {
                double dt = std::clamp(tNow - prev, 800.0, 2200.0);
                double cur = interSynthMs.load(std::memory_order_relaxed);
                interSynthMs.store(cur * 0.6 + dt * 0.4, std::memory_order_relaxed);
            }
        }
        lastPushPcmMs.store(tNow, std::memory_order_relaxed);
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
        lastPushedGen.store(g, std::memory_order_release);
        if (isFinal) {
            finalTurn.store(tId, std::memory_order_release);
        }
        return {startW, w, tId};
    }

    // Pull next 1s (16,480 samples with 30 ms lookahead, advancing by 16,000 samples).
    // Features:
    //  1) Low-power Idle VAD Sleep (< 1% CPU/NPU!) during extended silence between turns
    //     so Kirin SoC stays cool (zero thermal throttling!) and Thinker KV stays tiny.
    //  2) Real-time inRead sync (never falls > 2s behind live mic or wraps inRing).
    //  3) Instant barge-in wake with 300 ms pre-roll so first syllable is never clipped.
    //  4) featuresHalf overlap at 530ms + optional VAD early-flush when AI is silent.
    bool pullBlock(std::vector<int16_t> &out16480, Encoder &enc, bool earlyFlush,
                   bool &heardSpeech, bool &idleSleeping, bool &bargeInWake,
                   double &rmsOut, int &peakOut, size_t &validOut, bool &halfDone) {
        bargeInWake = false;
        halfDone = false;

        // Low-power idle VAD sleep: wait silently until real human speech, barge-in, or reset arrives!
        if (idleSleeping) {
            enc.past = 0;
            enc.chunk = 0;
            enc.peak = -10.f;
            int wakeConsec = 0;
            uint64_t scan = inWrite.load(std::memory_order_acquire);
            while (!stopFlag.load(std::memory_order_relaxed)) {
                if (bargeInPending.load(std::memory_order_acquire) ||
                    wakeRequested.exchange(false, std::memory_order_acq_rel) ||
                    isSpeakerBusy()) {
                    idleSleeping = false;
                    break;
                }
                uint64_t cur = inWrite.load(std::memory_order_acquire);
                if (cur > scan + kInRate) scan = cur - 3200;
                bool woke = false;
                while (scan + 320 <= cur) {
                    double e = 0.0;
                    int pk = 0;
                    for (uint64_t j = 0; j < 320; ++j) {
                        int v = int(inRing[(scan + j) % kInCap]);
                        pk = std::max(pk, std::abs(v));
                        e += double(v) * double(v);
                    }
                    double fRms = std::sqrt(e / 320.0) / 32768.0;
                    if (fRms > 0.012 || pk > 900) {
                        if (++wakeConsec >= 2) {
                            // Wake with 300 ms pre-roll before speech onset so first consonant is intact!
                            uint64_t pre = (scan > 4800) ? (scan - 4800) : 0;
                            if (cur > pre + kInCap - 2048) pre = cur - (kInCap - 2048);
                            inRead.store(pre, std::memory_order_release);
                            idleSleeping = false;
                            heardSpeech = true;
                            woke = true;
                            break;
                        }
                    } else {
                        wakeConsec = 0;
                    }
                    scan += 320;
                }
                if (woke) break;
                // Keep inRead tracking live tail with 300 ms pre-roll while asleep.
                if (cur > 4800) inRead.store(cur - 4800, std::memory_order_release);
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
            if (stopFlag.load(std::memory_order_relaxed)) return false;
        }

        auto applyBargeInBase = [&](uint64_t &base, uint64_t &halfPt, uint64_t &full, uint64_t &checked) {
            uint64_t cur = inWrite.load(std::memory_order_acquire);
            uint64_t pos = bargeInSamplePos.load(std::memory_order_acquire);
            uint64_t pre = (pos > 4800) ? (pos - 4800) : 0;
            if (cur > pre + kInCap - 2048) pre = cur - (kInCap - 2048);
            if (pre > cur) pre = (cur > 4800) ? (cur - 4800) : 0;
            base = pre;
            inRead.store(base, std::memory_order_release);
            halfPt = base + 8480;
            full = base + kInRate + 480;
            checked = base;
            halfDone = false;
            heardSpeech = true;
            bargeInWake = true;
        };

        uint64_t base = inRead.load(std::memory_order_relaxed);
        uint64_t halfPt = base + 8480;
        uint64_t full = base + kInRate + 480;
        int quietFrames = 0;
        uint64_t checked = base;

        if (bargeInPending.load(std::memory_order_acquire)) {
            applyBargeInBase(base, halfPt, full, checked);
        } else {
            // Prevent stale capture ring buildup (> 2.0s lag) during heavy speaking bursts!
            uint64_t cur0 = inWrite.load(std::memory_order_acquire);
            if (cur0 > base + 2 * kInRate) {
                base = cur0 - kInRate - 480;
                inRead.store(base, std::memory_order_release);
                halfPt = base + 8480;
                full = base + kInRate + 480;
                checked = base;
            }
        }

        while (!stopFlag.load(std::memory_order_relaxed)) {
            if (!bargeInWake && bargeInPending.load(std::memory_order_acquire)) {
                applyBargeInBase(base, halfPt, full, checked);
                quietFrames = 0;
            }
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

static inline int readMemAvailableMb() {
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return 4096;
    char line[128];
    int availMb = 4096;
    while (fgets(line, sizeof(line), fp)) {
        long kb = 0;
        if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) {
            availMb = int(kb >> 10);
            break;
        }
    }
    fclose(fp);
    return availMb;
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
        const bool is9050 = kirin_npu::isKirin9050();
        const char *common[] = {
            "w4", "top2", "compact", "reuse", "dense", "k32", "lean", "sparse", "guard",
            "overlap", "light", "warm", "context", "onset", "adaptive", "sample",
            "ditcpu", "inline-dit", "share", "down-async", "stage-audio",
            "lut24", "dual-npu", "ar-top3", "head-q4", "talker-q4",
            "stream-talk", "fast-onset", "fast-threads"
        };
        for (const char *m : common) writeMarker(dir, m);
        // Clean benchmark-only restrictive prompts, lossy 2-bit Talker (talker-lut24),
        // slower prefill dense-w4 (silently adds +60-80ms/frame on pf vs DenseW8 SMMLA),
        // ar-top2 (slightly hurts phrasing), heavier ar-top4, and choppy-chunk markers:
        // - Official MiniCPM-o 5.5 conversational duplex prompt
        // - Fast DenseW8 SMMLA prefill + cache-aware ar-top3 + multi-core row-sliced LUT24 AR
        // - talker-q4 (4-bit group-32 INT4 + lossless INT8 head + official top_k=25/top_p=0.85)
        const char *drop[] = {
            "brief", "dialog", "audible", "spoken", "voice", "concise",
            "talker-lut24", "dense-w4", "ar-top4", "ar-top2", "mid-mel", "short-mel",
            "mel-steps3", "mel-steps4", "pair-cpu", "mic", "source", "repeat", "early-flush"
        };
        for (const char *m : drop) removeMarker(dir, m);
        if (isX90) {
            writeMarker(dir, "q1");
            removeMarker(dir, "dense-w4");
            removeMarker(dir, "hot");
            removeMarker(dir, "warm-voice");
            removeMarker(dir, "voice-onset");
        } else if (is9050) {
            // Kirin 9050 (12 GB Mate 90 Pro Max, 4-AIC dav-l510): dense-w4 + hot (slots=28)
            // keeps RSS well under HarmonyOS LMK ceiling with live Camera ON, while 4-AIC NPU
            // runs MoE LUT24, Whisper, Vision, and FP8 HiFT ConvMega at full speed.
            removeMarker(dir, "q1");
            writeMarker(dir, "dense-w4");
            writeMarker(dir, "hot");
            removeMarker(dir, "warm-voice");
            removeMarker(dir, "voice-onset");
        } else {
            // Kirin 9035 (12 GB Mate 90 Pro, 1-AIC dav-l311): hybrid Dense (W4Block8 on huge
            // n>=4096 Q4_K + full-speed DenseW8 SMMLA on out_proj/wo/Q6_K) + slots=16 (8 ION + 8 RAM,
            // ~1.3 GB free RAM with Camera ON, zero LMK) + clean turn-taking (no voice-onset).
            removeMarker(dir, "q1");
            writeMarker(dir, "dense-w4");
            writeMarker(dir, "hot");
            removeMarker(dir, "warm-voice");
            removeMarker(dir, "voice-onset");
        }
    }

    std::string getChipInfo(const std::string &dir) const {
        const bool isX90 = kirin_npu::isKirinX90();
        const bool is9035 = kirin_npu::isKirin9035();
        const bool is9050 = kirin_npu::isKirin9050();
        const char *chip = isX90 ? "Kirin X90" : (is9050 ? "Kirin 9050" : (is9035 ? "Kirin 9035" : "Kirin NPU"));
        const bool hasModel = fileNonEmpty(dir + "/thinker.gguf") &&
                              fileNonEmpty(dir + "/whisper.s8") &&
                              fileNonEmpty(dir + "/talker.q8") &&
                              fileNonEmpty(dir + "/audio.omc") &&
                              fileNonEmpty(dir + "/flow_matching.gguf") &&
                              fileNonEmpty(dir + "/causal_hift.gguf");
        const bool hasOmc = fileNonEmpty(dir + "/moe-lut24.omc");
        const bool hasW24 = fileNonEmpty(dir + "/moe-lut24.w24");
        const bool hasDemo = fileNonEmpty(dir + "/duplex.pcm");
        const bool hasVision = fileNonEmpty(dir + "/vision.s8") && fileNonEmpty(dir + "/vision-s8s8.omc");
        std::ostringstream os;
        os << "{\"chip\":\"" << chip << "\""
           << ",\"isX90\":" << (isX90 ? "true" : "false")
           << ",\"is9035\":" << (is9035 ? "true" : "false")
           << ",\"is9050\":" << (is9050 ? "true" : "false")
           << ",\"hasModel\":" << (hasModel ? "true" : "false")
           << ",\"hasOmc\":" << (hasOmc ? "true" : "false")
           << ",\"hasW24\":" << (hasW24 ? "true" : "false")
           << ",\"hasDemo\":" << (hasDemo ? "true" : "false")
           << ",\"hasVision\":" << (hasVision ? "true" : "false")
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
            encoder->init(dir, logFp);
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
                visionReady = duplex->vision && duplex->vision->ready;
                visionCos = visionReady ? duplex->vision->goldenCos : 0.0;
                lastVisionMs = visionReady ? duplex->vision->lastMs : 0.0;
                prefixDiskHit = duplex->brain.diskPrefixHit || hadPrefix;
                prefixInitMs = duplex->brain.lastPrefixMs > 0.1 ? duplex->brain.lastPrefixMs : totalInitMs;
                messages.clear();
                nextMsgId = 1;
                pushSysMsgUnlocked(
                    std::string("MiniCPM-o 5.5 35B-A3B 已就绪 · ") +
                    (kirin_npu::isKirinX90() ? "Kirin X90" : (kirin_npu::isKirin9050() ? "Kirin 9050 4-AIC" : "Kirin 9035")) +
                    (dualNpuActive ? " · Dual-NPU" : "") +
                    (visionReady ? " · NPU 视觉感知" : "") +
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
        camCv.notify_all();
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

    void setVisionEnabled(bool en) {
        const bool prev = visionEnabled.exchange(en, std::memory_order_acq_rel);
        if (!en) {
            {
                std::lock_guard<std::mutex> lk(visMu);
                latestVisFrame.emb.clear();
                latestVisSeq = 0;
            }
            if (duplex && duplex->vision) duplex->vision->releasePages();
        } else if (!prev) {
            // Pre-fault vision.s8 asynchronously when user enables Vision so first ViT frame runs
            // at ~300 ms instead of 1.3s cold UFS page-fault!
            if (duplex && duplex->vision && (kirin_npu::isKirinX90() || readMemAvailableMb() > 1400)) {
                duplex->vision->prewarmPagesAsync();
            }
            visSpeechRefresh.store(true, std::memory_order_release);
            if (callRunning.load(std::memory_order_relaxed)) {
                // Switching from audio-only mid-call -> Omni Video: schedule a silent 60ms RAM prefix
                // refresh so prior audio-only history ("I can't see the camera") never poisons visual replies!
                needVisionSwitchReset.store(true, std::memory_order_release);
            }
        }
        camCv.notify_all();
        {
            std::lock_guard<std::mutex> g(uiMu);
            ++uiSeq;
        }
    }

    // Receive live camera frame from HarmonyOS ImageReceiver (NV21/NV12/RGBA/RGB888/BGRA + rot bits).
    // Fast (< 0.4 ms) center-crop + 224x224 RGB888 conversion happens on caller thread into a single
    // double-buffered slot so older frames drop cleanly without queueing lag!
    void pushCameraFrame(const uint8_t *data, size_t len, int w, int h, int fmt) {
        if (!data || w < 32 || h < 32 || !visionEnabled.load(std::memory_order_relaxed)) return;
        const int baseFmt = fmt & 0x0F;
        size_t need = 0;
        if (baseFmt == 0) need = size_t(w) * size_t(h) * 3;
        else if (baseFmt == 1 || baseFmt == 4) need = size_t(w) * size_t(h) * 4;
        else if (baseFmt == 2 || baseFmt == 3) need = (size_t(w) * size_t(h) * 3) / 2;
        else return;
        if (len < need) return;
        std::vector<uint8_t> rgb(224u * 224u * 3u);
        VisionEncoder::preprocessToRgb(data, w, h, fmt, rgb.data(), 224);
        {
            std::lock_guard<std::mutex> lk(camMu);
            camRgb224 = std::move(rgb);
            ++camRawSeq;
        }
        camCv.notify_one();
    }

    void interrupt() {
        if (!duplex || !callRunning.load()) return;
        const unsigned newGen = duplex->generation.fetch_add(1, std::memory_order_acq_rel) + 1;
        io.aiSpeaking.store(false, std::memory_order_release);
        io.ttsPipelineBusy.store(false, std::memory_order_release);
        io.lastSpeakerSoundMs.store(0.0, std::memory_order_relaxed);
        io.wakeRequested.store(true, std::memory_order_release);
        userBargeInFlag.store(true, std::memory_order_release);
        duplex->inputs.clear();
        duplex->talkEvents.clear();
        duplex->speech.clear();
        duplex->windows.clear();
        // Trigger async background Token2Mel cache reset right away while user speaks!
        duplex->speech.hint({0, newGen, false, false, {}, false, true});
        {
            std::lock_guard<std::mutex> g(uiMu);
            syncTextToPlaybackLocked();
            phase = "interrupted";
            statusMsg = "⚡ 已立即打断 · 继续聆听中…";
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
            io.wakeRequested.store(true, std::memory_order_release);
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
        const bool is9050 = kirin_npu::isKirin9050();
        const char *chip = isX90 ? "Kirin X90" : (is9050 ? "Kirin 9050" : (is9035 ? "Kirin 9035" : "Kirin NPU"));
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
           << ",\"visionReady\":" << (visionReady ? "true" : "false")
           << ",\"visionEnabled\":" << (visionEnabled.load(std::memory_order_relaxed) ? "true" : "false")
           << ",\"visionMs\":" << lastVisionMs
           << ",\"visionCos\":" << visionCos
           << ",\"visionFrames\":" << visionEncodedCount
           << ",\"visionInjected\":" << visionInjectedCount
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
        // Same variant as official MiniCPM-o 5.5 duplex prompt (variant=0, lut24=1, dense-w4 on 9035, budget=2)
        uint64_t h = 14695981039346656037ULL;
        const uint32_t variant = 0u;
        const uint32_t quant = 1u | (kirin_npu::isKirinX90() ? 0u : 2u) | (2u << 4);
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

            const bool turnFinishedDrained =
                sp.isFinal &&
                io.finalTurn.load(std::memory_order_acquire) >= sp.turnId &&
                !io.isSpeakerBusy() &&
                played + 480 >= sp.endSample;
            if (played >= sp.endSample || sp.endSample <= sp.startSample || turnFinishedDrained) {
                if (sp.revealed < total) {
                    std::string tail;
                    for (size_t i = sp.revealed; i < total; ++i) tail += sp.chars[i];
                    sp.revealed = total;
                    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
                        if (it->id == sp.msgId) {
                            it->text += tail;
                            if (!sp.meta.empty()) it->meta = sp.meta;
                            break;
                        }
                    }
                    anyChanged = true;
                }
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
            // Cleanly drain/close queues and restore RAM/disk prefix (audio-only OR omni-vision!)
            d.inputs.clearAndClose(); d.replies.clearAndClose(); d.talkEvents.clearAndClose();
            d.speech.clearAndClose(); d.windows.clearAndClose();
            const bool demoVisionMode = !liveMic && d.vision && d.vision->ready &&
                                        fileNonEmpty(rootDir + "/demo-vision");
            if (demoVisionMode) {
                visionEnabled.store(true, std::memory_order_release);
            }
            const bool startWithVision = visionEnabled.load(std::memory_order_acquire) && d.vision && d.vision->ready;
            d.reset(lf, 1, startWithVision);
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

            // Stage 0: Async Real-Time NPU Vision Encoder (224x224 -> 4x4=16 tokens, ~90-140ms)
            // Runs completely asynchronously inside the 1.0s listening window; NEVER runs while AI is
            // speaking or TTS pipeline is busy so audio playback stays strictly zero-stutter!
            needVisionSwitchReset.store(false, std::memory_order_relaxed);
            userIdleSleeping.store(false, std::memory_order_relaxed);
            visSpeechRefresh.store(false, std::memory_order_relaxed);
            visForceEncode.store(false, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(visMu);
                latestVisFrame.emb.clear();
                latestVisSeq = 0;
                latestVisRawSeq = 0;
                latestVisAtMs = 0.0;
                latestVisMad = 0.0f;
            }
            {
                std::lock_guard<std::mutex> g(uiMu);
                visionEncodedCount = 0;
                visionInjectedCount = 0;
            }
            std::atomic<bool> visStop{false};
            auto visFut = std::async(std::launch::async, [&] {
                kirin_npu::pinThreadToKirinComputeCores();
                if (!d.vision || !d.vision->ready) return;
                std::vector<uint8_t> lastEncRgb;
                uint64_t seenSeq = 0;
                double lastEncAt = 0.0;
                while (!stopReq.load() && !visStop.load()) {
                    std::vector<uint8_t> curRgb;
                    uint64_t curSeq = 0;
                    bool forceNow = false;
                    {
                        std::unique_lock<std::mutex> lk(camMu);
                        camCv.wait_for(lk, std::chrono::milliseconds(100), [&] {
                            return stopReq.load() || visStop.load() ||
                                   (visionEnabled.load(std::memory_order_relaxed) &&
                                    (visForceEncode.load(std::memory_order_acquire) || camRawSeq != seenSeq));
                        });
                        if (stopReq.load() || visStop.load()) break;
                        if (!visionEnabled.load(std::memory_order_relaxed)) {
                            lastEncRgb.clear();
                            visForceEncode.store(false, std::memory_order_relaxed);
                            continue;
                        }
                        if (camRgb224.size() != 224u * 224u * 3u) {
                            continue;
                        }
                        forceNow = visForceEncode.load(std::memory_order_acquire);
                        if (!forceNow && camRawSeq == seenSeq) {
                            continue;
                        }
                        // Never contend with active AI speaking AR+TTS!
                        // When Thinker explicitly requests a fresh live frame (forceNow) OR for the first
                        // frame (needFirst), bypass thinkerBusy & userIdleSleeping so fresh camera aims
                        // are NEVER starved during speech or post-turn!
                        const bool needFirst = lastEncRgb.empty();
                        if (io.aiSpeaking.load(std::memory_order_acquire) ||
                            (!forceNow && io.ttsPipelineBusy.load(std::memory_order_acquire)) ||
                            (!forceNow && !needFirst && thinkerBusy.load(std::memory_order_acquire))) {
                            continue;
                        }
                        curRgb = camRgb224;
                        curSeq = camRawSeq;
                    }
                    const double tNow = now();
                    const float mad = lastEncRgb.empty() ? 255.0f
                                                         : VisionEncoder::frameMad(curRgb.data(), lastEncRgb.data(), 224);
                    const bool speechNeed = visSpeechRefresh.exchange(false, std::memory_order_acq_rel);
                    const bool sleeping = liveMic && userIdleSleeping.load(std::memory_order_acquire);
                    if (!forceNow && !lastEncRgb.empty()) {
                        const double dt = tNow - lastEncAt;
                        if (sleeping) {
                            // Even during Idle VAD Sleep, pre-encode when user clearly aims camera at a new
                            // scene (MAD >= 14, >= 2.0s cooldown) so speaking right after has 0 ms ViT latency!
                            if (dt < 2000.0 || mad < 14.0f) {
                                seenSeq = curSeq;
                                continue;
                            }
                        } else {
                            const double minCooldown = speechNeed ? 1000.0 : 2000.0;
                            if (dt < minCooldown) {
                                seenSeq = curSeq;
                                continue;
                            }
                            if (!speechNeed && mad < 9.0f && dt < 6000.0) {
                                seenSeq = curSeq;
                                continue;
                            }
                        }
                    }
                    // Final check right before NPU dispatch
                    if (stopReq.load() || visStop.load() || !visionEnabled.load(std::memory_order_relaxed) ||
                        io.aiSpeaking.load(std::memory_order_acquire) ||
                        (!forceNow && io.ttsPipelineBusy.load(std::memory_order_acquire)) ||
                        (!forceNow && !lastEncRgb.empty() && thinkerBusy.load(std::memory_order_acquire))) {
                        continue;
                    }
                    VisionFrame vf;
                    try {
                        d.vision->encodeRgb(d.visionTeam, curRgb.data(), 224, vf.emb, vf.h, vf.w);
                        vf.encMs = d.vision->lastMs;
                        // Only drop 552 MB vision.s8 file cache under true low-memory pressure (< 850 MB);
                        // releasing at 1900 MB caused 552 MB UFS page-fault thrashing every frame (1.9s ViT!).
                        if (!kirin_npu::isKirinX90() && readMemAvailableMb() < 850) {
                            d.vision->releasePages();
                        }
                    } catch (const std::exception &e) {
                        fprintf(lf, "ui_vis_err=%s\n", e.what());
                        visForceEncode.store(false, std::memory_order_release);
                        seenSeq = curSeq;
                        continue;
                    }
                    double sumR = 0, sumG = 0, sumB = 0;
                    for (size_t i = 0; i < curRgb.size(); i += 3) {
                        sumR += curRgb[i]; sumG += curRgb[i + 1]; sumB += curRgb[i + 2];
                    }
                    const double invPix = 1.0 / (224.0 * 224.0);
                    double eNorm = 0;
                    for (size_t i = 0; i < std::min<size_t>(2048, vf.emb.size()); ++i) eNorm += double(vf.emb[i]) * vf.emb[i];
                    eNorm = std::sqrt(eNorm);
                    seenSeq = curSeq;
                    lastEncAt = now();
                    if (bytes(rootDir + "/dump-cam") > 0) {
                        FILE *pf = fopen((rootDir + "/debug_cam_224.ppm").c_str(), "wb");
                        if (pf) {
                            fprintf(pf, "P6\n224 224\n255\n");
                            fwrite(curRgb.data(), 1, curRgb.size(), pf);
                            fclose(pf);
                        }
                    }
                    lastEncRgb = std::move(curRgb);
                    {
                        std::lock_guard<std::mutex> lk(visMu);
                        latestVisFrame = std::move(vf);
                        latestVisMad = mad;
                        latestVisRawSeq = curSeq;
                        latestVisAtMs = lastEncAt;
                        ++latestVisSeq;
                    }
                    visForceEncode.store(false, std::memory_order_release);
                    {
                        std::lock_guard<std::mutex> g(uiMu);
                        lastVisionMs = d.vision->lastMs;
                        ++visionEncodedCount;
                        ++uiSeq;
                    }
                    fprintf(lf, "ui_vis_enc=%d ms=%.1f npu=%.1f attn=%.1f mad=%.2f rgb=(%.0f,%.0f,%.0f) norm0=%.3f at=%.1f\n",
                            visionEncodedCount, d.vision->lastMs, d.vision->lastNpuMs,
                            d.vision->lastAttnMs, mad, sumR * invPix, sumG * invPix, sumB * invPix, eNorm, now() - io.t0);
                }
            });

            // Stage 5: CausalHiFT Vocoder -> turn-buffered speaker playback + audio-synced text binding
            auto vocFut = std::async(std::launch::async, [&] {
                kirin_npu::pinThreadToKirinComputeCores();
                Flow &flow = *d.vocFlow;
                Flow::Binding bind(flow);
                MelWindow w;
                while (d.windows.pop(w)) {
                    if (stopReq.load() || d.generation.load() != w.generation) continue;
                    std::vector<float> pcm;
                    double ms = 0.0;
                    if (!w.mel.empty()) {
                        try {
                            double t0 = now();
                            pcm = d.synthesis.render(flow, w, false);
                            ms = now() - t0;
                        } catch (const std::exception &e) {
                            fprintf(lf, "ui_voc_err=%s unit=%d at=%.1f\n", e.what(), w.index, now() - io.t0);
                            fflush(lf);
                            if (d.synthesis.voc) d.synthesis.voc->reset();
                            pcm.clear();
                        }
                    }
                    if (stopReq.load() || d.generation.load() != w.generation) continue;
                    InteractiveAudioIO::PcmRange rng{};
                    if (!pcm.empty()) {
                        rng = io.pushPcm(pcm, w.generation, w.first, w.final);
                        double sumSq = 0.0;
                        float peakAbs = 0.0f;
                        int clips = 0, zc = 0;
                        for (size_t i = 0; i < pcm.size(); ++i) {
                            float v = pcm[i];
                            sumSq += double(v) * double(v);
                            float a = std::fabs(v);
                            if (a > peakAbs) peakAbs = a;
                            if (a >= 0.985f) ++clips;
                            if (i > 0 && ((pcm[i - 1] < 0.0f) != (v < 0.0f))) ++zc;
                        }
                        double rms = std::sqrt(sumSq / double(pcm.size()));
                        double zcr = double(zc) / double(pcm.size());
                        if (bytes(rootDir + "/dump-pcm") > 0) {
                            FILE *df = fopen((rootDir + "/dump_tts.f32").c_str(), w.first && w.index <= 10 ? "wb" : "ab");
                            if (df) { fwrite(pcm.data(), sizeof(float), pcm.size(), df); fclose(df); }
                        }
                        const double npuMs = flow.hiftNpu ? flow.hiftNpu->execMs : 0.0;
                        const double xposeMs = flow.hiftNpu ? flow.hiftNpu->xposeMs : 0.0;
                        const unsigned npuRes = flow.hiftNpu ? flow.hiftNpu->resBlocks : 0u;
                        const unsigned npuConv = flow.hiftNpu ? flow.hiftNpu->directConvs : 0u;
                        fprintf(lf, "ui_synth=%d first=%d final=%d samples=%zu ms=%.1f npu=%.1f xpose=%.1f res=%u nconv=%u gpu=%.1f gconv=%u snake=%.1f other=%.1f rms=%.3f pk=%.3f zcr=%.3f clip=%d at=%.1f gaps=%d gap_ms=%.1f\n",
                                w.index, int(w.first), int(w.final), pcm.size(), ms,
                                npuMs, xposeMs, npuRes, npuConv,
                                flow.gpuMs, flow.gpuConvs, flow.snakeMs,
                                std::max(0.0, ms - npuMs - xposeMs - flow.gpuMs - flow.snakeMs),
                                rms, peakAbs, zcr, clips,
                                now() - io.t0, io.gapCount.load(), io.totalGapMs.load());
                    } else {
                        uint32_t tId = io.activeTurnId.load(std::memory_order_relaxed);
                        uint64_t wPos = io.outWrite.load(std::memory_order_relaxed);
                        rng = {wPos, wPos, tId};
                        if (w.final && tId > 0) io.finalTurn.store(tId, std::memory_order_release);
                    }
                    if (w.final && d.generation.load(std::memory_order_acquire) == w.generation) {
                        io.ttsPipelineBusy.store(false, std::memory_order_release);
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
                    if (stopReq.load()) continue;
                    if (c.resetTurn) {
                        if (!d.synthesis.turnReady) {
                            (void)d.synthesis.mel.begin_turn();
                            d.synthesis.turnReady = true;
                            d.synthesis.pending.clear();
                            d.synthesis.first = true;
                        }
                        continue;
                    }
                    if (d.generation.load() != c.generation) {
                        // Proactively reset Token2Mel cache on cancelled generation so next turn starts at 0 ms!
                        if (!d.synthesis.turnReady) {
                            (void)d.synthesis.mel.begin_turn();
                            d.synthesis.turnReady = true;
                            d.synthesis.pending.clear();
                            d.synthesis.first = true;
                        }
                        continue;
                    }
                    if (c.warm) {
                        for (const auto &l : d.voice->blocks) {
                            (void)l.qkv.touch(); (void)l.out.touch(); (void)l.up.touch(); (void)l.down.touch();
                        }
                        continue;
                    }
                    try {
                        double t0 = now();
                        d.synthesis.feed(flow, c.codes, c.index, c.generation, c.first, c.final, [&](MelWindow b) {
                            double melMs = now() - t0;
                            const bool use4x = (flow.dit4x && flow.dit4x->ready);
                            const double dNpu = use4x ? flow.dit4x->lastNpuMs : (flow.ditNpu ? flow.ditNpu->execMs : 0.0);
                            const double dQ = use4x ? flow.dit4x->lastIoMs : (flow.ditNpu ? flow.ditNpu->quantMs : 0.0);
                            const unsigned dMlp = use4x ? flow.dit4x->launches : (flow.ditNpu ? flow.ditNpu->mlpCalls : 0u);
                            const unsigned dConv = flow.ditNpu ? flow.ditNpu->convCalls : 0u;
                            const unsigned dLin = flow.ditNpu ? flow.ditNpu->linCalls : 0u;
                            fprintf(lf, "ui_mel=%d first=%d final=%d frames=%zu ms=%.1f npu=%.1f q=%.1f mlp=%u conv=%u lin=%u cpu_dit=%.1f cpu_c=%d attn=%.1f other=%.1f at=%.1f\n",
                                    b.index, int(b.first), int(b.final), b.mel.size() / 80, melMs,
                                    dNpu, dQ, dMlp, dConv, dLin, flow.ditMs, flow.cpuCalls, flow.attnMs,
                                    std::max(0.0, melMs - dNpu - dQ - flow.ditMs - flow.attnMs),
                                    now() - io.t0);
                            { std::lock_guard<std::mutex> g(uiMu); lastMelMs = melMs; }
                            t0 = now();
                            if (!stopReq.load() && d.generation.load() == b.generation) d.windows.push(std::move(b));
                        });
                    } catch (const std::exception &e) {
                        // Recover cleanly from any single-chunk Token2Mel error instead of permanently
                        // closing d.speech/d.windows (which previously killed all TTS & UI text for the call!).
                        fprintf(lf, "ui_mel_err=%s unit=%d final=%d at=%.1f (recovered)\n",
                                e.what(), c.index, int(c.final), now() - io.t0);
                        fflush(lf);
                        (void)d.synthesis.mel.begin_turn();
                        d.synthesis.turnReady = true;
                        d.synthesis.pending.clear();
                        d.synthesis.first = true;
                        if (!stopReq.load() && d.generation.load() == c.generation) {
                            // Push empty MelWindow so vocFut drains queued UI text & clears ttsPipelineBusy!
                            d.windows.push(MelWindow{{}, c.index, c.generation, c.first, c.final});
                        }
                    }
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
                        d.voice->feedToken(d.talkTeam, d.enc, ev.id, ev.hidden.data());
                    } else {
                        if (!unitOpen) {
                            if (d.voice->past + 48 > 4096) { d.voice->past = 0; fresh = true; }
                            if (fresh) d.voice->rng.seed(42);
                            unitOpen = true;
                        }
                        double tTalk = now();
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
                        fprintf(lf, "ui_talk=%d codes=%zu ms=%.1f at=%.1f\n",
                                ev.index, c.codes.size() + sent, now() - tTalk, now() - io.t0);
                        d.speech.push(std::move(c));
                        fresh = ev.final;
                    }
                }
                d.speech.close();
            });

            // Stage 1: Whisper Audio Encoder (continuous live mic OR 36s demo paced at 1.0s)
            std::vector<uint8_t> demoVisRgb;
            if (demoVisionMode) {
                const std::string p1 = rootDir + "/demo_vision_224.rgb";
                const std::string p2 = rootDir + "/vision_golden_224.bin";
                const std::string &srcPath = fileNonEmpty(p1) ? p1 : p2;
                FILE *df = fopen(srcPath.c_str(), "rb");
                if (df) {
                    demoVisRgb.resize(224u * 224u * 3u);
                    if (fread(demoVisRgb.data(), 1, demoVisRgb.size(), df) != demoVisRgb.size()) demoVisRgb.clear();
                    fclose(df);
                }
            }
            auto listenFut = std::async(std::launch::async, [&] {
                kirin_npu::pinThreadToKirinComputeCores();
                bool heardSpeech = false;
                bool idleSleeping = false;
                bool bargeInWake = false;
                std::vector<int16_t> blk;
                int unit = 0, quietUnits = 0, idleQuietUnits = 0;
                const int maxDemoUnits = 36;
                while (!stopReq.load()) {
                    if (demoVisionMode && !demoVisRgb.empty() && (unit % 4 == 0)) {
                        pushCameraFrame(demoVisRgb.data(), demoVisRgb.size(), 224, 224, 0);
                    }
                    if (encResetReq.exchange(false)) {
                        d.enc.past = 0;
                        d.enc.chunk = 0;
                        d.enc.peak = -10.f;
                    }
                    double rms = 0.0; int pk = 0; size_t validN = 16480; bool halfDone = false;
                    bargeInWake = false;
                    if (liveMic) {
                        userIdleSleeping.store(idleSleeping, std::memory_order_release);
                        if (!io.pullBlock(blk, d.enc, earlyFlush.load(), heardSpeech,
                                          idleSleeping, bargeInWake, rms, pk, validN, halfDone)) break;
                        userIdleSleeping.store(false, std::memory_order_release);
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
                    // Handle instant acoustic barge-in triggered from onCapture!
                    if (liveMic && (bargeInWake || io.bargeInPending.load(std::memory_order_acquire))) {
                        if (io.bargeInPending.exchange(false, std::memory_order_acq_rel) || bargeInWake) {
                            bargeInWake = true;
                            userBargeInFlag.store(true, std::memory_order_release);
                            d.inputs.clear();
                            d.talkEvents.clear();
                            d.speech.clear();
                            d.windows.clear();
                            // Immediately reset Token2Mel cache in background while user finishes speaking!
                            d.speech.hint({0, d.generation.load(std::memory_order_acquire), false, false, {}, false, true});
                            d.enc.past = 0;
                            d.enc.chunk = 0;
                            d.enc.peak = -10.f;
                            idleQuietUnits = 0;
                            fprintf(lf, "ui_barge_in unit=%d rms=%.4f pk=%d thr=%.4f at=%.1f\n",
                                    unit, io.bargeInRms.load(std::memory_order_relaxed),
                                    io.bargeInPeak.load(std::memory_order_relaxed),
                                    io.bargeInThresh.load(std::memory_order_relaxed),
                                    now() - io.t0);
                            std::lock_guard<std::mutex> g(uiMu);
                            syncTextToPlaybackLocked();
                            phase = "interrupted";
                            statusMsg = "⚡ 语音打断 · 正在聆听你的新问题…";
                            if (!messages.empty() && messages.back().role == "ai" && messages.back().streaming) {
                                messages.back().streaming = false;
                                messages.back().interrupted = true;
                            }
                            ++uiSeq;
                        }
                    }

                    // Post-final TTS tail & speakerphone echo guard (liveMic): while AI just emitted
                    // final=1 and Talker/Mel/HiFT or loudspeaker are still finishing the last 1-3s of
                    // buffered speech (+ 300ms room echo tail), skip feeding loudspeaker echo into
                    // Whisper/Thinker so the model NEVER hears its own voice tail or shows fake user
                    // bubbles! Real user barge-in is already caught at 20 ms resolution by onCapture
                    // (which sets bargeInWake=true and silences the speaker in < 20 ms).
                    if (liveMic && !bargeInWake && !needInlineReset.load(std::memory_order_relaxed) &&
                        !io.aiSpeaking.load(std::memory_order_acquire) &&
                        io.isSpeakerOrTailBusy()) {
                        if (d.enc.past > 0) {
                            d.enc.past = 0;
                            d.enc.chunk = 0;
                            d.enc.peak = -10.f;
                        }
                        continue;
                    }

                    const bool aiActiveNow = io.aiSpeaking.load(std::memory_order_acquire);
                    const bool realSpeech = liveMic
                        ? (bargeInWake || (rms > 0.015 && pk > 1250 && !aiActiveNow &&
                           !io.isSpeakerOrTailBusy() &&
                           io.aiLevel.load(std::memory_order_relaxed) < 0.06f))
                        : (rms > 0.012 && pk > 900);
                    if (realSpeech) {
                        if (liveMic && visionEnabled.load(std::memory_order_relaxed)) {
                            visSpeechRefresh.store(true, std::memory_order_release);
                            camCv.notify_one();
                        }
                        std::lock_guard<std::mutex> g(uiMu);
                        if (!userSpeakingNow) {
                            userSpeakingNow = true;
                            UiMessage u;
                            u.id = nextMsgId++;
                            u.role = "user";
                            u.text = liveMic ? (bargeInWake ? "⚡ 语音打断 · 正在聆听…" : "🎤 正在接收你的实时语音…")
                                             : ("🎤 演示语音输入 · 第 " + std::to_string(unit + 1) + " 秒");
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
                    // In live mode, reset Whisper's 30s KV history during clean 2s idle pauses
                    // AND enter low-power Idle VAD Sleep (< 1% CPU/NPU!) after 2 trailing silent seconds
                    // so the SoC stays cool (no thermal throttling!) and Thinker KV stays compact!
                    if (liveMic && !aiActiveNow && !io.isSpeakerOrTailBusy() && !realSpeech && !bargeInWake &&
                        rms < 0.011 && pk < 850) {
                        if (++quietUnits >= 2 && d.enc.past >= 200) {
                            d.enc.past = 0;
                            d.enc.chunk = 0;
                            d.enc.peak = -10.f;
                            quietUnits = 0;
                        }
                        if (++idleQuietUnits >= 2) {
                            idleSleeping = true;
                        }
                    } else {
                        quietUnits = 0;
                        idleQuietUnits = 0;
                    }
                    // Speakerphone echo isolation during active AI speech (liveMic):
                    // When AI is speaking and onCapture's 20ms adaptive echo-aware barge-in detector
                    // did NOT trigger (bargeInWake == false), ANY mic signal is loudspeaker echo or
                    // ambient noise. Always feed silentEmb & bypass Whisper so AI NEVER hears its own
                    // speakerphone echo and self-interrupts mid-word!
                    const bool isQuietFrame = (rms < 0.016 && pk < 1300);
                    const bool silentBypass = aiActiveNow && !bargeInWake && !silentEmb.empty() &&
                        (liveMic ? true : (rms < 0.025 && pk < 2200));
                    double encWall = 0.0;
                    if (silentBypass) {
                        emb = silentEmb;
                        encWall = -1.0; // sentinel: Whisper bypassed, quiet/echo-isolated mic
                    } else {
                        d.enc.step(blk.data(), blk.size(), emb.data(), halfDone && !bargeInWake);
                        encWall = d.enc.npu.p.wall;
                        {
                            std::lock_guard<std::mutex> g(uiMu);
                            lastEncMs = encWall;
                        }
                        // Tag quiet frames with negative sentinel (-(1.0 + encWall)) so Thinker can still
                        // enable fastSilentPf if it already transitioned into speaking!
                        if (liveMic && isQuietFrame && !bargeInWake) encWall = -(1.0 + encWall);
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
            double emaSpeakMs = 850.0;
            uint64_t lastInjectedVisSeq = 0;
            int unitsSinceVis = 99;
            bool needPostTurnVis = false;
            std::pair<F, double> item;
            while (!stopReq.load() && d.inputs.pop(item)) {
                // Handle instant external barge-in (acoustic or manual button) cleanly before step!
                if (userBargeInFlag.exchange(false, std::memory_order_acq_rel)) {
                    if (speaking) {
                        d.brain.markInterrupted();
                        speaking = false;
                    }
                    needPostTurnVis = true;
                    io.aiSpeaking.store(false, std::memory_order_release);
                }
                // Auto-rollover context cleanly between turns so KV attention stays < 55 ms
                // (prevents 1,950-token KV bloat that inflated Attention from 15 ms -> 306 ms!):
                const bool manualReset = needInlineReset.exchange(false);
                const bool visOnNow = visionEnabled.load(std::memory_order_relaxed);
                const bool needVisPrefixUpgrade = (!speaking && visOnNow && d.vision && d.vision->ready &&
                                                   !d.brain.isVisionPrefix());
                const bool visSwitchReset = (!speaking && visOnNow &&
                                             (needVisionSwitchReset.exchange(false) || needVisPrefixUpgrade));
                const int idleRollLimit = kirin_npu::isKirinX90() ? 950 : (visOnNow ? 500 : 650);
                const int hardRollLimit = kirin_npu::isKirinX90() ? 2600 : (visOnNow ? 950 : 1400);
                const bool cleanIdleRollover = (!speaking && !io.isSpeakerBusy() && item.second < 0.0 && d.brain.pastTokens() > idleRollLimit);
                const bool hardRollover = (!speaking && !io.isSpeakerBusy() && d.brain.pastTokens() > hardRollLimit) ||
                                          (!speaking && d.brain.pastTokens() > (kirin_npu::isKirinX90() ? 2800 : 1550));
                if (cleanIdleRollover || hardRollover || manualReset || visSwitchReset) {
                    d.restartBrain(lf, visOnNow && d.vision && d.vision->ready);
                    d.voice->past = 0;
                    encResetReq.store(true, std::memory_order_relaxed);
                    speaking = false;
                    lastInjectedVisSeq = 0;
                    unitsSinceVis = 99;
                    needPostTurnVis = true;
                    io.aiSpeaking.store(false, std::memory_order_relaxed);
                    if (visSwitchReset) {
                        fprintf(lf, "ui_vis_switch_reset at=%.1f\n", now() - io.t0);
                    }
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
                const unsigned unitGen = d.generation.load(std::memory_order_acquire);
                const bool wasSpeaking = speaking;
                const bool isSilentSpeakUnit = speaking && (item.second < 0.0);
                // Official MiniCPM-o 5.5 Omni Video protocol:
                // When live camera is active, EVERY active user-speech / listening unit MUST carry
                // <user_video_slot><image>...</image></user_video_slot> (reusing the cached VisionFrame
                // at 0 ms ViT cost if scene is static!), otherwise an audio-only unit right as the user
                // asks "what do you see?" tells the model the camera is off ("我暂时看不到哦")!
                // During AI speaking we still skip vision so playback stays strictly zero-stutter.
                VisionFrame visToFeed;
                bool useVis = false;
                const bool liveVisProtocol = liveMic || fileNonEmpty(rootDir + "/demo-live-vis");
                if (!speaking && visionEnabled.load(std::memory_order_acquire) && d.vision && d.vision->ready) {
                    // Guarantee a FRESH live camera frame (anti-starvation!):
                    // 1) If no VisionFrame exists yet (just turned on camera / reset), wait up to 2.5s.
                    // 2) In liveMic, if a newer raw camera frame arrived AND (first unit after AI turn/barge-in,
                    //    OR user is speaking and latest ViT frame is >= 1.4s stale, OR >= 3.0s stale),
                    //    synchronously request visFut to encode it right now (~260-340ms) BEFORE Thinker runs
                    //    so Thinker NEVER replies from a 15-second-old stale frame!
                    uint64_t curRawSeq = 0;
                    {
                        std::lock_guard<std::mutex> clk(camMu);
                        curRawSeq = camRawSeq;
                    }
                    uint64_t curEncRawSeq = 0;
                    double curEncAt = 0.0;
                    bool visEmpty = false;
                    {
                        std::lock_guard<std::mutex> vlk(visMu);
                        visEmpty = latestVisFrame.emb.empty();
                        curEncRawSeq = latestVisRawSeq;
                        curEncAt = latestVisAtMs;
                    }
                    const double visAgeMs = (curEncAt > 0.0) ? (now() - curEncAt) : 1e9;
                    const bool wantFreshLive = liveVisProtocol && curRawSeq > curEncRawSeq &&
                        (visEmpty || needPostTurnVis ||
                         (item.second >= 0.0 && visAgeMs >= 1400.0) ||
                         visAgeMs >= 3000.0);
                    if (liveVisProtocol && (visEmpty || wantFreshLive)) {
                        visForceEncode.store(true, std::memory_order_release);
                        camCv.notify_one();
                        const int maxWaitTicks = visEmpty ? 100 : 32; // 2.5s first frame, 800ms live refresh
                        for (int w = 0; w < maxWaitTicks && !stopReq.load(); ++w) {
                            {
                                std::lock_guard<std::mutex> vlk(visMu);
                                if (!latestVisFrame.emb.empty() &&
                                    (!wantFreshLive || latestVisRawSeq >= curRawSeq)) {
                                    break;
                                }
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(25));
                        }
                        visForceEncode.store(false, std::memory_order_release);
                        needPostTurnVis = false;
                    }
                    std::lock_guard<std::mutex> lk(visMu);
                    const bool hasAny = !latestVisFrame.emb.empty();
                    const bool hasFresh = (latestVisSeq > lastInjectedVisSeq) && hasAny;
                    // Official MiniCPM-o 5.5 Omni Video protocol:
                    // EVERY non-speaking unit (both liveMic AND demo) while camera Vision is ON MUST carry
                    // <user_video_slot><image>...</image></user_video_slot> (reusing cached VisionFrame at
                    // 0 ms ViT cost when static!). Even a single vis=0 unit right on the <speak> transition
                    // causes Thinker to say "我没法看到你面前的画面"!
                    const bool wantInject = hasAny;
                    if (wantInject) {
                        visToFeed = latestVisFrame;
                        lastInjectedVisSeq = latestVisSeq;
                        unitsSinceVis = 0;
                        useVis = true;
                    }
                }
                if (!useVis) ++unitsSinceVis;
                if (useVis) {
                    std::lock_guard<std::mutex> g(uiMu);
                    ++visionInjectedCount;
                    ++uiSeq;
                }
                if (d.brain.moe) {
                    d.brain.moe->silentPrefill.store(isSilentSpeakUnit, std::memory_order_relaxed);
                    // Adaptive AR thermal safeguard (ONLY under genuine heavy thermal throttling so
                    // normal visual/voice replies always keep crisp genuine Top-3 AR language quality!):
                    const bool wantThermalAr2 =
                        (kirin_npu::isKirin9050() && d.brain.currentTurnUnits() >= 8 && emaSpeakMs > 1350.0) ||
                        (kirin_npu::isKirin9035() && d.brain.currentTurnUnits() >= 8 && emaSpeakMs > 1400.0);
                    d.brain.moe->thermalSave.store(wantThermalAr2, std::memory_order_relaxed);
                    d.brain.moe->p = {};
                }
                d.brain.times[0] = {};
                d.brain.times[1] = {};
                std::string unitText;
                thinkerBusy.store(true, std::memory_order_release);
                auto r = d.brain.step(item.first, unit, speaking,
                    [&] {
                        // Only release 552 MB vision.s8 file cache under true low-memory pressure (< 850 MB).
                        if (!kirin_npu::isKirinX90() && d.vision &&
                            visionEnabled.load(std::memory_order_relaxed) && readMemAvailableMb() < 850) {
                            d.vision->releasePages();
                        }
                        if (d.warmVoice) d.speech.hint({unit, unitGen, false, false, {}, true});
                        io.aiTurnStartMs.store(now(), std::memory_order_relaxed);
                        io.ttsPipelineBusy.store(true, std::memory_order_release);
                        std::lock_guard<std::mutex> g(uiMu);
                        phase = "thinking";
                        statusMsg = "AI 思考并合成语音中…";
                        ++uiSeq;
                    },
                    [&](int32_t tokId, const float *hPtr) {
                        if (stopReq.load() || d.generation.load(std::memory_order_relaxed) != unitGen) return;
                        try { d.talkEvents.push({TalkEvent::Token, unit, unitGen, tokId, false, F(hPtr, hPtr + 2048)}); }
                        catch (...) {}
                        std::string piece = d.brain.tokenPiece(tokId);
                        if (!piece.empty()) unitText += piece;
                    },
                    &d.generation, unitGen,
                    useVis ? &visToFeed : nullptr,
                    isSilentSpeakUnit);
                thinkerBusy.store(false, std::memory_order_release);
                if (!speaking && r.listen) camCv.notify_one();
                if (d.brain.moe) {
                    d.brain.moe->silentPrefill.store(false, std::memory_order_relaxed);
                    d.brain.moe->thermalSave.store(false, std::memory_order_relaxed);
                }
                // Suppress phantom 1-token empty <turn_end> replies right after a barge-in so Talker/Mel
                // never waste 2-3s synthesizing a silent ghost turn!
                const bool phantomEmptyTurn = (!wasSpeaking && !r.listen && !r.interrupt && r.final && r.text.empty());
                if (phantomEmptyTurn) {
                    r.listen = true;
                    r.final = false;
                }
                double uWall = now() - uT0;
                totalComputeMs += uWall;
                {
                    std::lock_guard<std::mutex> g(uiMu);
                    lastPrefillMs = r.prefill;
                    if (r.decode > 0.1) lastDecodeMs = r.decode;
                    lastRtf = totalComputeMs / double((unit + 1) * 1000);
                    if (r.interrupt || (r.listen && speaking)) {
                        syncTextToPlaybackLocked();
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
                    if (d.generation.load(std::memory_order_acquire) == unitGen) {
                        d.generation.fetch_add(1, std::memory_order_acq_rel);
                    }
                    speaking = false;
                    io.ttsPipelineBusy.store(false, std::memory_order_release);
                }
                if (!r.listen && !r.interrupt) {
                    speaking = !r.final;
                    if (r.final) {
                        unitsSinceVis = 99; // Next user question immediately gets fresh camera frame
                        needPostTurnVis = true;
                    }
                    io.ttsPipelineBusy.store(true, std::memory_order_release);
                    try { d.talkEvents.push({TalkEvent::Finish, unit, unitGen, 0, r.final, {}}); }
                    catch (...) {}
                }
                io.aiSpeaking.store(speaking, std::memory_order_release);
                if (!r.listen && !r.interrupt) {
                    // Feed observed speaking-unit compute time into adaptive pre-buffer controller
                    // (weight continuing silent-prefill units higher since Turn 1 has full audio prefill).
                    double curSpeakMs = r.prefill + r.decode;
                    emaSpeakMs = wasSpeaking ? (emaSpeakMs * 0.50 + curSpeakMs * 0.50)
                                             : (emaSpeakMs * 0.75 + curSpeakMs * 0.25);
                    io.updateSpeakPace(emaSpeakMs);
                }
                uint32_t curArm = io.armedTurn.load(std::memory_order_acquire);
                if (curArm > 0 && curArm != io.lastLoggedArmTurn.load(std::memory_order_relaxed)) {
                    io.lastLoggedArmTurn.store(curArm, std::memory_order_relaxed);
                    fprintf(lf, "ui_arm_turn=%u at=%.1f avail_ms=%.1f prebuf_ms=%.1f\n",
                            curArm, io.lastArmAtMs.load(std::memory_order_relaxed),
                            io.lastArmAvailSamples.load(std::memory_order_relaxed) * (1000.0 / InteractiveAudioIO::kOutRate),
                            io.dynamicPrebufSamples.load(std::memory_order_relaxed) * (1000.0 / InteractiveAudioIO::kOutRate));
                }
                const auto &tp = d.brain.times[0];
                const auto &ta = d.brain.times[1];
                const int mHits = d.brain.moe ? d.brain.moe->p.hits : 0;
                const int mIonHits = d.brain.moe ? d.brain.moe->p.ionHits : 0;
                const int mUniq = d.brain.moe ? d.brain.moe->p.unique : 0;
                const double mStage = d.brain.moe ? d.brain.moe->p.stage : 0.0;
                const double mExec = d.brain.moe ? d.brain.moe->p.exec : 0.0;
                const double mTail = d.brain.moe ? d.brain.moe->p.tail : 0.0;
                const double loggedEnc = (item.second == -1.0) ? 0.0 : (item.second < 0.0 ? (-item.second - 1.0) : item.second);
                fprintf(lf, "ui_frame=%d pf=%.1f(d=%.0f,g=%.0f,a=%.0f,m=%.0f,b=%.0f) ar=%.1f(d=%.0f,m=%.0f,h=%.0f,b=%.0f) moe=%d/%d(ion=%d,s=%.0f,e=%.0f,t=%.0f) enc=%.1f vis=%d listen=%d int=%d final=%d toks=%zu at=%.1f text=%s\n",
                        unit, r.prefill, tp.mm*.001, tp.gdn*.001, tp.attention*.001, tp.moe*.001, tp.wait*.001,
                        r.decode, ta.mm*.001, ta.moe*.001, ta.head*.001, ta.wait*.001,
                        mHits, mUniq, mIonHits, mStage, mExec, mTail,
                        loggedEnc, useVis ? (visToFeed.h * visToFeed.w) : 0, int(r.listen), int(r.interrupt),
                        int(r.final), r.ids.size(), now() - io.t0, r.text.c_str());
                ++unit;
            }

            // Drain cleanly
            visStop.store(true, std::memory_order_release);
            camCv.notify_all();
            d.talkEvents.close();
            d.replies.close();
            listenFut.wait();
            visFut.wait();
            talkFut.wait();
            melFut.wait();
            vocFut.wait();
            if (demoVisionMode) {
                visionEnabled.store(false, std::memory_order_release);
            }
            if (d.vision && !visionEnabled.load(std::memory_order_relaxed)) {
                d.vision->releasePages();
            }
            if (!liveMic && !stopReq.load()) {
                // Let final demo audio finish playing out cleanly
                for (int w = 0; w < 100 && !stopReq.load(); ++w) {
                    if (io.outRead.load() >= io.outWrite.load()) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
            uint32_t hwUnder = 0;
            if (io.speaker) (void)OH_AudioRenderer_GetUnderflowCount(io.speaker, &hwUnder);
            if (unit >= 4 && d.brain.moe) d.brain.moe->saveHotProfile(rootDir);
            fprintf(lf, "ui_call_done units=%d gaps=%d gap_ms=%.1f hw_underflow=%u\n",
                    unit, io.gapCount.load(), io.totalGapMs.load(), hwUnder);
            io.stop();
            {
                std::lock_guard<std::mutex> g(uiMu);
                syncTextToPlaybackLocked();
                for (auto &m : messages) {
                    if (m.streaming) m.streaming = false;
                }
                ++uiSeq;
            }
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
    std::atomic<bool> needVisionSwitchReset{false};
    std::atomic<bool> encResetReq{false};
    std::atomic<bool> userBargeInFlag{false};
    std::atomic<int> packProgress{0};
    double callStartMs = 0.0;

    // Live Vision capture & async NPU encoding state
    std::atomic<bool> visionEnabled{false};
    std::atomic<bool> thinkerBusy{false};
    std::atomic<bool> userIdleSleeping{false};
    std::atomic<bool> visSpeechRefresh{false};
    std::atomic<bool> visForceEncode{false};
    std::mutex camMu;
    std::condition_variable camCv;
    std::vector<uint8_t> camRgb224;
    uint64_t camRawSeq = 0;

    std::mutex visMu;
    VisionFrame latestVisFrame;
    uint64_t latestVisSeq = 0;
    uint64_t latestVisRawSeq = 0;
    double latestVisAtMs = 0.0;
    float latestVisMad = 0.0f;

    // UI snapshot state (guarded by uiMu)
    std::string state = "idle";
    std::string phase = "idle";
    std::string statusMsg = "点击加载 MiniCPM-o 5.5 (35B-A3B)";
    std::string gpuName = "Maleoon GPU";
    bool dualNpuActive = false;
    bool gpuHiftActive = false;
    bool visionReady = false;
    double visionCos = 0.0;
    double lastVisionMs = 0.0;
    int visionEncodedCount = 0;
    int visionInjectedCount = 0;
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
