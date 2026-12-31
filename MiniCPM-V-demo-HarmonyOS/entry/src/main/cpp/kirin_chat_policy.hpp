#pragma once

#include "kirin_device_profile.hpp"
#include <algorithm>
#include <vector>
#include <cstring>

namespace kirin_chat {

// The caller has already excluded finished punctuation and numeric turns.
// History includes turn separators, so a match cannot span two replies.
inline bool reusedSuffix(const std::vector<int32_t> & generated, const std::vector<int32_t> & history,
                         const std::vector<int32_t> & request) {
    constexpr size_t n = 9;
    if (generated.size() < n || history.size() < n) return false;
    const auto first = generated.end() - n;
    return std::search(history.begin(), history.end(), first, generated.end()) != history.end() &&
           std::search(request.begin(), request.end(), first, generated.end()) == request.end();
}

// Keep a real nap transition distinct from plain background scheduling.
// A frozen process cannot take samples. Report that separately on the host.
enum class CpuGroup { Normal, Background, NapForeground, NapBackground, Unknown };

inline CpuGroup cpuGroup(const char * groups) {
    const char * cpu = std::strstr(groups, ":cpu:");
    if (!cpu) return CpuGroup::Unknown;
    cpu += 5;
    auto named = [cpu](const char * name) {
        const size_t n = std::strlen(name);
        return !std::strncmp(cpu, name, n) &&
               (!cpu[n] || cpu[n] == '\n' || cpu[n] == '/');
    };
    if (named("/nap-background")) return CpuGroup::NapBackground;
    if (named("/nap-foreground")) return CpuGroup::NapForeground;
    if (named("/background")) return CpuGroup::Background;
    return CpuGroup::Normal;
}

// The first rescue can arm a second replay. See extraReview for the
// bounded extension on a still-open X90 LES2 clause.
// Never checkpoint an EOS or the last available output token.
inline bool rearmStop(bool rolling, bool unfinished, bool tabletLes, int rescues, int remaining) {
    return rolling && rescues == 1 && remaining > 1 && (unfinished || tabletLes);
}

// A long unpunctuated answer can otherwise force many more rows of
// full routing on a single stop than on an ordinary speculative block.
inline bool replayDue(bool tabletTop8, int suffix, int remaining, bool complete,
                      bool phoneLes = false) {
    // Leave room to retry on a real stop, even on long unpunctuated lists.
    if (phoneLes && remaining > 1 && suffix >= 20) return true;
    if (tabletTop8) return remaining > 1 && (suffix >= 11 || (suffix >= 9 && complete));
    return suffix >= 36 || (suffix >= 12 && complete);
}

// Align work to new rows only on a restored system prefix. Preserve 4K
// checkpoints, incomplete system blocks, live prefixes and the 9050 planner.
inline bool alignSuffix(const kirin_npu::KirinDeviceProfile & hw, bool shared,
                        int cached, int total, bool systemOnly) {
    return hw.aic == 1 && shared && systemOnly && cached > 0 &&
           total < 4096 && total - cached > 512;
}

inline bool canFoldTail(bool aligned, int availableKiB, int swapMiB) {
    return aligned && availableKiB >= 2304 * 1024 && swapMiB >= 0 && swapMiB < 448;
}

inline bool foldFinalTile(bool eligible, int remaining) {
    return eligible && remaining > 512 && remaining <= 640;
}

// Combine small bursts only when demand is fast. The last producer
// wakes the consumer even for an incomplete batch.
inline int coldBatch(const kirin_npu::KirinDeviceProfile & hw, int rows,
                     int misses, bool streaming, int workers, bool decode, bool slow) {
    if (hw.pairColdWave && decode && !streaming && !slow &&
        rows <= 2 && misses >= 3 && misses < 6) return 2;
    return hw.coldWave(rows, misses, streaming, workers);
}

// Start the first CPU wave earlier on a slow live suffix. Later waves
// retain the normal batch size to amortize worker dispatch.
inline int firstColdWave(int batch, unsigned long long reads, unsigned long long micros) {
    return batch >= 4 && reads >= 48 && micros > 5000ULL * reads ? 2 : batch;
}

inline int liveWindow(const kirin_npu::KirinDeviceProfile & hw, bool live,
                      int swap, int availMB) {
    if (!hw.liveSlots)
        return hw.manualDma && live && swap >= 0 && swap < 256 && availMB >= 2800 ? 6 : 0;
    if (swap >= 0 && swap < 192 && availMB >= 2400)
        return live ? (availMB >= 2560 ? 18 : hw.liveSlots) : 8;
    if (live && swap >= 192 && swap < 384 && availMB >= 2688) return 14;
    return live ? hw.liveBudget(swap, availMB) : 0;
}

// Redistribute compressed slots only, in the phone's 94/98-slot decode
// profile. Layer wait times were measured across both chat routes.
inline int phoneQ2Delta(int layer) {
    switch (layer) {
        case 4: return 10;
        case 14: return 8;
        case 1: case 18: return 5;
        case 0: case 22: return 4;
        case 19: case 34: case 20: case 32: case 24: case 30:
        case 33: case 28: case 6: return -4;
        default: return 0;
    }
}

// A later draft is useful only if the preceding one also matches.
// Score against the two verified tokens, never advance on draft scores.
inline bool trySecond(int count, const float * p, float acceptance, float miss, bool pressure) {
    return count >= 2 && !pressure && miss < .065f && acceptance >= 1.45f &&
           p[0] >= .60f && p[0] <= 1.f && p[1] >= .50f && p[1] <= 1.f &&
           p[0] * p[1] >= .445f;
}

// Require a single complete candidate from the current user turn.
// A speculative block always includes the already predicted first digit.
inline int literalDraft(const std::vector<int32_t> & request, const int * digits, int width,
                        int32_t anchor, int block, int32_t * draft, size_t startAt = 0) {
    if (width < 4 || width > block) return 0;
    auto isDigit = [digits](int32_t id) {
        return std::find(digits, digits + 10, id) != digits + 10;
    };
    const int32_t * match = nullptr;
    for (size_t i = startAt; i < request.size();) {
        if (!isDigit(request[i])) { ++i; continue; }
        const size_t start = i;
        while (i < request.size() && isDigit(request[i])) ++i;
        if (i - start != size_t(width) || request[start] != anchor) continue;
        if (match) return 0;
        match = request.data() + start;
    }
    if (!match) return 0;
    std::copy(match + 1, match + width, draft);
    return width - 1;
}

inline bool trimLateRead(double ema, int issued, int useful) {
    return ema >= 2.6 && issued >= 8 && useful * 2 < issued;
}

// Only admit an already proposed X90 Top-8 candidate.
inline int chatVerify(const kirin_npu::KirinDeviceProfile & hw, int count,
                      const float * prob, float acceptance, bool pressure, bool proseTop8) {
    const int keep = hw.verifyDrafts(count, prob, acceptance, pressure);
    if (!hw.manualDma || !proseTop8 || count < 1) return keep;
    // Share the anchor tile for a calibrated first proposal.
    const float first = pressure ? .40f : acceptance < 1.35f ? .29f : .25f;
    if (!keep && prob[0] >= first && prob[0] <= 1.f) return 1;
    return keep;
}

// Extra workers are for live CPU suffixes only. With 9..12 real
// misses, an eight-reader pool otherwise serializes a small second wave.
// Keep the original caps for long prefill, cold start and verification.
inline constexpr int kMaxLiveReaders = 12;
inline int readerSlots(const kirin_npu::KirinDeviceProfile & hw) {
    return hw.liveReadLimit ? kMaxLiveReaders : hw.manualDma ? 10 : 8;
}

// In a saturated short prefill, keep the number of read waves the
// same as an eight-reader burst, but avoid front-loading the queue.
inline int balancedReaders(int misses) {
    const int waves = (misses + 7) / 8;
    return waves <= 1 ? 8 : std::max(6, (misses + waves - 1) / waves);
}

inline int liveReaders(const kirin_npu::KirinDeviceProfile & hw, int misses,
                       unsigned long long reads, unsigned long long micros) {
    if (misses <= 8 || readerSlots(hw) == 8) return 8;
    // A tablet already has eight demand workers. Only widen for
    // a single 9..10-miss burst, never for a saturated storage queue.
    if (hw.manualDma)
        return misses <= 10 && (reads < 48 || micros <= 6800ULL * reads) ? misses : 8;
    if (reads >= 48 && micros > 7000ULL * reads)
        return balancedReaders(misses);
    // Finish one burst of up to twelve reads before another layer
    // arrives. Avoid wider sustained queues on slow storage.
    // For 17..20 true misses, finish in two balanced waves instead
    // of stranding the last one to four reads. Keep the slow-path cap.
    if (misses >= 17 && misses <= 20 && reads >= 48 && micros <= 5500ULL * reads)
        return (misses + 1) / 2;
    if (reads >= 48 && micros > (misses <= 12 ? 6200ULL : 5000ULL) * reads) return 8;
    if (misses <= 12) return misses;
    if (misses <= 16) return 8;
    return misses <= 24 ? (misses + 1) / 2 : 12;
}

// Equal-byte exchange within the X90 Q2 decode window. The early
// layers repeatedly stall longer than the late layers on demand reads.
inline int tabletQ2Delta(int layer) {
    if (layer == 4) return 18;
    if (layer == 1 || layer == 2 || layer == 5 || layer == 14) return 10;
    if (layer == 0 || layer == 18) return 4;
    if (layer >= 32 && layer <= 37) return -7;
    if (layer == 19 || layer == 30) return -6;
    if (layer == 20 || layer == 24 || (layer >= 28 && layer <= 38)) return -2;
    return 0;
}

// Keep the last fragment on the NPU MoE path on the tablet. A single
// folded block is preferable on the phone when the memory guard allows.
inline bool splitTabletTail(const kirin_npu::KirinDeviceProfile & hw, bool aligned, int rows) {
    return aligned && hw.manualDma && rows >= 608 && rows <= 640;
}

// Separate an already long, live history from a new document. Use
// only existing decode slabs, leaving the swap guard in force.
inline int retainedSlots(const kirin_npu::KirinDeviceProfile & hw, bool live,
                         int cached, int swap, int availMB) {
    const int base = liveWindow(hw, live, swap, availMB);
    if (!hw.liveReadLimit || !live || cached < 512 || swap < 0 ||
        swap >= 896 || availMB < 2432) return base;
    // A document can leave inactive pages swapped out. Limit retention
    // to a fraction of the previous window when swap is non-trivial.
    if (swap >= 640) return availMB >= 2624 ? std::max(base, 8) : base;
    if (swap >= 384 || availMB < 2688) return std::max(base, 12);
    // Keep additional existing slabs only with headroom after a long
    // conversation. setDecodePhase also enforces the decode byte cap.
    if (availMB >= 2880 && swap < 192) return std::max(base, 28);
    if (availMB >= 2816 && swap < 352) return std::max(base, 24);
    return std::max(base, swap < 192 ? 24 : 18);
}

// These counters reset each turn. A freezer transition may start and
// finish in /background without ever sampling /nap-background. Preserve
// full routing through wake-up, even before a first suspicious stop.
inline bool guardBackground(bool nap, bool background) {
    return nap || background;
}

// The next user header is constant. It contains no request bytes.
// Only precompute it after an explicit closed answer, within the
// existing output reservation and the current session's live cache.
inline bool cacheNextRole(bool phone, bool adaptive, bool thinking, bool session,
                          int uncached, int width, int emitted, int remaining) {
    return phone && adaptive && !thinking && session && uncached >= 512 &&
           width >= 4 && emitted == width && remaining >= 5;
}

// Only relax paired verification when the current response provides
// evidence of hits. The proposal still has to match the target exactly.
inline bool retryFirst(float p, int hits, int attempts, bool pressure) {
    return !pressure && hits >= 3 && hits * 3 >= attempts &&
           p >= .16f && p <= 1.f;
}

// The native I8MM expert kernel already computes independent groups of
// twelve tokens. Schedule those blocks separately without reordering
// experts during the final reduction. Q2 uses the same descriptor width.
inline int moeJobRows(bool parallel, int tier, int count) {
    return parallel && (tier == 0 || tier == 2) && count > 12 ? 12 : count;
}

// Rank experts already in the prompt bank. The last few rows carry
// dialogue markers and user text, which are rare in a long document.
inline int carryBonus(int rows) {
    // Roughly one average expert's worth of routes, bounded for long blocks.
    return rows < 384 ? 0 : std::min(32, rows / 32);
}

inline int suffixWeight(int rows) {
    return rows < 384 ? 0 : std::min(4, rows / 192);
}

inline bool fuseInject(const kirin_npu::KirinDeviceProfile & hw, int rows) {
    return hw.liveReadLimit && rows >= 128 && rows % 4 == 0;
}

// The extra four Q2 entries per layer cost about 125 MiB. Do not
// change the native tier or the document scratch-bank allocation.
inline int phoneWindow(int availableKiB) {
    return availableKiB >= 6144 * 1024 ? 98 : 94;
}

// Extend only the compressed tier on tablets with spare memory.
inline int tabletWindow(int availableKiB) {
    return availableKiB >= 7168 * 1024 ? 124 : availableKiB >= 6144 * 1024 ? 116 : 96;
}

// New suffix matches often repeat only a heading. Probe before
// expanding. A continued cursor has already passed target verification.
inline int historyWidth(int offered, bool cursor, bool pressure) {
    return std::min(offered, pressure ? 1 : cursor ? 4 : 2);
}

// A speculative second position costs an extra tile. Prefer the paired
// first position when the joint estimate is weak or there is no history.
inline int tabletWidth(int keep, const float * prob, int hits, int tries,
                       int omitted = 0, int matched = 0, bool pressure = false) {
    if (keep < 2) return keep;
    const float pair = prob[0] * prob[1];
    // The final target row of an entirely accepted block scores the
    // first omitted token for free. Never learn from a rejected suffix.
    const bool earned = !pressure && hits >= 3 && hits * 5 >= tries * 2 &&
                        omitted >= 3 && matched * 2 >= omitted;
    const float floor = earned ? .48f : hits * 2 < tries ? .76f : .63f;
    if (!(pair >= floor && pair <= 1.f)) return 1;
    return keep > 2 && pair * prob[2] < .66f ? 2 : keep;
}

// Two rows share an I8MM tile. Only try a borderline first proposal
// on phone LES2 after real hits in this answer. A second draft on X90
// needs conditional evidence from a fully accepted prefix.
inline bool probePhonePair(float p, int hits, int tries, bool pressure) {
    return !pressure && hits >= 3 && hits * 5 >= tries * 2 && p >= .22f && p <= 1.f;
}

inline bool probeTabletTail(float first, float second, int omitted, int matches, bool pressure) {
    return !pressure && omitted >= 2 && 2 * matches >= omitted &&
           first >= .66f && first <= 1.f && second >= .55f && second <= 1.f &&
           first * second >= .47f;
}

// A fully resident LES2 row can have eight experts even though the
// filter guarantees only six. Keep the seven strongest if the weakest
// contributes little. The caller excludes prefill, openings and reviews.
inline bool lightResidentTail(int selected, int minimum, float last, float sum) {
    return selected == 8 && minimum <= 7 && last > 0.f && last <= .08f * sum;
}

// Limit the special case to a mask that contains the entire
// 4..7 group and no faster cores. Other affinities stay unchanged.
inline bool tabletMidGroup(unsigned bits, int start) {
    if (start != 4) return false;
    return (bits >> start) == 15u;
}

// Three separate interrupted clauses in the same long answer can
// exhaust the usual checkpoints. Only reserve one more in that case.
inline bool longReview(bool tabletLes, int rescues, int openStops, bool open,
                       int produced, int remaining) {
    return tabletLes && open && rescues == 3 && openStops >= 3 &&
           produced >= 96 && remaining >= 6;
}

// After two rescues the ordinary recheck may have no checkpoint left.
// Keep one last boundary on a scheduled transition, even if the previous
// replay did not already detect an open clause.
inline bool backgroundReview(bool background, bool rolling, int rescues, int remaining) {
    return background && rolling && rescues == 2 && remaining >= 6;
}

// Local to a single prefill block. Avoid chasing the cost of one
// atypical expert group or a single slow DMA submission.
struct WaveFeedback {
    int bias = 0, samples = 0;
    double cpu = 0, wait = 0;
    void observe(double cpuMs, double waitMs) {
        if (cpuMs <= 0 || waitMs < 0) return;
        cpu += cpuMs;
        wait += waitMs;
        if (++samples < 3) return;
        if (wait > cpu * .10) bias = std::max(-4, bias - 2);
        else if (wait < cpu * .055) bias = std::min(5, bias + 2);
        cpu = wait = 0;
        samples = 0;
    }
};

// Short leading matches need both a prior turn boundary and Chinese
// text. Inside a reply, restrict the shorter match to a repeated heading.
inline bool repeatedLead(int length, int han, bool start, bool heading) {
    return start ? length >= 2 && length <= 5 && han >= 2 :
                   heading && length == 9 && han >= 4;
}

// Keep the full route for the first few tokens after rescuing an open
// clause. Reverting immediately can repeat the same cached stop.
inline int recoveryEnd(bool tabletLes, bool open, int produced, int rescues) {
    return tabletLes && open ? produced + (rescues == 1 ? 4 : 8) : produced;
}

// One predictor can use an idle demand lane near the end of a live
// layer. Never wait for it to finish before releasing the demand wave.
inline bool liveTailOverlap(int remaining, unsigned long long reads, unsigned long long us) {
    if (reads < 48 || remaining <= 2 || remaining > 5) return false;
    return us <= (remaining <= 3 ? 8200ULL : 5200ULL) * reads;
}

inline int livePrefetchCap(int limit, unsigned long long reads, unsigned long long us) {
    if (reads < 48 || us <= 5000ULL * reads) return std::min(limit, 10);
    // A slow first layer otherwise starves all later predictions.
    // The demand barrier still decides when these reads may begin.
    // One low-priority predictor is admitted on the demand tail.
    // Limit its queue separately from the number of active readers.
    return std::min(limit, us > 9500ULL * reads ? 4 : 6);
}

inline bool extraReview(bool tabletLes, bool rolling, int rescues, bool open, int remaining) {
    return tabletLes && rolling && rescues == 2 && open && remaining >= 6;
}

// Keep the hardware limits and use only the existing ping-pong waves.
inline kirin_npu::MoeWaveBudget prefillBudget(const kirin_npu::KirinDeviceProfile & hw,
                                             int rows, bool pingPong) {
    auto b = hw.moeBudget(rows, pingPong);
    if (hw.aic != 1 || !pingPong || rows < 384 || !b.waves) return b;
    if (hw.liveReadLimit) {
        // Extra waves share the same two slots. The original expert
        // limit, not the row budget, often left dense groups on CPU.
        b.waves = std::min(6, b.waves + 1);
        b.percent = rows >= 512 ? 75 : 68;
        b.minTokens = std::min(b.minTokens, 10);
    } else if (hw.manualDma) {
        b.percent = 60;
    }
    return b;
}

} // namespace kirin_chat
