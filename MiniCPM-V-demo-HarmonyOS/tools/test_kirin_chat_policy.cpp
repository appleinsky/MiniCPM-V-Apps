// Host C++17 test. Add the pinned ggml-kirin-npu/src to the include path.
#include "../entry/src/main/cpp/kirin_chat_policy.hpp"
#include <cassert>
#include <cstdio>
#include <initializer_list>

int main() {
    using namespace kirin_npu;
    using namespace kirin_chat;
    assert(cpuGroup("1:cpuset:/background\n2:cpu:/top-app\n") == CpuGroup::Normal);
    assert(cpuGroup("2:cpu:/background\n") == CpuGroup::Background);
    assert(cpuGroup("2:cpu:/nap-background") == CpuGroup::NapBackground);
    assert(cpuGroup("1:cpu:/nap-foreground/child\n") == CpuGroup::NapForeground);
    assert(cpuGroup("1:cpu:/nap-backgroundish") == CpuGroup::Normal);
    assert(cpuGroup("2:cpuset:/nap-background") == CpuGroup::Unknown);
    assert(cpuGroup("") == CpuGroup::Unknown);
    const auto & phone = profileFor(KirinSocType::KIRIN_9030_9035);
    const auto & tablet = profileFor(KirinSocType::KIRIN_X90);
    const auto & legacy = profileFor(KirinSocType::KIRIN_9050);
    assert(liveReaders(phone, 17, 48, 48 * 7001) == 6);
    assert(liveReaders(phone, 17, 48, 48 * 7000) == 8);
    assert(liveReaders(phone, 19, 48, 48 * 8000) == 7);
    assert(liveReaders(phone, 16, 48, 48 * 8000) == 8);
    for (int n = 1; n <= 256; ++n) {
        const int active = balancedReaders(n);
        assert((n + active - 1) / active == (n + 7) / 8);
    }
    int balance = 0;
    for (int layer = 0; layer < 40; ++layer) balance += tabletQ2Delta(layer);
    assert(balance == 0);
    for (int layer = 0; layer < 40; ++layer) {
        balance += phoneQ2Delta(layer);
        assert(50 + phone.q2Offset(layer) + phoneQ2Delta(layer) > 0);
    }
    assert(balance == 0);
    int digits[] = {10,11,12,13,14,15,16,17,18,19};
    int32_t draft[6] = {};
    assert(literalDraft({9,10,10,12,13,14,15,20}, digits, 6, 10, 6, draft) == 5);
    assert(draft[0] == 10 && draft[4] == 15 && draft[5] == 0);
    assert(!literalDraft({10,11,12,13,14}, digits, 4, 10, 6, draft));
    assert(!literalDraft({10,11,12,13}, digits, 4, 11, 6, draft));
    assert(!literalDraft({10,11,12,13}, digits, 4, 10, 3, draft));
    assert(!literalDraft({10,11,12,13,9,10,14,15,16}, digits, 4, 10, 6, draft));
    assert(!literalDraft({10,11,12,13}, digits, -1, 10, 6, draft));
    assert(literalDraft({10,11,12,13,9,10,14,15,16}, digits, 4, 10, 6, draft, 4) == 3);
    assert(draft[0] == 14 && draft[2] == 16);
    assert(!literalDraft({10,11,12,13}, digits, 4, 10, 6, draft, 7));
    assert(trimLateRead(2.6, 9, 4));
    assert(!trimLateRead(2.5, 9, 4));
    assert(!trimLateRead(3.1, 8, 4));
    assert(liveReaders(phone, 19, 64, 64 * 5400) == 10);
    assert(liveReaders(phone, 19, 64, 64 * 5900) == 8);
    assert(liveReaders(phone, 21, 64, 64 * 5100) == 8);
    float two[] = {.7f, .57f};
    assert(!trySecond(2, two, 1.6f, .05f, false));
    two[1] = .66f;
    assert(trySecond(2, two, 1.6f, .05f, false));
    assert(!trySecond(1, two, 1.6f, .05f, false));
    assert(!trySecond(2, two, 1.6f, .07f, false));
    assert(!trySecond(2, two, 1.6f, .05f, true));
    assert(!trySecond(2, two, 1.4f, .05f, false));
    assert(!guardBackground(false, false));
    assert(guardBackground(false, true));
    assert(guardBackground(true, false));
    assert(guardBackground(true, true));
    assert(cacheNextRole(true, true, false, true, 512, 6, 6, 5));
    assert(!cacheNextRole(true, true, false, false, 512, 6, 6, 5));
    assert(!cacheNextRole(false, true, false, true, 512, 6, 6, 5));
    assert(!cacheNextRole(true, true, false, true, 512, 6, 5, 5));
    assert(!cacheNextRole(true, true, false, true, 512, 6, 6, 4));
    assert(!cacheNextRole(true, true, false, true, 511, 6, 6, 5));
    assert(!cacheNextRole(true, true, true, true, 512, 6, 6, 5));
    assert(retryFirst(.20f, 3, 9, false));
    assert(!retryFirst(.20f, 3, 10, false));
    assert(!retryFirst(.20f, 3, 9, true));
    assert(!retryFirst(.10f, 5, 9, false));
    assert(!alignSuffix(legacy, true, 37, 650, true));
    assert(!alignSuffix(phone, false, 37, 650, true));
    assert(!alignSuffix(phone, true, 0, 650, true));
    assert(!alignSuffix(phone, true, 37, 650, false));
    assert(!alignSuffix(phone, true, 37, 549, true));
    assert(alignSuffix(phone, true, 37, 550, true));
    assert(alignSuffix(tablet, true, 37, 4095, true));
    assert(!alignSuffix(phone, true, 37, 4096, true));
    assert(!canFoldTail(false, 4096*1024, 0));
    assert(!canFoldTail(true, 2304*1024 - 1, 0));
    assert(!canFoldTail(true, 2304*1024, -1));
    assert(!canFoldTail(true, 2304*1024, 448));
    assert(canFoldTail(true, 2304*1024, 447));
    assert(firstColdWave(4, 48, 48 * 5000) == 4);
    assert(firstColdWave(6, 48, 48 * 5001) == 2);
    assert(firstColdWave(6, 47, 47 * 6000) == 6);
    assert(firstColdWave(1, 60, 60 * 6000) == 1);
    assert(!liveTailOverlap(3, 47, 47 * 5000));
    assert(liveTailOverlap(5, 48, 48 * 5200));
    assert(!liveTailOverlap(4, 48, 48 * 5201));
    assert(liveTailOverlap(3, 48, 48 * 8200));
    assert(!liveTailOverlap(3, 48, 48 * 8201));
    assert(livePrefetchCap(13, 47, 47 * 7000) == 10);
    assert(livePrefetchCap(13, 48, 48 * 5001) == 6);
    assert(livePrefetchCap(13, 48, 48 * 5600) == 6);
    assert(livePrefetchCap(13, 48, 48 * 6800) == 6);
    assert(livePrefetchCap(13, 48, 48 * 6801) == 6);
    assert(livePrefetchCap(13, 48, 48 * 8200) == 6);
    assert(livePrefetchCap(13, 48, 48 * 8201) == 6);
    assert(livePrefetchCap(2, 48, 48 * 7601) == 2);
    assert(livePrefetchCap(13, 48, 48 * 9500) == 6);
    assert(livePrefetchCap(13, 48, 48 * 9501) == 4);
    assert(recoveryEnd(true, true, 22, 1) == 26);
    assert(recoveryEnd(true, true, 22, 2) == 30);
    assert(recoveryEnd(true, false, 22, 1) == 22);
    assert(recoveryEnd(false, true, 22, 1) == 22);
    assert(repeatedLead(3, 2, true, false));
    assert(!repeatedLead(3, 1, true, false));
    assert(!repeatedLead(5, 4, false, false));
    assert(repeatedLead(9, 4, false, true));
    assert(!repeatedLead(9, 3, false, true));
    assert(liveReaders(phone, 17, 64, 64 * 5500) == 9);
    assert(liveReaders(phone, 17, 64, 64 * 5501) == 8);
    assert(!fuseInject(phone, 124));
    assert(fuseInject(phone, 128));
    assert(!fuseInject(phone, 631));
    assert(fuseInject(phone, 632));
    assert(!fuseInject(tablet, 632));
    assert(!fuseInject(legacy, 512));
    assert(tabletWindow(6144*1024-1) == 96);
    assert(tabletWindow(6144*1024) == 116);
    assert(tabletWindow(7168*1024) == 124);
    assert(historyWidth(7, false, false) == 2);
    assert(historyWidth(7, true, false) == 4);
    assert(historyWidth(3, true, false) == 3);
    assert(historyWidth(7, true, true) == 1);
    const float p3[] = {.90f, .80f, .80f};
    assert(probePhonePair(.22f, 4, 10, false));
    assert(!probePhonePair(.22f, 3, 10, false));
    assert(!probePhonePair(.22f, 4, 10, true));
    assert(!probePhonePair(.21f, 4, 10, false));
    assert(probeTabletTail(.8f, .6f, 2, 1, false));
    assert(!probeTabletTail(.8f, .6f, 2, 1, true));
    assert(!probeTabletTail(.8f, .6f, 3, 1, false));
    assert(!probeTabletTail(.8f, .6f, 1, 1, false));
    assert(!probeTabletTail(.7f, .6f, 4, 3, false));
    assert(!replayDue(false, 19, 9, false, true));
    assert(replayDue(false, 20, 9, false, true));
    assert(!replayDue(false, 20, 1, false, true));
    assert(!replayDue(false, 20, 9, false));
    assert(lightResidentTail(8, 6, .07f, 1.f));
    assert(!lightResidentTail(8, 8, .07f, 1.f));
    assert(!lightResidentTail(7, 6, .07f, 1.f));
    assert(!lightResidentTail(8, 6, .09f, 1.f));
    assert(!lightResidentTail(8, 6, .0f, 1.f));
    assert(tabletWidth(1, nullptr, 0, 0) == 1);
    assert(tabletWidth(3, p3, 2, 6) == 1);
    assert(tabletWidth(3, p3, 3, 6) == 2);
    assert(tabletMidGroup(0xffu, 4));
    assert(tabletMidGroup(0xf0u, 4));
    assert(!tabletMidGroup(0x7fu, 4));
    assert(!tabletMidGroup(0x1ffu, 4));
    assert(!tabletMidGroup(0xffu, 3));
    assert(!tabletMidGroup(0x0eu, 4));
    assert(longReview(true, 3, 3, true, 96, 6));
    assert(!longReview(false, 3, 3, true, 96, 6));
    assert(!longReview(true, 3, 2, true, 96, 6));
    assert(!longReview(true, 3, 3, false, 96, 6));
    assert(!longReview(true, 3, 3, true, 95, 6));
    assert(!longReview(true, 3, 3, true, 96, 5));
    assert(!longReview(true, 4, 4, true, 196, 15));
    assert(backgroundReview(true, true, 2, 6));
    assert(!backgroundReview(true, true, 3, 6));
    assert(!backgroundReview(false, true, 2, 6));
    assert(!backgroundReview(true, true, 2, 5));
    const float spare[] = { .85f, .64f };
    assert(tabletWidth(2, spare, 5, 10, 3, 2) == 2);
    assert(tabletWidth(2, spare, 5, 10, 3, 2, true) == 1);
    assert(tabletWidth(2, spare, 5, 10, 2, 2) == 1);
    assert(tabletWidth(2, spare, 5, 10, 3, 1) == 1);
    assert(tabletWidth(2, spare, 2, 5, 3, 3) == 1);
    for (int n = 1; n <= 64; ++n) {
        assert(moeJobRows(false, 0, n) == n);
        assert(moeJobRows(true, 1, n) == n);
        assert(moeJobRows(true, 2, n) == std::min(n, 12));
        assert(moeJobRows(false, 2, n) == n);
        int seen = 0;
        int step = moeJobRows(true, 0, n);
        assert(step == std::min(12, n));
        for (int off = 0; off < n; off += step) {
            assert(off == seen && off % 12 == 0);
            seen += std::min(step, n - off);
        }
        assert(seen == n);
    }
    assert(!suffixWeight(383) && suffixWeight(384) == 2 && suffixWeight(632) == 3 && suffixWeight(1592) == 4);
    assert(carryBonus(383) == 0 && carryBonus(384) == 12);
    assert(carryBonus(632) == 19 && carryBonus(1592) == 32);
    WaveFeedback feedback;
    feedback.observe(10, 0);
    feedback.observe(10, 0);
    assert(feedback.bias == 0);
    feedback.observe(10, 0);
    assert(feedback.bias == 2);
    for (int i = 0; i < 30; ++i) feedback.observe(10, 0);
    assert(feedback.bias == 5);
    for (int i = 0; i < 30; ++i) feedback.observe(10, 5);
    assert(feedback.bias == -4);
    feedback = {};
    for (int i = 0; i < 12; ++i) feedback.observe(10, .7);
    assert(feedback.bias == 0);
    assert(extraReview(true, true, 2, true, 6));
    assert(!extraReview(true, true, 3, true, 24));
    assert(!extraReview(false, true, 2, true, 24));
    assert(!extraReview(true, true, 2, false, 24));
    assert(!extraReview(true, true, 2, true, 5));
    assert(liveReaders(phone, 10, 64, 64 * 6100) == 10);
    assert(liveReaders(phone, 10, 64, 64 * 6300) == 8);
    assert(liveReaders(phone, 20, 64, 64 * 5100) == 10);
    assert(rearmStop(true, false, true, 1, 96));
    assert(rearmStop(true, true, false, 1, 26));
    assert(!rearmStop(false, true, true, 1, 96));
    assert(!rearmStop(true, false, false, 1, 96));
    assert(!rearmStop(true, true, true, 2, 96));
    assert(!rearmStop(true, true, true, 1, 1));
    assert(liveWindow(phone, true, 127, 3072) == 18);
    assert(liveWindow(phone, true, 128, 3072) == 18);
    assert(liveWindow(phone, true, 127, 3071) == 18);
    assert(liveWindow(phone, true, 0, 2560) == 18);
    for (int n = 0; n <= 64; ++n) {
        assert(replayDue(false, n, 10, false) == (n >= 36));
        assert(replayDue(false, n, 10, true) == (n >= 12));
        assert(replayDue(true, n, 10, false) == (n >= 11));
        assert(replayDue(true, n, 10, true) == (n >= 9));
        assert(!replayDue(true, n, 1, true));
    }
    assert(liveWindow(phone, true, 0, 2784) == 18);
    assert(liveWindow(phone, true, 192, 2688) == 14);
    assert(liveWindow(tablet, true, 0, 2800) == 6);
    assert(liveWindow(tablet, true, 256, 4096) == 0);
    assert(liveWindow(tablet, false, 0, 4096) == 0);
    assert(liveWindow(legacy, true, 0, 4096) == 0);
    for (int n = 1; n <= 4096; ++n) {
        assert(!foldFinalTile(false, n));
        assert(foldFinalTile(true, n) == (n > 512 && n <= 640));
        for (const auto * hw : {&phone, &tablet, &legacy}) {
            for (bool pp : {false, true}) {
                const auto before = hw->moeBudget(n, pp);
                const auto now = prefillBudget(*hw, n, pp);
                assert(splitTabletTail(*hw, true, n) == (hw == &tablet && n >= 608 && n <= 640));
                assert(!splitTabletTail(*hw, false, n));
                const bool extra = hw == &phone && pp && n >= 384 && before.waves;
                assert(now.waves == std::min(6, before.waves + (extra ? 1 : 0)));
                assert(now.maxExperts == before.maxExperts && now.maxExperts <= 32);
                assert(now.percent >= 0 && now.percent <= 100);
                if (hw == &phone && pp && n >= 384 && before.waves)
                    assert(now.percent == (n >= 512 ? 75 : 68));
                if (hw == &legacy || !pp || n < 384) {
                    assert(now.percent == before.percent && now.minTokens == before.minTokens);
                }
            }
        }
    }
    for (const auto * hw : {&phone, &tablet, &legacy}) {
        for (int n = 1; n <= 16; ++n) {
            int prior = hw->coldWave(2, n, false, 6);
            assert(coldBatch(*hw, 2, n, false, 6, true, true) == prior);
            assert(coldBatch(*hw, 2, n, false, 6, false, false) == prior);
            assert(coldBatch(*hw, 2, n, true, 6, true, false) == 6);
            assert(coldBatch(*hw, 2, n, false, 6, true, false) ==
                ((hw == &phone && n >= 3 && n < 6) ? 2 : prior));
        }
    }
    for (auto hw : {&phone, &tablet, &legacy}) {
        for (int n = 0; n <= 256; ++n) {
            const int readers = liveReaders(*hw, n, 64, 64 * 4000);
            assert(readers >= 8 && readers <= readerSlots(*hw));
            const int saturated = liveReaders(*hw, n, 64, 64 * 9000);
            assert(saturated == (hw->liveReadLimit ? balancedReaders(n) : 8));
            assert(saturated >= 6 && saturated <= 8);
            assert((n + saturated - 1) / saturated == (n + 7) / 8);
            if (hw == &legacy) assert(readers == 8);
            if (hw == &tablet) assert(readers == (n == 9 || n == 10 ? n : 8));
            if (hw == &phone && n > 8 && n <= 12) assert(readers == n);
        }
    }
    const std::vector<int32_t> reply = {91,1,2,3,4,5,6,7,8,9};
    const std::vector<int32_t> earlier = {0,1,2,3,4,5,6,7,8,9,10};
    assert(reusedSuffix(reply, earlier, {}));
    assert(!reusedSuffix(reply, earlier, earlier));
    assert(!reusedSuffix({1,2,3,4,5,6,7,8}, earlier, {}));
    assert(!reusedSuffix(reply, {1,2,3,4,0,5,6,7,8,9}, {}));
    assert(retainedSlots(phone, true, 512, 0, 3000) == 28);
    assert(retainedSlots(phone, true, 512, 191, 2879) == 24);
    assert(retainedSlots(phone, true, 512, 192, 2880) == 24);
    assert(retainedSlots(phone, true, 512, 256, 2880) == 24);
    assert(retainedSlots(phone, true, 512, 352, 2880) == 18);
    assert(retainedSlots(phone, true, 512, 256, 2815) == 18);
    assert(phoneWindow(6144*1024-1) == 94);
    assert(phoneWindow(6144*1024) == 98);
    assert(retainedSlots(phone, true, 511, 0, 3000) == 18);
    assert(retainedSlots(phone, true, 512, 384, 3000) == 12);
    assert(retainedSlots(phone, true, 512, 640, 2700) == 8);
    assert(retainedSlots(phone, true, 512, 640, 2100) == 0);
    assert(retainedSlots(phone, true, 512, 896, 3000) == 0);
    assert(retainedSlots(tablet, true, 1024, 0, 3000) == liveWindow(tablet, true, 0, 3000));
    float paired[] = {.9f, .64f};
    assert(chatVerify(tablet, 2, paired, 1.5f, false, true) == 2);
    assert(chatVerify(tablet, 2, paired, 1.5f, false, false) == 2);
    paired[1] = .95f;
    assert(chatVerify(tablet, 2, paired, 1.5f, false, true) == 2);
    assert(chatVerify(tablet, 0, nullptr, 1.4f, false, true) == 0);
    float proposal[] = {.27f, .99f};
    assert(chatVerify(tablet, 1, proposal, 1.2f, false, true) == 0);
    assert(chatVerify(tablet, 1, proposal, 1.35f, false, true) == 1);
    assert(chatVerify(tablet, 1, proposal, 1.4f, false, true) == 1);
    assert(chatVerify(tablet, 1, proposal, 1.4f, true, true) == 0);
    assert(chatVerify(tablet, 1, proposal, 1.4f, false, false) == 0);
    assert(chatVerify(phone, 1, proposal, 1.4f, false, true) == phone.verifyDrafts(1, proposal, 1.4f, false));
    puts("PASS prefix, memory, tile and device budget boundaries");
}
