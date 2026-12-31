// Compile on AArch64 with the same +i8mm target as the app. Add the
// generated qwen4-chat directory and pinned Kirin headers to the include path.
#include "kirin_superkernels.hpp"
#include <cstdio>
#include <cstring>

using namespace kirin_npu;
using Exec = Kirin9050MoeLut24Executor;
static unsigned seed = 547;
static unsigned rnd() {
    seed = 1664525u * seed + 1013904223u;
    return seed >> 8;
}
alignas(64) static uint8_t w[524288 + 1024];
alignas(64) static int8_t x[4096];
alignas(64) static float sc[2048], a[4096], b[4096];
int kirin_check_pair_q2() {
    if (!kirin_npu::hasArmI8mm())
        return 3;
    seed = 547;
    for (int n = 0; n < 64; ++n) {
        for (auto &v : w)
            v = n == 0 ? 0 : n == 1 ? 255 : rnd();
        for (auto &v : x)
            v = n == 2 ? -128 : n == 3 ? 127 : rnd();
        for (auto &v : sc)
            v = (int(rnd() % 2048) - 1024) / 1023.f;
        int sum[] = {int(rnd() % 123456) - 61728, int(rnd() % 123456) - 61728};
        float z[] = {0.13f, -0.32f};
        Exec::computeLut24GuTilesSmmla<1>(w, sc, x, sum, z, 2, 0, 8, a);
        for (int t = 0; t < 8; t++)
            Exec::computeLut24GuTilesSmmla<1, true>(w, sc, x, sum, z, 2, t, t + 1, b);
        if (memcmp(a, b, 2048 * sizeof(float)))
            return 1;
        Exec::computeLut24DnQ2TilesSmmla<1>(w, sc, x, sum, z, 2, 0, 16, a);
        for (int t = 0; t < 16; t += 2)
            Exec::computeLut24DnQ2TilesSmmla<1, true>(w, sc, x, sum, z, 2, t, t + 2, b);
        if (memcmp(a, b, sizeof(a)))
            return 2;
        Exec::computeLut24DnI4TilesSmmla<1>(w, sc, x, z, 2, 0, 16, a);
        for (int t = 0; t < 16; t += 2)
            Exec::computeLut24DnI4TilesSmmla<1, true>(w, sc, x, z, 2, t, t + 2, b);
        if (memcmp(a, b, sizeof(a)))
            return 4;
    }
    // Compare the real mixed dispatch, including sparse prompt rows and
    // two-row input packing. The reference keeps the original tile order.
    alignas(64) static uint8_t blob[Exec::kLut24ExpBytes];
    alignas(64) static int8_t inputs[32 * 2048];
    alignas(64) static float base[12 * 2048], candidate[12 * 2048];
    float scales[32];
    for (auto &v : inputs)
        v = int8_t(rnd());
    for (auto &v : scales)
        v = (rnd() % 100 + 1) / 8192.f;
    const auto serial = [](int n, auto &&fn, int) { fn(0, n); };
    for (int tier : {0, 2}) {
        for (auto &v : blob)
            v = uint8_t(rnd());
        const auto dn = Exec::kGuQ2Bytes + Exec::kGuRowDBytes;
        const auto dnScale = dn + (tier ? Exec::kDnQ2Bytes : Exec::kDnI4Bytes);
        for (auto &v : sc)
            v = (rnd() % 128 + 1) / 8192.f;
        memcpy(blob + Exec::kGuQ2Bytes, sc, 1024 * sizeof(float));
        memcpy(blob + dnScale, sc, 2048 * sizeof(float));
        if (tier == 0) {
            int ids[12];
            float weights[12];
            for (int t = 0; t < 12; ++t) {
                ids[t] = (t * 7 + 3) % 32;
                weights[t] = (t + 1) / 32.f;
            }
            for (int count = 2; count <= 12; ++count) {
                Exec::computeLut24ExpertMultiTok_NEON(blob, inputs, scales, ids, weights, count, base);
                Exec::computeLut24ExpertMultiTok_NEON<true>(blob, inputs, scales, ids, weights, count, candidate);
                if (memcmp(base, candidate, count * 2048 * sizeof(float))) return 6;
            }
        }
        for (int rows : {2, 5, 23, 31, 32}) {
            Exec::MultiTokExpDesc desc[4] = {};
            int outputs = 0;
            for (int i = 0; i < 4; ++i) {
                auto &d = desc[i];
                d.blob = blob;
                d.tierType = tier;
                d.outBase = outputs;
                d.cnt = i == 1 ? 1 : i == 3 && rows > 2 ? 3 : 2;
                for (int t = 0; t < d.cnt; ++t) {
                    d.toks[t] = (rows - 1 + i + t) % rows;
                    d.wts[t] = (t + 1) * 0.125f;
                }
                outputs += d.cnt;
            }
            Exec::computeLut24ExpertsMultiTokFlatParallel_NEON(desc, 4, inputs, scales, rows, base,
                                                               serial);
            Exec::computeLut24ExpertsMultiTokFlatParallel_NEON(desc, 4, inputs, scales, rows, candidate,
                                                               serial, true, true);
            if (memcmp(base, candidate, outputs * 2048 * sizeof(float)))
                return 5;
        }
    }
    return 0;
}