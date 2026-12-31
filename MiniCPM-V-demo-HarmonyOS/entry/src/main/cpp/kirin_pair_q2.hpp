#pragma once

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
#include <arm_neon.h>

namespace kirin_chat {
// A 64-bit half holds eight packed lanes from one output row. Interleave
// the two rows once, before unpacking the four bit planes. The SMMLA
// operand layout and the subsequent scale/correction operations stay fixed.
inline void pairQ2(int32_t * dst, uint8x16_t a, uint8x16_t b, const int8_t * x) {
    const uint8x16_t lo = vcombine_u8(vget_low_u8(a), vget_low_u8(b));
    const uint8x16_t hi = vcombine_u8(vget_high_u8(a), vget_high_u8(b));
    const auto mask = vdupq_n_u8(3);
    auto q = vld1q_s32(dst);
    q = vmmlaq_s32(q, vreinterpretq_s8_u8(vandq_u8(lo, mask)), vld1q_s8(x));
    q = vmmlaq_s32(q, vreinterpretq_s8_u8(vandq_u8(hi, mask)), vld1q_s8(x + 16));
    q = vmmlaq_s32(q, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(lo, 2), mask)), vld1q_s8(x + 32));
    q = vmmlaq_s32(q, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(hi, 2), mask)), vld1q_s8(x + 48));
    q = vmmlaq_s32(q, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(lo, 4), mask)), vld1q_s8(x + 64));
    q = vmmlaq_s32(q, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(hi, 4), mask)), vld1q_s8(x + 80));
    q = vmmlaq_s32(q, vreinterpretq_s8_u8(vshrq_n_u8(lo, 6)), vld1q_s8(x + 96));
    q = vmmlaq_s32(q, vreinterpretq_s8_u8(vshrq_n_u8(hi, 6)), vld1q_s8(x + 112));
    vst1q_s32(dst, q);
}

// The down projection stores signed nibbles. Arithmetic shift after
// combining the lanes keeps the original two's complement sign.
inline int32x4_t dotI4(int32x4_t q, int8x16_t a, int8x16_t b, const int8_t * x) {
    const int8x16_t lo = vcombine_s8(vget_low_s8(a), vget_low_s8(b));
    const int8x16_t hi = vcombine_s8(vget_high_s8(a), vget_high_s8(b));
    q = vmmlaq_s32(q, vshrq_n_s8(vshlq_n_s8(lo, 4), 4), vld1q_s8(x));
    q = vmmlaq_s32(q, vshrq_n_s8(vshlq_n_s8(hi, 4), 4), vld1q_s8(x + 16));
    q = vmmlaq_s32(q, vshrq_n_s8(lo, 4), vld1q_s8(x + 32));
    return vmmlaq_s32(q, vshrq_n_s8(hi, 4), vld1q_s8(x + 48));
}
} // namespace kirin_chat
#endif
