#include "reduce.hpp"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace adc014 {
double vector_prefix(std::span<const float> data, std::size_t& consumed) {
#if defined(__aarch64__)
    float64x2_t low = vdupq_n_f64(0.0);
    float64x2_t high = vdupq_n_f64(0.0);
    consumed = 0;
    for (; consumed + 4 <= data.size(); consumed += 4) {
        const float32x4_t values = vld1q_f32(data.data() + consumed);
        low = vaddq_f64(low, vcvt_f64_f32(vget_low_f32(values)));
        high = vaddq_f64(high, vcvt_f64_f32(vget_high_f32(values)));
    }
    return vgetq_lane_f64(low, 0) + vgetq_lane_f64(low, 1) +
           vgetq_lane_f64(high, 0) + vgetq_lane_f64(high, 1);
#else
    consumed = 0;
    (void)data;
    return 0;
#endif
}
}
