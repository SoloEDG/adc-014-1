#include "reduce.hpp"
#include <cstdint>

namespace adc014 {
std::vector<float> workload(std::size_t count) {
    std::vector<float> out(count);
    std::uint32_t state = 42;
    for (float& value : out) {
        state = state * 1664525u + 1013904223u;
        value = static_cast<float>(static_cast<int>(state % 2001) - 1000) / 1000.0f;
    }
    return out;
}
double reference(std::span<const float> data) {
    double sum = 0;
    for (float value : data) sum += value;
    return sum;
}
}
