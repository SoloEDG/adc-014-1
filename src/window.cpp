#include "reduce.hpp"
#include <algorithm>
#include <stdexcept>

namespace adc014 {
std::vector<double> window_reference(std::span<const float> data,
                                     std::size_t width, std::size_t stride) {
    if (width == 0 || stride == 0)
        throw std::invalid_argument("window width and stride must be positive");
    std::vector<double> output;
    for (std::size_t start = 0; start < data.size();) {
        const auto length = std::min(width, data.size() - start);
        output.push_back(reference(data.subspan(start, length)));
        if (stride > data.size() - start) break;
        start += stride;
    }
    return output;
}
}
