#include "reduce.hpp"
#include <stdexcept>

namespace adc014 {
std::vector<double> reduce_many(std::span<const float> data,
                                std::span<const ViewTask> views) {
    std::vector<double> output;
    output.reserve(views.size());
    for (const auto& view : views) {
        if (view.begin > data.size() || view.length > data.size() - view.begin)
            throw std::out_of_range("view exceeds input");
        output.push_back(segmented_tail(data.subspan(view.begin, view.length)));
    }
    return output;
}
}
