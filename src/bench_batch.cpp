#include "reduce.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    auto data = adc014::workload(1 << 20);
    std::vector<adc014::ViewTask> views;
    for (std::size_t i = 0; i < 128; ++i)
        views.push_back({i * 4093, 8192});
    const auto expected = adc014::reduce_many(data, views);
    for (std::size_t i = 0; i < views.size(); ++i) {
        auto input = std::span<const float>(data).subspan(views[i].begin, views[i].length);
        if (std::abs(expected[i] - adc014::reference(input)) >
            1e-4 + 1e-5 * std::abs(adc014::reference(input))) return 1;
    }
    double best_ms = 1e100;
    for (int run = 0; run < 7; ++run) {
        auto start = std::chrono::steady_clock::now();
        const auto output = adc014::reduce_many(data, views);
        if (output != expected) return 1;
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        if (run > 0) best_ms = std::min(best_ms, elapsed);
    }
    std::cout << "views=" << views.size() << " input_values=" << data.size()
              << " best_ms=" << best_ms << "\n";
}
