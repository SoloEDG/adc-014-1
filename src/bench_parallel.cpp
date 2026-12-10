#include "reduce.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    for (std::size_t count : {4097u, 1u << 20}) {
        const auto values = adc014::workload(count);
        const std::vector<std::size_t> ends{count / 4, count / 2, count * 3 / 4, count};
        const double expected = adc014::reference(values);
        double best_ms = 1e9;
        double max_error = 0;
        for (int run = 0; run < 9; ++run) {
            const auto start = std::chrono::steady_clock::now();
            const auto result = adc014::parallel_unordered(values, ends);
            const auto stop = std::chrono::steady_clock::now();
            const double error = std::abs(result.sum - expected);
            if (error > 1e-4 + 1e-5 * std::abs(expected))
                throw std::runtime_error("parallel reduction outside tolerance");
            max_error = std::max(max_error, error);
            if (run) best_ms = std::min(best_ms,
                std::chrono::duration<double, std::milli>(stop - start).count());
        }
        std::cout << "n=" << count << " workers=4 best_ms=" << best_ms
                  << " max_abs_error=" << max_error << "\n";
    }
}
