#include "reduce.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

int main() {
#if defined(__aarch64__)
    std::cout << "vector_width_float=4\n";
#else
    std::cout << "vector_width_float=1 (scalar fallback)\n";
#endif
    for (std::size_t count : {3u, 15u, 64u, 4097u, 1u << 20}) {
        const auto data = adc014::workload(count + 3);
        for (std::size_t offset : {0u, 1u, 3u}) {
          const std::span<const float> input(data.data() + offset, count);
          const double expected = adc014::reference(input);
          for (auto [name, reduce] : {std::pair{"reference", adc014::Reducer(adc014::reference)},
                                      {"scalar_tail", adc014::Reducer(adc014::scalar_tail)},
                                      {"masked_tail", adc014::Reducer(adc014::masked_tail)},
                                      {"segmented_tail", adc014::Reducer(adc014::segmented_tail)}}) {
            if (std::abs(reduce(input) - expected) > 1e-4 + 1e-5 * std::abs(expected))
                throw std::runtime_error("benchmark result differs from reference");
            const int repetitions = count < 128 ? 10000 : (count < 10000 ? 1000 : 8);
            double best_ns = 1e12;
            volatile double checksum = 0;
            for (int run = 0; run < 9; ++run) {
                const auto start = std::chrono::steady_clock::now();
                for (int repeat = 0; repeat < repetitions; ++repeat)
                    checksum = checksum + reduce(input);
                const auto stop = std::chrono::steady_clock::now();
                if (run) best_ns = std::min(best_ns,
                    std::chrono::duration<double, std::nano>(stop - start).count() / repetitions);
            }
            std::cout << "n=" << count << " offset=" << offset << " " << name
                      << " best_ns_per_call=" << best_ns
                      << " checksum=" << checksum << "\n";
          }
        }
    }
}
