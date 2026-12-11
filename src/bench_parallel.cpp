#include "reduce.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using adc014::ParallelResult;

double tolerance(double reference) { return 1e-4 + 1e-5 * std::abs(reference); }

// Report the best of many samples. A drift-tolerant scheduling hiccup in one
// sample must not be able to fail the comparison, so the caller compares bests
// and a small median, not a single wall-clock reading.
struct Timing { double best; double median; };

template <class Body>
Timing measure(Body body) {
    for (int i = 0; i < 100; ++i) body();  // warm-up outside the samples
    std::vector<double> samples;
    samples.reserve(300);
    for (int run = 0; run < 300; ++run) {
        const auto start = std::chrono::steady_clock::now();
        body();
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    std::sort(samples.begin(), samples.end());
    return {samples.front(), samples[samples.size() / 2]};
}

// Deterministic sum of a finite array for cross-checking (Shewchuk expansion).
double exact_sum(std::span<const float> values) {
    std::vector<double> partials;
    for (float value : values) {
        double x = value;
        std::size_t i = 0;
        for (double y : partials) {
            if (std::abs(x) < std::abs(y)) std::swap(x, y);
            const double hi = x + y;
            const double lo = y - (hi - x);
            if (lo != 0.0) partials[i++] = lo;
            x = hi;
        }
        partials.resize(i);
        partials.push_back(x);
    }
    double total = 0.0;
    for (auto it = partials.rbegin(); it != partials.rend(); ++it) total += *it;
    return total;
}

void require(ParallelResult result, double expected, const char* what) {
    if (!(std::abs(result.sum - expected) <= tolerance(expected)))
        throw std::runtime_error(std::string(what) + " outside the precision contract");
}

}  // namespace

int main() {
    const std::size_t n = 1u << 20;
    const auto values = adc014::workload(n);
    const std::span<const float> input(values);
    const std::vector<std::size_t> ends{n / 4, n / 2, n * 3 / 4, n};
    const std::vector<std::size_t> single{n};
    const std::vector<std::size_t> uneven{1, 3, n / 7, n / 3, n / 2, n - 1, n};

    const double reference = adc014::reference(input);
    const double exact = exact_sum(input);

    // Warm the worker pool so the first timed call is not paying thread start.
    for (int i = 0; i < 50; ++i)
        (void)adc014::parallel_reduce(input, ends);

    const auto deterministic = adc014::parallel_reduce(input, ends);
    require(deterministic, reference, "deterministic sum vs scalar reference");
    require(deterministic, exact, "deterministic sum vs exact sum");

    // Partition and schedule invariance at benchmark scale.
    const double single_sum = adc014::parallel_reduce(input, single).sum;
    const double uneven_sum = adc014::parallel_reduce(input, uneven).sum;
    if (std::memcmp(&deterministic.sum, &single_sum, sizeof(double)) != 0 ||
        std::memcmp(&deterministic.sum, &uneven_sum, sizeof(double)) != 0)
        throw std::runtime_error("sum moved with the partition");
    const std::vector<int> pauses{0, 0, 0, 0};
    const auto scheduled = adc014::parallel_test_schedule(input, ends, pauses);
    if (std::memcmp(&deterministic.sum, &scheduled.sum, sizeof(double)) != 0)
        throw std::runtime_error("sum moved with the schedule");

    // Starting alignment must not move the numbers: the identical value
    // sequence copied to offsets 0..3 must reduce to the same exact sum.
    {
        std::vector<float> buffer(n + 4);
        std::vector<std::size_t> cut{n / 4, n / 2, n * 3 / 4, n};
        double first = 0.0;
        for (std::size_t offset = 0; offset < 4; ++offset) {
            std::copy(values.begin(), values.end(), buffer.begin() + static_cast<std::ptrdiff_t>(offset));
            const std::span<const float> view(buffer.data() + offset, n);
            const auto result = adc014::parallel_reduce(view, cut);
            require(result, exact_sum(view), "offset sum vs exact sum");
            if (offset == 0) first = result.sum;
            else if (std::memcmp(&first, &result.sum, sizeof(double)) != 0)
                throw std::runtime_error("sum moved with the start alignment");
        }
    }

    // Latency: existing four-work-unit baseline vs the deterministic path.
    double legacy_checksum = 0.0;
    double deterministic_checksum = 0.0;
    const Timing legacy_ms = measure([&] {
        legacy_checksum += adc014::parallel_legacy_baseline(input, ends).sum;
    });
    const Timing deterministic_ms = measure([&] {
        deterministic_checksum += adc014::parallel_reduce(input, ends).sum;
    });
    volatile double keep = legacy_checksum + deterministic_checksum;
    (void)keep;

    std::cout << "n=" << n << " workers=4"
              << " legacy_best_ms=" << legacy_ms.best
              << " deterministic_best_ms=" << deterministic_ms.best
              << " best_ratio=" << deterministic_ms.best / legacy_ms.best
              << " legacy_median_ms=" << legacy_ms.median
              << " deterministic_median_ms=" << deterministic_ms.median
              << " median_ratio=" << deterministic_ms.median / legacy_ms.median
              << " max_abs_error_vs_reference=" << std::abs(deterministic.sum - reference)
              << " vs_exact=" << std::abs(deterministic.sum - exact) << "\n";

    // Compare best and median rather than one wall-clock reading. The
    // deterministic path must win on both robust statistics; a single noisy
    // sample or a transient scheduling hiccup must not decide the outcome.
    if (deterministic_ms.best > legacy_ms.best ||
        deterministic_ms.median > legacy_ms.median)
        throw std::runtime_error("deterministic reduction is not faster than baseline");

    // Scratch bound: strictly less than copying the whole input.
    const std::size_t scratch = adc014::parallel_scratch_bytes(n);
    const std::size_t copy = n * sizeof(float);
    std::cout << "scratch_bytes=" << scratch << " full_copy_bytes=" << copy
              << " scratch_ratio=" << static_cast<double>(scratch) / copy << "\n";
    if (scratch >= copy)
        throw std::runtime_error("transient scratch is not below a full input copy");
}
