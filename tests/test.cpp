#include "reduce.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    for (std::size_t count = 0; count <= 257; ++count) {
        auto values = adc014::workload(count + 3);
        for (std::size_t offset = 0; offset < 4; ++offset) {
            const std::span<const float> input(values.data() + offset, count);
            const double expected = adc014::reference(input);
            const double tolerance = 1e-4 + 1e-5 * std::abs(expected);
            for (auto reducer : {adc014::scalar_tail, adc014::masked_tail, adc014::segmented_tail})
                assert(std::abs(reducer(input) - expected) <= tolerance);
        }
    }
    adc014::guard_check();
    std::vector<float> overflow(12, 0);
    overflow[0] = 2e38f; overflow[4] = 2e38f; overflow[8] = -2e38f;
    std::vector<float> cancellation(12, 0);
    cancellation[0] = 1e8f; cancellation[4] = 1; cancellation[8] = -1e8f;
    for (const auto& values : {overflow, cancellation}) {
        const double expected = adc014::reference(values);
        for (auto reducer : {adc014::scalar_tail, adc014::masked_tail, adc014::segmented_tail})
            assert(std::abs(reducer(values) - expected) <= 1e-4 + 1e-5 * std::abs(expected));
    }
    const std::vector<float> unstable{2e38f, -2e38f, 1.0f};
    const std::vector<std::size_t> ends{1, 2, 3};
    const std::vector<int> ordered_delays{0, 50000, 100000};
    const std::vector<int> reordered_delays{0, 100000, 50000};
    const auto ordered = adc014::parallel_test_schedule(unstable, ends, ordered_delays);
    const auto reordered = adc014::parallel_test_schedule(unstable, ends, reordered_delays);
    assert((ordered.completion_order == std::vector<std::size_t>{0, 1, 2}));
    assert((reordered.completion_order == std::vector<std::size_t>{0, 2, 1}));
    assert(ordered.sum == 1.0 && reordered.sum == 0.0);
    const auto windows = adc014::window_reference(unstable, 2, 1);
    assert(windows.size() == 3);
    assert(windows[0] == adc014::reference(std::span<const float>(unstable).subspan(0, 2)));
    assert(windows[1] == adc014::reference(std::span<const float>(unstable).subspan(1, 2)));
    assert(windows[2] == 1.0);
    const std::vector<adc014::ViewTask> views{{0, 2}, {1, 2}, {3, 0}};
    const auto batch_values = adc014::reduce_many(unstable, views);
    assert(batch_values.size() == 3);
    assert(batch_values[0] == windows[0] && batch_values[1] == windows[1]);
    assert(batch_values[2] == 0.0);
    bool rejected = false;
    try { adc014::parallel_test_schedule(unstable, std::vector<std::size_t>{2, 2},
                                     std::vector<int>{0, 0}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    std::cout << "length/alignment matrix and guard-page checks passed\n";
}
