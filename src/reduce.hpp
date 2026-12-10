#pragma once
#include <cstddef>
#include <span>
#include <vector>

namespace adc014 {
struct ParallelResult {
    double sum;
    std::vector<std::size_t> completion_order;
};
struct ViewTask { std::size_t begin; std::size_t length; };
using Reducer = double (*)(std::span<const float>);
std::vector<float> workload(std::size_t count);
double reference(std::span<const float> data);
double scalar_tail(std::span<const float> data);
double masked_tail(std::span<const float> data);
double segmented_tail(std::span<const float> data);
double vector_prefix(std::span<const float> data, std::size_t& consumed);
void guard_check();
ParallelResult parallel_unordered(std::span<const float> data,
                                  std::span<const std::size_t> ends);
// Deterministic timing fixture for the numerical-order regression test.
ParallelResult parallel_test_schedule(std::span<const float> data,
                                      std::span<const std::size_t> ends,
                                      std::span<const int> pause_us);
std::vector<double> window_reference(std::span<const float> data,
                                     std::size_t width, std::size_t stride);
std::vector<double> reduce_many(std::span<const float> data,
                                std::span<const ViewTask> views);
}
