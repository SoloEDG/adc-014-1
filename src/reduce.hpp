#pragma once
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace adc014 {
// Result of a deterministic parallel reduction.
//
// `sum` is bit-identical for a given input regardless of how the caller cuts
// partitions, in which order work units finish, how many workers run, or at
// which address the input starts. `digest` is a stable fingerprint of the
// actual compensated accumulator pair and the input length (never of the
// partition or the timing), so equal digests prove reproducible numbers.
// `completion_order` is filled only by the timing fixture.
struct ParallelResult {
    double sum;
    std::string digest;
    std::vector<std::size_t> completion_order;
};

// Deterministic parallel reduction entry point.
//
// The numeric contract is the project precision contract against the double
// scalar reference: |sum - reference(input)| <= 1e-4 + 1e-5 * |reference|.
// Internally the input is cut into a canonical block decomposition derived
// only from the length, every block is accumulated with per-element TwoSum
// compensation, and the blocks are merged in index order. `ends` is validated
// as a monotone partition of the input but does not influence the result; it
// exists so callers can express how they *would* split the work. Empty
// partitions (repeated end points) are accepted.
ParallelResult parallel_reduce(std::span<const float> data,
                               std::span<const std::size_t> ends);

// Same computation with the partition cross-checked against a second,
// differently aligned canonical cut. Throws std::runtime_error if the two
// internal cuts disagree; the returned value is identical to parallel_reduce.
ParallelResult parallel_reduce_verified(std::span<const float> data,
                                        std::span<const std::size_t> ends);

// Transient scratch the reduction may allocate for `n` input values, in bytes.
// Used by the benchmarks/tests to prove the peak stays below the reference
// implementation that copies the whole input (4 * n bytes).
std::size_t parallel_scratch_bytes(std::size_t n);

// Deterministic timing fixture. Worker `part` reduces the slice
// [ends[part-1], ends[part]), then sleeps `pause_us[part]` microseconds before
// recording completion. Completion order is observed and reported; `sum` and
// `digest` always come from parallel_reduce, so reordering the delays changes
// only `completion_order`.
ParallelResult parallel_test_schedule(std::span<const float> data,
                                      std::span<const std::size_t> ends,
                                      std::span<const int> pause_us);

// Same fixture without delays.
ParallelResult parallel_unordered(std::span<const float> data,
                                  std::span<const std::size_t> ends);

// The pre-existing experimental baseline, kept only so benchmarks can compare
// its latency: one thread per partition, plain vector accumulation, merged in
// completion order. Its sum is schedule-dependent and is *not* a precision
// reference. Do not use for results, only for timing comparison.
ParallelResult parallel_legacy_baseline(std::span<const float> data,
                                        std::span<const std::size_t> ends);

struct ViewTask { std::size_t begin; std::size_t length; };
using Reducer = double (*)(std::span<const float>);
std::vector<float> workload(std::size_t count);
double reference(std::span<const float> data);
double scalar_tail(std::span<const float> data);
double masked_tail(std::span<const float> data);
double segmented_tail(std::span<const float> data);
double vector_prefix(std::span<const float> data, std::size_t& consumed);
void guard_check();
std::vector<double> window_reference(std::span<const float> data,
                                     std::size_t width, std::size_t stride);
std::vector<double> reduce_many(std::span<const float> data,
                                std::span<const ViewTask> views);
}
