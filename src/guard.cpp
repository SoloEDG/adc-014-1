#include "reduce.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace adc014 {
void guard_check() {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("page size unavailable");
    void* memory = mmap(nullptr, static_cast<std::size_t>(page) * 2,
                        PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (memory == MAP_FAILED) throw std::runtime_error("mmap failed");
    auto* boundary = static_cast<char*>(memory) + page;
    if (mprotect(boundary, static_cast<std::size_t>(page), PROT_NONE) != 0) {
        munmap(memory, static_cast<std::size_t>(page) * 2);
        throw std::runtime_error("mprotect failed");
    }
    for (std::size_t count = 0; count <= 64; ++count) {
        auto* start = reinterpret_cast<float*>(boundary) - count;
        for (std::size_t i = 0; i < count; ++i) start[i] = static_cast<float>(i % 7);
        const std::span<const float> input(start, count);
        const double expected = reference(input);
        assert(std::abs(scalar_tail(input) - expected) < 1e-4);
        assert(std::abs(masked_tail(input) - expected) < 1e-4);
        assert(std::abs(segmented_tail(input) - expected) < 1e-4);
        // The deterministic parallel path must also stop at the last valid
        // element, no matter which schedule it runs under.
        const std::vector<std::size_t> ends{count, count};
        assert(std::abs(parallel_reduce(input, ends).sum - expected) < 1e-4);
        const std::vector<int> skewed{3, 1};
        const auto scheduled = parallel_test_schedule(input, ends, skewed);
        assert(std::abs(scheduled.sum - expected) < 1e-4);
    }
    // A longer, page-sized input whose last element is flush against the
    // unreadable page exercises block boundaries that end exactly at the edge.
    const std::size_t count = static_cast<std::size_t>(page) / sizeof(float);
    auto* start = reinterpret_cast<float*>(boundary) - count;
    for (std::size_t i = 0; i < count; ++i) start[i] = static_cast<float>((i * 37) % 101) - 50.0f;
    const std::span<const float> input(start, count);
    const double expected = reference(input);
    const double tolerance = 1e-4 + 1e-5 * std::abs(expected);
    const std::vector<std::size_t> ends{count / 3, count / 2, count};
    assert(std::abs(parallel_reduce(input, ends).sum - expected) <= tolerance);
    assert(std::abs(parallel_reduce_verified(input, ends).sum - expected) <= tolerance);
    munmap(memory, static_cast<std::size_t>(page) * 2);
}
}
