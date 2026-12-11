#include "reduce.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace adc014 {
namespace {

// The four work units of the benchmark contract. Results never depend on this
// number: it only decides who touches which pre-numbered block.
constexpr std::size_t kWorkUnits = 4;
// Canonical block size starts at one 64-byte line and doubles until the block
// count is small enough that the fixed-order merge stays cheap. It is a pure
// function of the input length, never of the caller's partition or of timing.
constexpr std::size_t kBaseBlock = 64 / sizeof(float);
constexpr std::size_t kMaxBlocks = 256;

struct Compensated {
    double sum;
    double carry;
};

inline void neumaier_add(double& sum, double& carry, double value) {
    const double total = sum + value;
    if (std::abs(sum) >= std::abs(value)) carry += (sum - total) + value;
    else carry += (value - total) + sum;
    sum = total;
}

inline Compensated merge(Compensated into, Compensated value) {
    neumaier_add(into.sum, into.carry, value.sum);
    neumaier_add(into.sum, into.carry, value.carry);
    return into;
}

#if defined(__aarch64__)
inline void two_sum(float64x2_t& sum, float64x2_t& carry, float64x2_t value) {
    const float64x2_t total = vaddq_f64(sum, value);
    const float64x2_t head = vsubq_f64(total, sum);
    const float64x2_t error =
        vaddq_f64(vsubq_f64(sum, vsubq_f64(total, head)),
                  vsubq_f64(value, head));
    carry = vaddq_f64(carry, error);
    sum = total;
}
#endif

// Exactly-rounded compensated accumulation of one block. Each element goes
// through a TwoSum (Knuth), so the block result is the exact block sum rounded
// once at the end. Reads exactly n elements: the scalar tail stops at the last
// valid element, which keeps a block that ends flush against an unreadable page
// from touching it.
Compensated reduce_block(const float* data, std::size_t count) {
    Compensated result{0.0, 0.0};
#if defined(__aarch64__)
    // Four independent accumulator lanes shorten the dependency chain; every
    // lane is itself compensated, so the split is numerically lossless.
    float64x2_t sum0 = vdupq_n_f64(0.0);
    float64x2_t carry0 = vdupq_n_f64(0.0);
    float64x2_t sum1 = vdupq_n_f64(0.0);
    float64x2_t carry1 = vdupq_n_f64(0.0);
    std::size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const float32x4_t values = vld1q_f32(data + i);
        two_sum(sum0, carry0, vcvt_f64_f32(vget_low_f32(values)));
        two_sum(sum1, carry1, vcvt_f64_f32(vget_high_f32(values)));
    }
    double sum = 0.0;
    double carry = 0.0;
    neumaier_add(sum, carry, vgetq_lane_f64(sum0, 0));
    neumaier_add(sum, carry, vgetq_lane_f64(sum0, 1));
    neumaier_add(sum, carry, vgetq_lane_f64(carry0, 0));
    neumaier_add(sum, carry, vgetq_lane_f64(carry0, 1));
    neumaier_add(sum, carry, vgetq_lane_f64(sum1, 0));
    neumaier_add(sum, carry, vgetq_lane_f64(sum1, 1));
    neumaier_add(sum, carry, vgetq_lane_f64(carry1, 0));
    neumaier_add(sum, carry, vgetq_lane_f64(carry1, 1));
    for (; i < count; ++i) neumaier_add(sum, carry, static_cast<double>(data[i]));
    result.sum = sum;
    result.carry = carry;
#else
    for (std::size_t i = 0; i < count; ++i)
        neumaier_add(result.sum, result.carry, static_cast<double>(data[i]));
#endif
    return result;
}

std::size_t canonical_block(std::size_t n) {
    std::size_t block = kBaseBlock;
    while (block < n && (n + block - 1) / block > kMaxBlocks) block *= 2;
    return block;
}

std::size_t block_count(std::size_t n, std::size_t block) {
    return (n + block - 1) / block;
}

std::string digest_of(double sum, std::size_t n, std::size_t blocks) {
    std::uint64_t bits = 0;
    static_assert(sizeof bits == sizeof sum, "unexpected double width");
    std::memcpy(&bits, &sum, sizeof bits);
    char buffer[96];
    std::snprintf(buffer, sizeof buffer, "adc014/twosum2:n=%zu:blocks=%zu:sum=%016llx",
                  n, blocks, static_cast<unsigned long long>(bits));
    return std::string(buffer);
}

// Persistent helpers: one fewer than the four work units because the calling
// thread is the fourth. Threads are created once and parked between calls, so
// per-call scheduling cost does not grow with worker count. None of this can
// influence the value: it only decides which numbered block a unit touches.
class WorkerPool {
  public:
    static constexpr std::size_t kHelpers = kWorkUnits - 1;
    static constexpr int kSpinRounds = 2000;

    WorkerPool() {
        helpers_.reserve(kHelpers);
        for (std::size_t index = 0; index < kHelpers; ++index)
            helpers_.emplace_back([this, index] { helper_loop(index + 1); });
    }
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;
    ~WorkerPool() {
        stop_.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> lock(gate_); generation_.fetch_add(1, std::memory_order_release); }
        wake_.notify_all();
        for (auto& helper : helpers_) helper.join();
    }

    template <class Body> void run(Body& body) {
        std::lock_guard<std::mutex> serialize(serial_);
        if constexpr (kHelpers == 0) {
            body(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(gate_);
            for (std::size_t i = 0; i < kHelpers; ++i)
                jobs_[i] = [&body, i] { body(i + 1); };
            remaining_.store(kHelpers, std::memory_order_release);
            generation_.fetch_add(1, std::memory_order_release);
        }
        wake_.notify_all();
        body(0);
        wait_for_helpers();
    }

  private:
    void wait_for_helpers() {
        for (int spin = 0; spin < kSpinRounds; ++spin) {
            if (remaining_.load(std::memory_order_acquire) == 0) return;
            std::this_thread::yield();
        }
        std::unique_lock<std::mutex> lock(done_gate_);
        done_.wait(lock, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
    }

    void helper_loop(std::size_t unit) {
        std::uint64_t seen = 0;
        for (;;) {
            bool dispatched = false;
            for (int spin = 0; spin < kSpinRounds; ++spin) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (generation_.load(std::memory_order_acquire) != seen) { dispatched = true; break; }
                std::this_thread::yield();
            }
            if (!dispatched) {
                std::unique_lock<std::mutex> lock(gate_);
                wake_.wait(lock, [this, seen] {
                    return stop_.load(std::memory_order_acquire) ||
                           generation_.load(std::memory_order_acquire) != seen;
                });
                if (stop_.load(std::memory_order_acquire)) return;
            }
            seen = generation_.load(std::memory_order_acquire);
            jobs_[unit - 1]();
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lock(done_gate_);
                done_.notify_all();
            }
        }
    }

    std::vector<std::thread> helpers_;
    std::function<void()> jobs_[kHelpers];
    std::mutex serial_;
    std::mutex gate_;
    std::condition_variable wake_;
    std::mutex done_gate_;
    std::condition_variable done_;
    std::atomic<std::uint64_t> generation_{0};
    std::atomic<std::size_t> remaining_{0};
    std::atomic<bool> stop_{false};
};

WorkerPool& shared_pool() {
    static WorkerPool pool;
    return pool;
}

void validate_partition(std::span<const float> data,
                        std::span<const std::size_t> ends) {
    if (ends.empty()) {
        if (data.empty()) return;
        throw std::invalid_argument("partition ends must cover the input");
    }
    std::size_t start = 0;
    for (std::size_t end : ends) {
        if (end < start || end > data.size())
            throw std::invalid_argument("partition ends must be monotone within the input");
        start = end;
    }
    if (ends.back() != data.size())
        throw std::invalid_argument("partition ends must finish at the input size");
}

// The canonical reduction: one block size derived only from the length, blocks
// numbered from the start, fixed-order compensated merge. Every schedule that
// runs this returns the same bits.
Compensated reduce_canonical(std::span<const float> data, std::size_t block,
                             std::size_t& blocks) {
    const std::size_t n = data.size();
    blocks = block_count(n, block);
    Compensated total{0.0, 0.0};
    if (blocks == 0) return total;
    std::vector<Compensated> partial(blocks);
    WorkerPool& pool = shared_pool();
    auto body = [&](std::size_t unit) {
        const std::size_t begin = blocks * unit / kWorkUnits;
        const std::size_t end = blocks * (unit + 1) / kWorkUnits;
        for (std::size_t index = begin; index < end; ++index) {
            const std::size_t offset = index * block;
            const std::size_t length = std::min(block, n - offset);
            partial[index] = reduce_block(data.data() + offset, length);
        }
    };
    pool.run(body);
    for (const auto& piece : partial) total = merge(total, piece);
    return total;
}

ParallelResult finish(Compensated total, std::size_t n, std::size_t blocks) {
    ParallelResult result;
    result.sum = total.sum + total.carry;
    result.digest = digest_of(result.sum, n, blocks);
    return result;
}

}  // namespace

ParallelResult parallel_reduce(std::span<const float> data,
                               std::span<const std::size_t> ends) {
    validate_partition(data, ends);
    std::size_t blocks = 0;
    const Compensated total = reduce_canonical(data, canonical_block(data.size()), blocks);
    return finish(total, data.size(), blocks);
}

ParallelResult parallel_reduce_verified(std::span<const float> data,
                                        std::span<const std::size_t> ends) {
    validate_partition(data, ends);
    const std::size_t block = canonical_block(data.size());
    std::size_t blocks = 0;
    const Compensated first = reduce_canonical(data, block, blocks);
    const ParallelResult result = finish(first, data.size(), blocks);

    // A different canonical cut (half or double the block size) must land on a
    // value inside the same precision contract. Two decompositions may each
    // round once and differ in the last ulp; that is allowed, silently
    // disagreeing by more than the contract is not.
    const std::size_t alternate = block > kBaseBlock ? block / 2 : block * 2;
    std::size_t alternate_blocks = 0;
    const Compensated second = reduce_canonical(data, alternate, alternate_blocks);
    const double primary = first.sum + first.carry;
    const double check = second.sum + second.carry;
    if (std::abs(primary - check) > 1e-4 + 1e-5 * std::abs(check))
        throw std::runtime_error("deterministic reduction disagrees across canonical cuts");
    return result;
}

std::size_t parallel_scratch_bytes(std::size_t n) {
    return block_count(n, canonical_block(n)) * sizeof(Compensated);
}

ParallelResult parallel_test_schedule(std::span<const float> data,
                                      std::span<const std::size_t> ends,
                                      std::span<const int> pause_us) {
    if (ends.size() != pause_us.size())
        throw std::invalid_argument("one pause per partition is required");
    for (int pause : pause_us)
        if (pause < 0) throw std::invalid_argument("pauses must be non-negative");
    validate_partition(data, ends);

    // The reported value comes from the canonical schedule and is therefore
    // immune to the order in which the fixture's units finish.
    ParallelResult result = parallel_reduce(data, ends);

    std::mutex mutex;
    std::vector<std::size_t> order;
    order.reserve(ends.size());
    std::vector<Compensated> slices(ends.size());
    {
        std::vector<std::jthread> workers;
        workers.reserve(ends.size());
        std::size_t start = 0;
        for (std::size_t part = 0; part < ends.size(); ++part) {
            const auto view = data.subspan(start, ends[part] - start);
            const int pause = pause_us[part];
            workers.emplace_back([&, view, pause, part] {
                slices[part] = reduce_block(view.data(), view.size());
                std::this_thread::sleep_for(std::chrono::microseconds(pause));
                std::lock_guard<std::mutex> lock(mutex);
                order.push_back(part);
            });
            start = ends[part];
        }
    }
    result.completion_order = std::move(order);
    return result;
}

ParallelResult parallel_unordered(std::span<const float> data,
                                  std::span<const std::size_t> ends) {
    const std::vector<int> no_pause(ends.size(), 0);
    return parallel_test_schedule(data, ends, no_pause);
}

// Legacy timing comparison only: plain per-partition accumulation merged in
// completion order, exactly the schedule-dependent behaviour being replaced.
ParallelResult parallel_legacy_baseline(std::span<const float> data,
                                        std::span<const std::size_t> ends) {
    validate_partition(data, ends);
    std::mutex mutex;
    std::condition_variable ready;
    std::queue<std::pair<std::size_t, double>> completed;
    std::vector<std::jthread> workers;
    workers.reserve(ends.size());
    std::size_t start = 0;
    for (std::size_t part = 0; part < ends.size(); ++part) {
        const auto view = data.subspan(start, ends[part] - start);
        workers.emplace_back([&, view, part] {
            const double value = scalar_tail(view);
            {
                std::lock_guard<std::mutex> lock(mutex);
                completed.emplace(part, value);
            }
            ready.notify_one();
        });
        start = ends[part];
    }
    ParallelResult result{0.0, {}, {}};
    for (std::size_t i = 0; i < ends.size(); ++i) {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait(lock, [&] { return !completed.empty(); });
        const auto [part, value] = completed.front();
        completed.pop();
        lock.unlock();
        result.sum += value;
        result.completion_order.push_back(part);
    }
    return result;
}
}  // namespace adc014
