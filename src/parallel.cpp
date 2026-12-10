#include "reduce.hpp"
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>

namespace adc014 {
ParallelResult parallel_test_schedule(std::span<const float> data,
                                      std::span<const std::size_t> ends,
                                      std::span<const int> pause_us) {
    if (ends.empty() || ends.size() != pause_us.size() || ends.back() != data.size())
        throw std::invalid_argument("invalid partitions");
    std::size_t start = 0;
    for (std::size_t part = 0; part < ends.size(); ++part) {
        if (ends[part] < start || pause_us[part] < 0)
            throw std::invalid_argument("invalid partition or delay");
        start = ends[part];
    }

    std::mutex mutex;
    std::condition_variable ready;
    std::queue<std::pair<std::size_t, double>> completed;
    std::vector<std::jthread> workers;
    workers.reserve(ends.size());
    start = 0;
    for (std::size_t part = 0; part < ends.size(); ++part) {
        const auto view = data.subspan(start, ends[part] - start);
        const int delay = pause_us[part];
        workers.emplace_back([&, view, delay, part] {
            const double value = scalar_tail(view);
            std::this_thread::sleep_for(std::chrono::microseconds(delay));
            {
                std::lock_guard<std::mutex> lock(mutex);
                completed.emplace(part, value);
            }
            ready.notify_one();
        });
        start = ends[part];
    }
    ParallelResult result{0, {}};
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

ParallelResult parallel_unordered(std::span<const float> data,
                                  std::span<const std::size_t> ends) {
    const std::vector<int> no_delay(ends.size(), 0);
    return parallel_test_schedule(data, ends, no_delay);
}
}
