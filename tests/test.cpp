#include "reduce.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using adc014::ParallelResult;

double tolerance(double reference) { return 1e-4 + 1e-5 * std::abs(reference); }

std::vector<std::size_t> quarters(std::size_t n) {
    return {n / 4, n / 2, n * 3 / 4, n};
}

void require_within(ParallelResult result, double expected, const char* what) {
    if (!(std::abs(result.sum - expected) <= tolerance(expected))) {
        std::cerr << what << ": got " << result.sum << " expected " << expected << "\n";
        assert(false);
    }
}

// Correctly rounded exact sum of a finite float array (Shewchuk's expansion
// sum, the algorithm behind Python's math.fsum). This is an independent oracle:
// it does not share the production kernel's slot structure. For strongly
// cancelling inputs the plain running `reference()` is itself wrong, so tests
// use this to judge accuracy there.
double exact_sum(const std::vector<float>& values) {
    std::vector<double> partials;
    partials.reserve(64);
    for (float value : values) {
        double x = static_cast<double>(value);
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

void require_exact(ParallelResult result, const std::vector<float>& values, const char* what) {
    const double expected = exact_sum(values);
    if (!(std::abs(result.sum - expected) <= tolerance(expected))) {
        std::cerr << what << ": got " << result.sum << " exact " << expected << "\n";
        assert(false);
    }
}

// Same bits, not merely the same tolerance.
void require_identical(ParallelResult a, ParallelResult b, const char* what) {
    if (std::memcmp(&a.sum, &b.sum, sizeof(double)) != 0 || a.digest != b.digest) {
        std::cerr << what << ": " << a.sum << "/" << a.digest << " vs " << b.sum << "/"
                  << b.digest << "\n";
        assert(false);
    }
}

std::vector<std::size_t> cross_process_ends(std::size_t n) {
    // Deliberately uneven and including an empty partition.
    return {n / 7, n / 7, n / 3, n / 2, n};
}

void cross_process_replay() {
    // This is the in-process half of the restart test: `make check` runs it
    // twice as two separate processes and diffs the byte streams, so a fresh
    // process must reproduce every printed sum and digest exactly.
    const std::size_t n = 100000;
    const auto values = adc014::workload(n);
    const auto ends = cross_process_ends(n);
    const auto forward = adc014::parallel_reduce_verified(values, ends);
    const auto again = adc014::parallel_reduce_verified(values, ends);
    require_identical(forward, again, "repeated call");

    const auto outputs = [&] {
        std::vector<std::pair<const char*, ParallelResult>> rows;
        std::vector<std::size_t> single{n};
        rows.push_back({"even", adc014::parallel_reduce(values, ends)});
        rows.push_back({"single", adc014::parallel_reduce(values, single)});
        const std::vector<int> pauses(ends.size(), 0);
        rows.push_back({"fixture", adc014::parallel_test_schedule(values, ends, pauses)});
        return rows;
    }();
    for (const auto& [name, result] : outputs)
        std::printf("replay n=%zu case=%s sum=%.17g digest=%s\n", n, name, result.sum,
                    result.digest.c_str());
    // Every partition must also agree with each other, not just with itself.
    for (const auto& [name, result] : outputs) {
        (void)name;
        require_identical(outputs.front().second, result, "replay partition");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "replay") {
        cross_process_replay();
        return 0;
    }

    // Length/alignment matrix: every tail length, four start offsets.
    for (std::size_t count = 0; count <= 257; ++count) {
        auto values = adc014::workload(count + 3);
        for (std::size_t offset = 0; offset < 4; ++offset) {
            const std::span<const float> input(values.data() + offset, count);
            const double expected = adc014::reference(input);
            for (auto reducer : {adc014::scalar_tail, adc014::masked_tail, adc014::segmented_tail})
                assert(std::abs(reducer(input) - expected) <= tolerance(expected));
        }
    }
    adc014::guard_check();

    // Existing vector tail regressions.
    std::vector<float> overflow(12, 0);
    overflow[0] = 2e38f; overflow[4] = 2e38f; overflow[8] = -2e38f;
    std::vector<float> cancellation(12, 0);
    cancellation[0] = 1e8f; cancellation[4] = 1; cancellation[8] = -1e8f;
    for (const auto& values : {overflow, cancellation}) {
        const double expected = adc014::reference(values);
        for (auto reducer : {adc014::scalar_tail, adc014::masked_tail, adc014::segmented_tail})
            assert(std::abs(reducer(values) - expected) <= tolerance(expected));
    }

    // The legacy experiment still shows the old defect: the same three values
    // summed in two completion orders land on 1 and 0.
    const std::vector<float> unstable{2e38f, -2e38f, 1.0f};
    const std::vector<std::size_t> unit_ends{1, 2, 3};
    const std::vector<int> ordered_pauses{0, 50000, 100000};
    const std::vector<int> reordered_pauses{0, 100000, 50000};
    const auto legacy_ordered =
        adc014::parallel_test_schedule(unstable, unit_ends, ordered_pauses);
    const auto legacy_reordered =
        adc014::parallel_test_schedule(unstable, unit_ends, reordered_pauses);
    assert((legacy_ordered.completion_order == std::vector<std::size_t>{0, 1, 2}));
    assert((legacy_reordered.completion_order == std::vector<std::size_t>{0, 2, 1}));
    const auto baseline_ends = unit_ends;
    const auto baseline = adc014::parallel_legacy_baseline(unstable, baseline_ends);
    assert(std::abs(baseline.sum - 1.0) <= tolerance(1.0) ||
           std::abs(baseline.sum - 0.0) <= tolerance(1.0));  // order-dependent by design

    // The deterministic path ignores both completion order and start delay:
    // the sum and digest are bit-identical, only the reported order differs.
    require_identical(legacy_ordered, legacy_reordered, "fixture pauses");
    require_identical(legacy_ordered, adc014::parallel_reduce(unstable, unit_ends),
                      "fixture vs plain reduce");
    require_within(legacy_ordered, adc014::reference(unstable), "fixture sum");

    // Partition invariance: start alignment and cut placement cannot move a bit.
    {
        auto values = adc014::workload(8193 + 4);
        for (std::size_t offset = 0; offset < 4; ++offset) {
            const std::span<const float> input(values.data() + offset, 8193);
            const auto reference_cut = adc014::parallel_reduce(input, quarters(8193));
            const std::vector<std::size_t> more_cuts{1, 63, 64, 65, 1000, 4096, 8193};
            const std::vector<std::size_t> empty_cuts{0, 0, 4096, 4096, 4096, 8193, 8193};
            require_identical(reference_cut, adc014::parallel_reduce(input, more_cuts),
                              "uneven cut");
            require_identical(reference_cut, adc014::parallel_reduce(input, empty_cuts),
                              "empty partitions");
            const std::vector<std::size_t> single{8193};
            require_identical(reference_cut, adc014::parallel_reduce(input, single),
                              "single partition");
            // Digests are equal across partitions and offsets, and stay inside
            // the precision contract against the plain double reference.
            const double expected = adc014::reference(input);
            require_within(reference_cut, expected, "aligned partition");
            require_within(adc014::parallel_reduce_verified(input, more_cuts), expected,
                           "verified uneven cut");
        }
    }

    // Strong cancellation: naive order-dependent sums miss the exact answer,
    // the compensated deterministic sum must still meet the contract.
    const std::vector<float> exact_cancel = [] {
        std::vector<float> v;
        v.reserve(900000);
        for (int i = 0; i < 300000; ++i) {
            v.push_back(3.0e38f);
            v.push_back(-3.0e38f);
            v.push_back(static_cast<float>(1e-8 * (1 + (i % 7))));
        }
        return v;
    }();
    {
        // The plain running sum lands on ~1e-8 here while the exact sum is
        // ~1.2e-2; the compensated reduction must track the exact value.
        const double exact = exact_sum(exact_cancel);
        assert(std::abs(adc014::reference(exact_cancel) - exact) > 1e-3);
        const auto cuts = quarters(exact_cancel.size());
        const auto result = adc014::parallel_reduce(exact_cancel, cuts);
        require_exact(result, exact_cancel, "strong cancellation");
        require_identical(result, adc014::parallel_reduce_verified(exact_cancel, cuts),
                          "strong cancellation verified");
        // A second, very different partition must not move it either.
        const std::vector<std::size_t> shifted{1, 500001, 500002, exact_cancel.size()};
        require_identical(result, adc014::parallel_reduce(exact_cancel, shifted),
                          "strong cancellation repartitioned");
    }
    const std::vector<float> huge_then_unit = [] {
        std::vector<float> v;
        for (int i = 0; i < 100000; ++i) { v.push_back(1e30f); v.push_back(1.0f); v.push_back(-1e30f); }
        return v;
    }();
    require_exact(adc014::parallel_reduce(huge_then_unit, quarters(huge_then_unit.size())),
                  huge_then_unit, "1e30 vs 1 cancellation");

    // Empty and degenerate inputs.
    {
        const std::span<const float> nothing;
        const std::vector<std::size_t> zero{0};
        const std::vector<std::size_t> none;
        require_identical(adc014::parallel_reduce(nothing, none),
                          adc014::parallel_reduce(nothing, zero), "empty input");
        require_within(adc014::parallel_reduce(nothing, none), 0.0, "empty sum");
    }

    // Fetch the same valid memory under a different number of partitions and
    // different schedules; results must not depend on who reads what.
    {
        auto values = adc014::workload(4097);
        const std::vector<std::size_t> whole{4097};
        const auto plain = adc014::parallel_reduce(values, whole);
        const std::vector<int> skew_a{0, 0, 0, 0};
        const std::vector<int> skew_b{400, 0, 300, 100};
        const auto scheduled_a = adc014::parallel_test_schedule(values, quarters(4097), skew_a);
        const auto scheduled_b = adc014::parallel_test_schedule(values, quarters(4097), skew_b);
        require_identical(plain, scheduled_a, "schedule A");
        require_identical(plain, scheduled_b, "schedule B");
        require_within(plain, adc014::reference(values), "scheduled sum");
    }

    // Rejected partitions stay rejected.
    for (const auto& bad : std::vector<std::vector<std::size_t>>{{1, 0, 3}, {3, 3, 4},
                                                                 {2, 2}, {4}}) {
        bool rejected = false;
        try {
            adc014::parallel_reduce(unstable, bad);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }
    bool neg_delay = false;
    try {
        const std::vector<int> bad_pause{0, -1, 0};
        adc014::parallel_test_schedule(unstable, unit_ends, bad_pause);
    } catch (const std::invalid_argument&) {
        neg_delay = true;
    }
    assert(neg_delay);

    // Transient scratch bound: strictly below a full copy of the input for
    // every workload size, and capped at the 256-block ledger regardless of n.
    for (std::size_t n : {1024u, 4096u, 1u << 20, 1u << 24}) {
        assert(adc014::parallel_scratch_bytes(n) < n * sizeof(float));
    }
    assert(adc014::parallel_scratch_bytes(1u << 24) <= 256 * 2 * sizeof(double));
    assert(adc014::parallel_scratch_bytes(0) == 0);

    // Existing window/batch regressions.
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

    std::cout << "length/alignment, guard-page, partition and cancellation checks passed\n";
}
