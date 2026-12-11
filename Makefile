CXX ?= c++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror
SOURCES = src/workload.cpp src/vector.cpp src/tails.cpp src/parallel.cpp src/window.cpp src/batch.cpp

build:
	mkdir -p build

build/test: $(SOURCES) src/guard.cpp tests/test.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/guard.cpp tests/test.cpp -o $@

build/bench: $(SOURCES) src/bench.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench.cpp -o $@

build/bench_parallel: $(SOURCES) src/bench_parallel.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench_parallel.cpp -o $@

build/bench_batch: $(SOURCES) src/bench_batch.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench_batch.cpp -o $@

check: build/test
	./build/test
	./build/test replay > build/replay-a.txt
	./build/test replay > build/replay-b.txt
	cmp build/replay-a.txt build/replay-b.txt

bench: build/bench
	./build/bench

parallel-bench: build/bench_parallel
	./build/bench_parallel

batch-bench: build/bench_batch
	./build/bench_batch

.PHONY: build check bench parallel-bench batch-bench
