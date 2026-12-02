#include "bench_metrics.h"

#include <array>
#include <atomic>
#include <mutex>
#include <set>

namespace {
using Value = unsigned long long;
using Key = std::array<Value, 4>;
using Clock = std::chrono::steady_clock;
std::atomic<Value> creates{0}, physical{0}, peak{0};
std::atomic<Value> ipc{0}, rdma{0}, maxWorkspace{0}, maxSlices{0};
std::atomic<bool> capture{false};
std::mutex metricsMutex;
std::set<Key> keys;
Value phaseTime[2] = {};
thread_local unsigned scopeDepth = 0;

void recordMax(std::atomic<Value>& counter, Value value) {
  Value previous = counter.load(std::memory_order_relaxed);
  while (previous < value && !counter.compare_exchange_weak(previous, value,
                                                           std::memory_order_relaxed)) {}
}
}  // namespace

namespace bench {
ColdScope::ColdScope(Phase phase)
    : phase_(phase), enabled_(capture.load(std::memory_order_relaxed)),
      outermost_(enabled_ && scopeDepth++ == 0) {
  if (outermost_) start_ = Clock::now();
}

ColdScope::~ColdScope() {
  if (!enabled_) return;
  --scopeDepth;
  if (!outermost_) return;
  const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
      Clock::now() - start_).count();
  std::lock_guard<std::mutex> lock(metricsMutex);
  if (capture.load(std::memory_order_relaxed)) phaseTime[static_cast<int>(phase_)] += elapsed;
}

void collective(uint64_t communicator, uint64_t operation, size_t count, int datatype) {
  if (!capture.load(std::memory_order_relaxed)) return;
  std::lock_guard<std::mutex> lock(metricsMutex);
  if (capture.load(std::memory_order_relaxed))
    keys.insert({communicator, operation, count, static_cast<Value>(datatype)});
}

void allocated(size_t bytes) {
  ++creates;
  recordMax(peak, physical.fetch_add(bytes) + bytes);
}
void released(size_t bytes) { physical.fetch_sub(bytes); }
void ipcRegistration() { ++ipc; }
void rdmaRegistration() { ++rdma; }
void plan(size_t bytes, size_t slices) {
  recordMax(maxWorkspace, bytes);
  recordMax(maxSlices, slices);
}
}  // namespace bench

extern "C" __attribute__((visibility("default"))) void cocclBenchBeginCold() {
  std::lock_guard<std::mutex> lock(metricsMutex);
  keys.clear();
  phaseTime[0] = phaseTime[1] = 0;
  capture.store(true);
}

// Passing a null key buffer returns the number of keys needed for a read.
// A subsequent call copies four values per key in stable order.
extern "C" __attribute__((visibility("default"))) size_t cocclBenchReadCold(
    Value* out, size_t capacity, Value* nanoseconds) {
  std::lock_guard<std::mutex> lock(metricsMutex);
  capture.store(false);
  if (nanoseconds) {
    nanoseconds[0] = phaseTime[0];
    nanoseconds[1] = phaseTime[1];
  }
  if (out && capacity >= keys.size()) {
    for (const auto& key : keys)
      for (Value value : key) *out++ = value;
  }
  return keys.size();
}

extern "C" __attribute__((visibility("default"))) void cocclBenchReadCounters(Value* out) {
  out[0] = creates.load();
  out[1] = peak.load();
  out[2] = physical.load();
  out[3] = ipc.load();
  out[4] = rdma.load();
  out[5] = maxWorkspace.load();
  out[6] = maxSlices.load();
}

extern "C" __attribute__((visibility("default"))) void cocclBenchResetPeak() {
  peak.store(physical.load());
}
