#include "lease_metrics.h"
#include <atomic>
#include <mutex>
#include <vector>

namespace {
struct EventPair {
  cudaEvent_t start, end;
  bool slot;
};
std::atomic<unsigned long long> reuse{0}, multi{0}, waits{0}, slotWaits{0};
std::mutex mutex;
std::vector<EventPair> pending;
double allWaitMs = 0, slotWaitMs = 0;

ncclResult_t collectCompleted() {
  for (auto it = pending.begin(); it != pending.end();) {
    const cudaError_t status = cudaEventQuery(it->end);
    if (status == cudaErrorNotReady) {
      ++it;
      continue;
    }
    float ms = 0;
    if (status != cudaSuccess ||
        cudaEventElapsedTime(&ms, it->start, it->end) != cudaSuccess)
      return ncclUnhandledCudaError;
    allWaitMs += ms;
    if (it->slot) slotWaitMs += ms;
    cudaEventDestroy(it->start);
    cudaEventDestroy(it->end);
    it = pending.erase(it);
  }
  return ncclSuccess;
}
}  // namespace

void suiteLeaseReuse() { ++reuse; }
void suiteLeaseConcurrent() { ++multi; }

ncclResult_t suiteLeaseWait(cudaEvent_t retired, cudaStream_t stream, bool finishOnHost) {
  EventPair events = {nullptr, nullptr, !finishOnHost};
  const bool queued =
      cudaEventCreate(&events.start) == cudaSuccess &&
      cudaEventCreate(&events.end) == cudaSuccess &&
      cudaEventRecord(events.start, stream) == cudaSuccess &&
      cudaStreamWaitEvent(stream, retired, 0) == cudaSuccess &&
      cudaEventRecord(events.end, stream) == cudaSuccess;
  if (!queued || (finishOnHost && cudaEventSynchronize(events.end) != cudaSuccess)) {
    if (events.start) cudaEventDestroy(events.start);
    if (events.end) cudaEventDestroy(events.end);
    return ncclUnhandledCudaError;
  }
  std::lock_guard<std::mutex> lock(mutex);
  pending.push_back(events);
  ++waits;
  if (events.slot) ++slotWaits;
  return collectCompleted();
}

extern "C" __attribute__((visibility("default"))) int suiteLeaseSnapshot(
    unsigned long long* counts, double* ms) {
  if (!counts || !ms) return ncclInvalidArgument;
  std::lock_guard<std::mutex> lock(mutex);
  const auto result = collectCompleted();
  counts[0] = reuse.load();
  counts[1] = multi.load();
  counts[2] = waits.load();
  *ms = allWaitMs;
  return result;
}

extern "C" __attribute__((visibility("default"))) int cocclBenchSlotWait(
    unsigned long long* count, double* ms) {
  if (!count || !ms) return ncclInvalidArgument;
  std::lock_guard<std::mutex> lock(mutex);
  const auto result = collectCompleted();
  *count = slotWaits.load();
  *ms = slotWaitMs;
  return result;
}
