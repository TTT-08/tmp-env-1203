#include <cuda.h>
#include <cupti.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <vector>

extern "C" {
struct DeviceInterval {
  uint64_t start, end;
  uint32_t lane, kind;
};
}

namespace {
constexpr CUpti_ActivityKind kinds[] = {
    CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY,
    CUPTI_ACTIVITY_KIND_MEMCPY2, CUPTI_ACTIVITY_KIND_MEMSET};
std::mutex lock;
std::vector<DeviceInterval> records;
std::atomic<unsigned long long> dropped{0};
uint32_t contextId = 0, streamIds[2];

void CUPTIAPI request(uint8_t** buffer, size_t* size, size_t* maxRecords) {
  constexpr size_t bytes = 1 << 20;
  void* memory = nullptr;
  if (posix_memalign(&memory, 8, bytes) != 0) {
    ++dropped;
    *buffer = nullptr;
    *size = 0;
  } else {
    *buffer = static_cast<uint8_t*>(memory);
    *size = bytes;
  }
  *maxRecords = 0;
}

template<class Activity>
void append(const CUpti_Activity* raw) {
  const auto& record = *reinterpret_cast<const Activity*>(raw);
  if (record.contextId != contextId) return;
  for (uint32_t lane = 0; lane < 2; ++lane) {
    if (record.streamId != streamIds[lane]) continue;
    if (record.start == 0 || record.end <= record.start) ++dropped;
    else records.push_back({record.start, record.end, lane,
                            static_cast<uint32_t>(raw->kind)});
  }
}

void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t* buffer,
                       size_t, size_t validBytes) {
  if (validBytes != 0) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity* record = nullptr;
    try {
      while (true) {
        const auto result = cuptiActivityGetNextRecord(buffer, validBytes, &record);
        if (result == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if (result != CUPTI_SUCCESS) {
          ++dropped;
          break;
        }
        switch (record->kind) {
          case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: append<CUpti_ActivityKernel9>(record); break;
          case CUPTI_ACTIVITY_KIND_MEMCPY: append<CUpti_ActivityMemcpy6>(record); break;
          case CUPTI_ACTIVITY_KIND_MEMCPY2: append<CUpti_ActivityMemcpyPtoP4>(record); break;
          case CUPTI_ACTIVITY_KIND_MEMSET: append<CUpti_ActivityMemset4>(record); break;
          default: break;
        }
      }
    } catch (...) {
      ++dropped;
    }
  }
  size_t lost = 0;
  if (cuptiActivityGetNumDroppedRecords(context, stream, &lost) == CUPTI_SUCCESS)
    dropped += lost;
  std::free(buffer);
}
}  // namespace

extern "C" int deviceTraceStart(CUstream first, CUstream second) {
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) return -1;
  auto result = cuptiGetContextId(context, &contextId);
  if (result == CUPTI_SUCCESS) result = cuptiGetStreamIdEx(context, first, 0, &streamIds[0]);
  if (result == CUPTI_SUCCESS) result = cuptiGetStreamIdEx(context, second, 0, &streamIds[1]);
  if (result != CUPTI_SUCCESS) return result;
  if (streamIds[0] == streamIds[1]) return -2;
  result = cuptiActivityRegisterCallbacks(request, complete);
  if (result != CUPTI_SUCCESS) return result;
  for (const auto kind : kinds) {
    result = cuptiActivityEnable(kind);
    if (result != CUPTI_SUCCESS) return result;
  }
  return 0;
}

extern "C" uint64_t deviceTraceTime() {
  uint64_t now = 0;
  return cuptiGetTimestamp(&now) == CUPTI_SUCCESS ? now : 0;
}

extern "C" int deviceTraceStop() {
  auto result = cuptiActivityFlushAll(0);
  if (result != CUPTI_SUCCESS) return result;
  for (const auto kind : kinds) {
    result = cuptiActivityDisable(kind);
    if (result != CUPTI_SUCCESS) return result;
  }
  return cuptiActivityFlushAll(0);
}

extern "C" size_t deviceTraceRead(DeviceInterval* out, size_t capacity,
                                   unsigned long long* missing) {
  std::lock_guard<std::mutex> guard(lock);
  *missing = dropped.load();
  if (out && capacity >= records.size())
    for (size_t i = 0; i < records.size(); ++i) out[i] = records[i];
  return records.size();
}
