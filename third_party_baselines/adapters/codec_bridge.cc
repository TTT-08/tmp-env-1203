#include "compressor_plugin/detail/coccl_compressor_abi.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
thread_local std::string lastError;

struct StateEntry {
  void* value = nullptr;
  cocclCompressorDestroyStateFn destroy = nullptr;
};

struct Handle {
  void* library = nullptr;
  const cocclCompressorPlugin* plugin = nullptr;
  void* config = nullptr;
  int device = 0;
  cudaStream_t stream = nullptr;
  bool borrowedStream = false;
  std::vector<std::pair<void*, size_t>> scratch;
  std::unordered_map<size_t, std::pair<void*, size_t>> persistent;
  size_t scratchCurrent = 0;
  size_t scratchPeak = 0;
  size_t scratchNext = 0;
  bool noReuse = true;
  size_t allocations = 0;
  size_t releases = 0;
  std::unordered_map<const void*, StateEntry> states;
  std::mutex mutex;
};

int fail(const char* message) {
  lastError = message == nullptr ? "unknown error" : message;
  return 1;
}

int failCuda(cudaError_t result, const char* where) {
  lastError = std::string(where) + ": " + cudaGetErrorString(result);
  return 1;
}

ncclResult_t allocateScratch(void* opaque, size_t bytes,
                             cocclCompressorBufferView* view) {
  if (opaque == nullptr || view == nullptr || bytes == 0) {
    return ncclInvalidArgument;
  }
  Handle* handle = static_cast<Handle*>(opaque);
  if (handle->scratchNext >= handle->scratch.size()) {
    void* pointer = nullptr;
    cudaError_t result = cudaMalloc(&pointer, bytes);
    if (result != cudaSuccess) return ncclUnhandledCudaError;
    handle->scratch.emplace_back(pointer, bytes);
    handle->allocations++;
  } else if (handle->scratch[handle->scratchNext].second < bytes) {
    cudaStreamSynchronize(handle->stream);
    cudaFree(handle->scratch[handle->scratchNext].first);
    void* pointer = nullptr;
    cudaError_t result = cudaMalloc(&pointer, bytes);
    if (result != cudaSuccess) return ncclUnhandledCudaError;
    handle->scratch[handle->scratchNext] = {pointer, bytes};
  }
  const auto& allocation = handle->scratch[handle->scratchNext++];
  handle->scratchCurrent += bytes;
  handle->scratchPeak = std::max(handle->scratchPeak, handle->scratchCurrent);
  *view = {allocation.first, allocation.second};
  return ncclSuccess;
}

ncclResult_t acquirePersistent(void* opaque, size_t slot, size_t bytes,
                              cocclCompressorBufferView* view) {
  if (opaque == nullptr || view == nullptr || bytes == 0) {
    return ncclInvalidArgument;
  }
  Handle* handle = static_cast<Handle*>(opaque);
  auto found = handle->persistent.find(slot);
  if (found == handle->persistent.end() || found->second.second < bytes) {
    if (found != handle->persistent.end()) {
      cudaStreamSynchronize(handle->stream);
      cudaFree(found->second.first);
      handle->persistent.erase(found);
    }
    void* pointer = nullptr;
    if (cudaMalloc(&pointer, bytes) != cudaSuccess) {
      return ncclUnhandledCudaError;
    }
    found = handle->persistent.emplace(slot, std::make_pair(pointer, bytes)).first;
    handle->allocations++;
  }
  *view = {found->second.first, found->second.second};
  return ncclSuccess;
}

ncclResult_t getOrCreateState(void* opaque, const void* typeKey,
                             cocclCompressorCreateStateFn create,
                             cocclCompressorDestroyStateFn destroy,
                             void** output) {
  if (opaque == nullptr || typeKey == nullptr || create == nullptr ||
      destroy == nullptr || output == nullptr) {
    return ncclInvalidArgument;
  }
  Handle* handle = static_cast<Handle*>(opaque);
  auto found = handle->states.find(typeKey);
  if (found == handle->states.end()) {
    void* state = nullptr;
    ncclResult_t result = create(&state);
    if (result != ncclSuccess) return result;
    found = handle->states.emplace(typeKey, StateEntry{state, destroy}).first;
  }
  *output = found->second.value;
  return ncclSuccess;
}

const cocclCompressorHostApi hostApi = {
    COCCL_COMPRESSOR_HOST_API_VERSION, sizeof(cocclCompressorHostApi),
    &allocateScratch, &acquirePersistent, &getOrCreateState};

void releaseScratchCall(Handle* handle) {
  if (handle->noReuse) {
    // run() already synchronized the private stream. All per-execution
    // plugin state is invalidated together with its backing allocations.
    for (auto& item : handle->states) item.second.destroy(item.second.value);
    handle->states.clear();
    for (auto& item : handle->persistent) {cudaFree(item.second.first);handle->releases++;}
    handle->persistent.clear();
    for (const auto& item : handle->scratch) {cudaFree(item.first);handle->releases++;}
    handle->scratch.clear();
  }
  handle->scratchCurrent = 0;
  handle->scratchNext = 0;
}

std::vector<std::pair<std::string, std::string>> parseText(
    const char* text) {
  std::vector<std::pair<std::string, std::string>> result;
  if (text == nullptr || *text == '\0') return result;
  std::string input(text);
  size_t begin = 0;
  while (begin <= input.size()) {
    size_t end = input.find(',', begin);
    std::string item = input.substr(begin, end == std::string::npos
        ? std::string::npos : end - begin);
    size_t equal = item.find('=');
    if (equal == std::string::npos || equal == 0 || equal + 1 == item.size()) {
      result.clear();
      return result;
    }
    result.emplace_back(item.substr(0, equal), item.substr(equal + 1));
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  return result;
}

ncclResult_t run(Handle* handle, cocclCompressorOperation operation,
                 cocclCompressorView input, cocclCompressorView* output,
                 size_t originalElements, ncclDataType_t originalDatatype,
                 int rank, int ranks, int nodes, int devicesPerNode) {
  cocclCompressorExecutionContext execution = {
      sizeof(cocclCompressorExecutionContext), &hostApi, handle,
      handle->stream, handle->device, rank, ranks, nodes, devicesPerNode};
  cocclCompressorCall call = {
      sizeof(cocclCompressorCall), operation, input, output, rank, 1,
      originalDatatype, originalElements, handle->config, &execution,
      handle->config};
  ncclResult_t result = handle->plugin->execute(&call);
  cudaError_t sync = (handle->borrowedStream && !handle->noReuse) ? cudaSuccess : cudaStreamSynchronize(handle->stream);
  releaseScratchCall(handle);
  if (result != ncclSuccess) return result;
  return sync == cudaSuccess ? ncclSuccess : ncclUnhandledCudaError;
}
}  // namespace

extern "C" const char* cocclBridgeLastError() { return lastError.c_str(); }

// Host-plugin extension only: preserves stream ordering, NOT device-kernel fusion.
extern "C" int cocclBridgeBindStream(void* opaque,void* stream) {
  if(!opaque||!stream)return fail("non-null stream required");
  Handle* h=static_cast<Handle*>(opaque);std::lock_guard<std::mutex> lock(h->mutex);
  // No-reuse variant synchronizes before scratch release in run().
  if(h->borrowedStream)return fail("bridge stream already bound");
  if(cudaStreamSynchronize(h->stream)!=cudaSuccess)return fail("stream bind sync failed");
  if(cudaStreamDestroy(h->stream)!=cudaSuccess)return fail("stream bind destroy failed");
  h->stream=static_cast<cudaStream_t>(stream);h->borrowedStream=true;return 0;
}

// Batched framed ABI used to align the legacy-backend adapter with COCCL.
extern "C" int cocclBridgeFramesTyped(void* opaque,int decode,const void* input,
    size_t elementsPerFrame,size_t frames,void* output,size_t stride,
    void* metadata,int rank,int ranks,int nodes,int devicesPerNode,int datatype) {
  if(!opaque||!input||!output||!metadata||!frames||!elementsPerFrame||
     frames>SIZE_MAX/elementsPerFrame||elementsPerFrame*frames>SIZE_MAX/4||
     stride>SIZE_MAX/frames)return fail("invalid frame batch");
  Handle* h=static_cast<Handle*>(opaque);std::lock_guard<std::mutex> lock(h->mutex);
  cudaSetDevice(h->device);
  size_t elements=elementsPerFrame*frames,raw=elements*(datatype==(int)ncclFloat32?4:2),encoded=stride*frames;
  cocclCompressorView plain={decode?output:const_cast<void*>(input),raw,raw,elements,frames,(ncclDataType_t)datatype,nullptr,0};
  cocclCompressorView framed={decode?const_cast<void*>(input):output,encoded,encoded,encoded,frames,ncclInt8,
      static_cast<cocclCompressorFrameMetadata*>(metadata),stride};
  auto result=decode?run(h,cocclCompressorOperationDecompress,framed,&plain,elements,(ncclDataType_t)datatype,rank,ranks,nodes,devicesPerNode):
                     run(h,cocclCompressorOperationCompress,plain,&framed,elements,(ncclDataType_t)datatype,rank,ranks,nodes,devicesPerNode);
  return result==ncclSuccess?0:fail("batched framed codec failed");
}

extern "C" int cocclBridgeDtypeBfloat16() { return (int)ncclBfloat16; }
extern "C" int cocclBridgeDtypeFloat32() { return (int)ncclFloat32; }

extern "C" void* cocclBridgeCreate(const char* library, const char* name,
                                    const char* configText, int device,
                                    int nodes, int devicesPerNode) {
  lastError.clear();
  if (library == nullptr || name == nullptr) {
    fail("library and name are required");
    return nullptr;
  }
  Handle* handle = new Handle();
  const char* noReuse = std::getenv("SHARED_CODEC_NO_REUSE");
  handle->noReuse = !noReuse || std::strcmp(noReuse,"0") != 0;
  handle->device = device;
  if (cudaSetDevice(device) != cudaSuccess ||
      cudaStreamCreate(&handle->stream) != cudaSuccess) {
    fail("failed to initialize CUDA stream");
    delete handle;
    return nullptr;
  }
  handle->library = dlopen(library, RTLD_NOW | RTLD_LOCAL);
  if (handle->library == nullptr) {
    fail(dlerror());
    cudaStreamDestroy(handle->stream);
    delete handle;
    return nullptr;
  }
  auto entry = reinterpret_cast<cocclGetCompressorPluginFn>(
      dlsym(handle->library, COCCL_COMPRESSOR_ENTRY_SYMBOL));
  handle->plugin = entry == nullptr ? nullptr : entry();
  char validation[256] = {};
  if (!cocclValidateCompressorPlugin(name, handle->plugin, validation,
                                     sizeof(validation))) {
    fail(validation);
    dlclose(handle->library);
    cudaStreamDestroy(handle->stream);
    delete handle;
    return nullptr;
  }
  auto parsed = parseText(configText);
  if (configText != nullptr && *configText != '\0' && parsed.empty()) {
    fail("invalid key=value configuration text");
    dlclose(handle->library);
    cudaStreamDestroy(handle->stream);
    delete handle;
    return nullptr;
  }
  std::vector<cocclConfigPair> pairs;
  for (auto& item : parsed) pairs.push_back({item.first.c_str(), item.second.c_str()});
  cocclConfigView view = {pairs.data(), pairs.size()};
  cocclCompressorConfigContext context = {
      cocclCompressorConfigDefault, nodes, devicesPerNode};
  char error[256] = {};
  ncclResult_t result = handle->plugin->parseConfig(
      &view, &context, &handle->config, error, sizeof(error));
  if (result != ncclSuccess) {
    fail(error[0] == '\0' ? "plugin configuration rejected" : error);
    dlclose(handle->library);
    cudaStreamDestroy(handle->stream);
    delete handle;
    return nullptr;
  }
  return handle;
}

extern "C" void cocclBridgeDestroy(void* opaque) {
  if (opaque == nullptr) return;
  Handle* handle = static_cast<Handle*>(opaque);
  std::unique_lock<std::mutex> lock(handle->mutex);
  cudaSetDevice(handle->device);
  cudaStreamSynchronize(handle->stream);
  for (const auto& allocation : handle->scratch) cudaFree(allocation.first);
  handle->scratch.clear();
  for (auto& item : handle->persistent) cudaFree(item.second.first);
  for (auto& item : handle->states) item.second.destroy(item.second.value);
  if (handle->plugin != nullptr) handle->plugin->destroyConfig(handle->config);
  if (handle->library != nullptr) dlclose(handle->library);
  if(!handle->borrowedStream)cudaStreamDestroy(handle->stream);
  lock.unlock();
  delete handle;
}

extern "C" int cocclBridgeAllocationStats(void* opaque, size_t* allocs, size_t* frees) {
  if (!opaque || !allocs || !frees) return 1;
  auto* h=static_cast<Handle*>(opaque);*allocs=h->allocations;*frees=h->releases;return 0;
}

extern "C" int cocclBridgeFramed(void* opaque) {
  if (opaque == nullptr) return 0;
  Handle* handle = static_cast<Handle*>(opaque);
  return (handle->plugin->capabilities & cocclCompressorCapabilityFramed) != 0;
}

extern "C" int cocclBridgeMemory(void* opaque, size_t* scratchPeak,
                                  size_t* scratchReserved,
                                  size_t* persistentBytes) {
  if (opaque == nullptr || scratchPeak == nullptr || scratchReserved == nullptr ||
      persistentBytes == nullptr) {
    return fail("invalid memory query arguments");
  }
  Handle* handle = static_cast<Handle*>(opaque);
  *scratchPeak = handle->scratchPeak;
  *scratchReserved = 0;
  for (const auto& allocation : handle->scratch) {
    if (allocation.second > SIZE_MAX - *scratchReserved) {
      return fail("scratch byte count overflow");
    }
    *scratchReserved += allocation.second;
  }
  *persistentBytes = 0;
  for (const auto& item : handle->persistent) {
    if (item.second.second > SIZE_MAX - *persistentBytes) {
      return fail("persistent byte count overflow");
    }
    *persistentBytes += item.second.second;
  }
  return 0;
}

extern "C" int cocclBridgeBound(void* opaque, size_t elements, int datatype,
                                size_t* bytes) {
  if (opaque == nullptr || bytes == nullptr || elements == 0) {
    return fail("invalid bound arguments");
  }
  Handle* handle = static_cast<Handle*>(opaque);
  cocclCompressorSizeQuery query = {
      sizeof(cocclCompressorSizeQuery), cocclCompressorOperationCompress,
      elements, 1, (ncclDataType_t)datatype, handle->config};
  ncclResult_t result = handle->plugin->getEncodedSizeBound(&query, bytes);
  if (result != ncclSuccess || *bytes == 0) {
    return fail("plugin did not return a compression size bound");
  }
  return 0;
}

extern "C" int cocclBridgeEncode(
    void* opaque, const void* input, size_t elements, int datatype,
    void* output, size_t capacity, void* metadata, int rank, int ranks,
    int nodes, int devicesPerNode, size_t* wireBytes, uint32_t* encoding,
    size_t* slotBytes) {
  if (opaque == nullptr || input == nullptr || output == nullptr ||
      wireBytes == nullptr || encoding == nullptr || slotBytes == nullptr) {
    return fail("invalid encode arguments");
  }
  Handle* handle = static_cast<Handle*>(opaque);
  std::lock_guard<std::mutex> lock(handle->mutex);
  cudaSetDevice(handle->device);
  const size_t typeBytes = datatype == (int)ncclFloat32 ? 4 : 2;
  const bool framed = cocclBridgeFramed(handle) != 0;
  cocclCompressorView in = {const_cast<void*>(input), elements * typeBytes,
      elements * typeBytes, elements, 1, (ncclDataType_t)datatype, nullptr, 0};
  cocclCompressorView out = {output, capacity, capacity, elements, 1,
      (ncclDataType_t)datatype,
      framed ? static_cast<cocclCompressorFrameMetadata*>(metadata) : nullptr,
      framed ? capacity : 0};
  ncclResult_t result = run(handle, cocclCompressorOperationCompress, in, &out,
                            elements, (ncclDataType_t)datatype, rank, ranks,
                            nodes, devicesPerNode);
  if (result != ncclSuccess) return fail("plugin compression failed");
  if (framed) {
    cocclCompressorFrameMetadata host = {};
    cudaError_t copied = cudaMemcpy(&host, metadata, sizeof(host),
                                    cudaMemcpyDeviceToHost);
    if (copied != cudaSuccess || host.reserved != 0 ||
        host.payloadBytes == 0 || host.payloadBytes > capacity ||
        host.encoding > cocclCompressorFrameRaw) {
      return fail("invalid framed metadata");
    }
    *wireBytes = host.payloadBytes;
    *encoding = host.encoding;
    *slotBytes = capacity;
  } else {
    *wireBytes = out.bytes;
    *encoding = out.datatype == COCCL_COMPRESSOR_RAW_PASSTHROUGH
        ? cocclCompressorFrameRaw : cocclCompressorFrameEncoded;
    *slotBytes = out.bytes;
  }
  return 0;
}

extern "C" int cocclBridgeDecode(
    void* opaque, const void* input, size_t wireBytes, uint32_t encoding,
    size_t slotBytes, void* metadata, void* output, size_t elements,
    int datatype, int rank, int ranks, int nodes, int devicesPerNode) {
  if (opaque == nullptr || input == nullptr || output == nullptr ||
      wireBytes == 0 || encoding > cocclCompressorFrameRaw) {
    return fail("invalid decode arguments");
  }
  Handle* handle = static_cast<Handle*>(opaque);
  std::lock_guard<std::mutex> lock(handle->mutex);
  cudaSetDevice(handle->device);
  const size_t typeBytes = datatype == (int)ncclFloat32 ? 4 : 2;
  if (encoding == cocclCompressorFrameRaw) {
    if (wireBytes != elements * typeBytes) return fail("raw size mismatch");
    cudaError_t copied = cudaMemcpyAsync(output, input, wireBytes,
        cudaMemcpyDeviceToDevice, handle->stream);
    if (copied != cudaSuccess) return failCuda(copied, "raw copy");
    copied = cudaStreamSynchronize(handle->stream);
    return copied == cudaSuccess ? 0 : failCuda(copied, "raw sync");
  }
  const bool framed = cocclBridgeFramed(handle) != 0;
  if (framed) {
    cocclCompressorFrameMetadata host = {
        wireBytes, cocclCompressorFrameEncoded, 0};
    cudaError_t copied = cudaMemcpy(metadata, &host, sizeof(host),
                                    cudaMemcpyHostToDevice);
    if (copied != cudaSuccess) return failCuda(copied, "metadata copy");
  }
  cocclCompressorView in = {const_cast<void*>(input),
      framed ? slotBytes : wireBytes, framed ? slotBytes : wireBytes,
      framed ? slotBytes : wireBytes, 1, ncclInt8,
      framed ? static_cast<cocclCompressorFrameMetadata*>(metadata) : nullptr,
      framed ? slotBytes : 0};
  cocclCompressorView out = {output, elements * typeBytes,
      elements * typeBytes, elements, 1, (ncclDataType_t)datatype, nullptr, 0};
  ncclResult_t result = run(handle, cocclCompressorOperationDecompress, in,
                            &out, elements, (ncclDataType_t)datatype, rank,
                            ranks, nodes, devicesPerNode);
  return result == ncclSuccess ? 0 : fail("plugin decompression failed");
}


