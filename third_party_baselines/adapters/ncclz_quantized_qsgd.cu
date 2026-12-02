#include "ncclz_qsgd_kernel.cuh"
#include "ncclz_quantized.h"
#include <dlfcn.h>
#include <string>
static decltype(&ncclAllGather) bound_ncclAllGather=nullptr;
static decltype(&ncclAllReduce) bound_ncclAllReduce=nullptr;
static decltype(&ncclCommCount) bound_ncclCommCount=nullptr;
static decltype(&ncclGroupEnd) bound_ncclGroupEnd=nullptr;
static decltype(&ncclGroupStart) bound_ncclGroupStart=nullptr;
static decltype(&ncclRecv) bound_ncclRecv=nullptr;
static decltype(&ncclReduceScatter) bound_ncclReduceScatter=nullptr;
static decltype(&ncclSend) bound_ncclSend=nullptr;
extern "C" int benchNcclzBind(const char* path) {
static void* handle=nullptr; static std::string bound_path;
if(handle) return bound_path==path ? 0 : 1;
bound_path=path;
handle=dlopen(path,RTLD_NOW|RTLD_LOCAL|RTLD_DEEPBIND); if(!handle)return 2;
bound_ncclAllGather=reinterpret_cast<decltype(&ncclAllGather)>(dlsym(handle,"ncclAllGather"));if(!bound_ncclAllGather)return 3;
bound_ncclAllReduce=reinterpret_cast<decltype(&ncclAllReduce)>(dlsym(handle,"ncclAllReduce"));if(!bound_ncclAllReduce)return 3;
bound_ncclCommCount=reinterpret_cast<decltype(&ncclCommCount)>(dlsym(handle,"ncclCommCount"));if(!bound_ncclCommCount)return 3;
bound_ncclGroupEnd=reinterpret_cast<decltype(&ncclGroupEnd)>(dlsym(handle,"ncclGroupEnd"));if(!bound_ncclGroupEnd)return 3;
bound_ncclGroupStart=reinterpret_cast<decltype(&ncclGroupStart)>(dlsym(handle,"ncclGroupStart"));if(!bound_ncclGroupStart)return 3;
bound_ncclRecv=reinterpret_cast<decltype(&ncclRecv)>(dlsym(handle,"ncclRecv"));if(!bound_ncclRecv)return 3;
bound_ncclReduceScatter=reinterpret_cast<decltype(&ncclReduceScatter)>(dlsym(handle,"ncclReduceScatter"));if(!bound_ncclReduceScatter)return 3;
bound_ncclSend=reinterpret_cast<decltype(&ncclSend)>(dlsym(handle,"ncclSend"));if(!bound_ncclSend)return 3;
return 0; }
#include "ncclz_quantized.h"

#include <cmath>
#include <limits>

extern "C" int nz_quantize(const void*, void*, size_t, float, void*, void*);
extern "C" int nz_dequantize(const void*, void*, size_t, float, void*);

// Each rank's absolute contribution must fit this bound for an int32 sum to
// be safe regardless of the values on the other ranks. Rejected values become
// zero so every rank can finish the collective and report the status word.
static __global__ void ncclzCheckReductionBound(
    int32_t* values, size_t count, int32_t limit, int32_t* status) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int64_t value = values[i];
  if (value > limit || value < -int64_t(limit)) {
    values[i] = 0;
    atomicOr(reinterpret_cast<unsigned int*>(status), 2u);
  }
}

static __global__ void ncclzSplitStatus(int32_t* status) {
  int32_t local = status[0];
  status[0] = local & 1;
  status[1] = (local >> 1) & 1;
}

static __global__ void ncclzCombineStatus(int32_t* status) {
  status[0] = (status[0] != 0) | ((status[1] != 0) << 1);
}

extern "C" ncclResult_t ncclzQuantizedRun(
    ncclzQuantizedOp op, const float* input, float* output, size_t count,
    float step, ncclzQuantizedWorkspace workspace, ncclComm_t comm,
    cudaStream_t stream) {
  if (!input || !output || !workspace.input || !workspace.output ||
      !workspace.status || !comm || !count ||
      !std::isfinite(step) || step <= 0 ||
      op < NCCLZ_QUANT_ALLREDUCE || op > NCCLZ_QUANT_ALLTOALL)
    return ncclInvalidArgument;

  int world = 0;
  ncclResult_t result = bound_ncclCommCount(comm, &world);
  if (result != ncclSuccess) return result;
  if (world <= 0 || count > (size_t(1) << 30) / size_t(world))
    return ncclInvalidArgument;
  size_t inputCount = (op == NCCLZ_QUANT_REDUCESCATTER || op == NCCLZ_QUANT_ALLTOALL)
                          ? count * world : count;
  size_t outputCount = (op == NCCLZ_QUANT_ALLGATHER || op == NCCLZ_QUANT_ALLTOALL)
                           ? count * world : count;

  if (benchQsgdQuantize(input, workspace.input, inputCount, step,
                  workspace.status, stream) != cudaSuccess)
    return ncclUnhandledCudaError;
  if (op == NCCLZ_QUANT_ALLREDUCE || op == NCCLZ_QUANT_REDUCESCATTER) {
    int32_t limit = std::numeric_limits<int32_t>::max() / world;
    ncclzCheckReductionBound<<<(inputCount + 255) / 256, 256, 0, stream>>>(
        workspace.input, inputCount, limit, workspace.status);
    if (cudaGetLastError() != cudaSuccess) return ncclUnhandledCudaError;
  }

  if (op == NCCLZ_QUANT_ALLREDUCE) {
    result = bound_ncclAllReduce(workspace.input, workspace.output, count,
                           ncclInt32, ncclSum, comm, stream);
  } else if (op == NCCLZ_QUANT_ALLGATHER) {
    result = bound_ncclAllGather(workspace.input, workspace.output, count,
                           ncclInt32, comm, stream);
  } else if (op == NCCLZ_QUANT_REDUCESCATTER) {
    result = bound_ncclReduceScatter(workspace.input, workspace.output, count,
                               ncclInt32, ncclSum, comm, stream);
  } else {
    result = bound_ncclGroupStart();
    if (result != ncclSuccess) return result;
    for (int peer = 0; peer < world && result == ncclSuccess; ++peer) {
      result = bound_ncclSend(workspace.input + size_t(peer) * count, count,
                        ncclInt32, peer, comm, stream);
      if (result == ncclSuccess)
        result = bound_ncclRecv(workspace.output + size_t(peer) * count, count,
                          ncclInt32, peer, comm, stream);
    }
    ncclResult_t endResult = bound_ncclGroupEnd();
    if (result == ncclSuccess) result = endResult;
  }
  if (result != ncclSuccess) return result;
  if (nz_dequantize(workspace.output, output, outputCount, step, stream) != cudaSuccess)
    return ncclUnhandledCudaError;
  ncclzSplitStatus<<<1, 1, 0, stream>>>(workspace.status);
  if (cudaGetLastError() != cudaSuccess) return ncclUnhandledCudaError;
  result = bound_ncclAllReduce(workspace.status, workspace.status, 2,
                         ncclInt32, ncclSum, comm, stream);
  if (result != ncclSuccess) return result;
  ncclzCombineStatus<<<1, 1, 0, stream>>>(workspace.status);
  if (cudaGetLastError() != cudaSuccess) return ncclUnhandledCudaError;
  return ncclSuccess;
}
