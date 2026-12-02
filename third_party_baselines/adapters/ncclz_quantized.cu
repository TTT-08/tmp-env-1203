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
  ncclResult_t result = ncclCommCount(comm, &world);
  if (result != ncclSuccess) return result;
  if (world <= 0 || count > (size_t(1) << 30) / size_t(world))
    return ncclInvalidArgument;
  size_t inputCount = (op == NCCLZ_QUANT_REDUCESCATTER || op == NCCLZ_QUANT_ALLTOALL)
                          ? count * world : count;
  size_t outputCount = (op == NCCLZ_QUANT_ALLGATHER || op == NCCLZ_QUANT_ALLTOALL)
                           ? count * world : count;

  if (nz_quantize(input, workspace.input, inputCount, step,
                  workspace.status, stream) != cudaSuccess)
    return ncclUnhandledCudaError;
  if (op == NCCLZ_QUANT_ALLREDUCE || op == NCCLZ_QUANT_REDUCESCATTER) {
    int32_t limit = std::numeric_limits<int32_t>::max() / world;
    ncclzCheckReductionBound<<<(inputCount + 255) / 256, 256, 0, stream>>>(
        workspace.input, inputCount, limit, workspace.status);
    if (cudaGetLastError() != cudaSuccess) return ncclUnhandledCudaError;
  }

  if (op == NCCLZ_QUANT_ALLREDUCE) {
    result = ncclAllReduce(workspace.input, workspace.output, count,
                           ncclInt32, ncclSum, comm, stream);
  } else if (op == NCCLZ_QUANT_ALLGATHER) {
    result = ncclAllGather(workspace.input, workspace.output, count,
                           ncclInt32, comm, stream);
  } else if (op == NCCLZ_QUANT_REDUCESCATTER) {
    result = ncclReduceScatter(workspace.input, workspace.output, count,
                               ncclInt32, ncclSum, comm, stream);
  } else {
    result = ncclGroupStart();
    if (result != ncclSuccess) return result;
    for (int peer = 0; peer < world && result == ncclSuccess; ++peer) {
      result = ncclSend(workspace.input + size_t(peer) * count, count,
                        ncclInt32, peer, comm, stream);
      if (result == ncclSuccess)
        result = ncclRecv(workspace.output + size_t(peer) * count, count,
                          ncclInt32, peer, comm, stream);
    }
    ncclResult_t endResult = ncclGroupEnd();
    if (result == ncclSuccess) result = endResult;
  }
  if (result != ncclSuccess) return result;
  if (nz_dequantize(workspace.output, output, outputCount, step, stream) != cudaSuccess)
    return ncclUnhandledCudaError;
  ncclzSplitStatus<<<1, 1, 0, stream>>>(workspace.status);
  if (cudaGetLastError() != cudaSuccess) return ncclUnhandledCudaError;
  result = ncclAllReduce(workspace.status, workspace.status, 2,
                         ncclInt32, ncclSum, comm, stream);
  if (result != ncclSuccess) return result;
  ncclzCombineStatus<<<1, 1, 0, stream>>>(workspace.status);
  if (cudaGetLastError() != cudaSuccess) return ncclUnhandledCudaError;
  return ncclSuccess;
}
