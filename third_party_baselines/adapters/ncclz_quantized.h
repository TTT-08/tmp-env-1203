#ifndef NCCLZ_QUANTIZED_H_
#define NCCLZ_QUANTIZED_H_

#include <cuda_runtime.h>
#include <nccl.h>
#include <stddef.h>
#include <stdint.h>

// The caller supplies ordinary int32 staging buffers and one int32 status
// words. No hidden device allocation or cache is used by this interface.
enum ncclzQuantizedOp {
  NCCLZ_QUANT_ALLREDUCE = 0,
  NCCLZ_QUANT_ALLGATHER = 1,
  NCCLZ_QUANT_REDUCESCATTER = 2,
  NCCLZ_QUANT_ALLTOALL = 3,
};

struct ncclzQuantizedWorkspace {
  int32_t* input;
  int32_t* output;
  int32_t* status;
};

// count is input elements/rank for AllReduce and AllGather, output
// elements/rank for ReduceScatter, and elements/peer for AllToAll.
// Workspace sizes in elements: input = count * world for RS/A2A, otherwise
// count; output = count * world for AG/A2A, otherwise count; status = 2.
// Stream order: quantize once -> NCCL int32 collective -> dequantize once ->
// aggregate validity across all ranks. After synchronizing the stream, the
// caller must inspect status[0]: 0 means valid, bit 0 means an input on any
// rank was invalid/unrepresentable, bit 1 means a conservative int32
// reduction-overflow bound was exceeded on any rank. On error, output is
// invalid on every rank. status[1] is scratch and has no caller-visible value.
extern "C" ncclResult_t ncclzQuantizedRun(
    ncclzQuantizedOp op, const float* input, float* output, size_t count,
    float step, ncclzQuantizedWorkspace workspace, ncclComm_t comm,
    cudaStream_t stream);

#endif
