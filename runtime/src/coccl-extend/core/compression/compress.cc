#include "core/compression/compress.h"
#include "stage_lifetime.h"

#include "comm.h"
#include "core/compression/reduce_extend.h"
#include "core/memory/coccl_buffer_management.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cerrno>

ncclResult_t ncclCompress(
    void* compressor, const cocclCompressorView& input,
    cocclCompressorView* output, int rank, cudaStream_t stream) {
  return cocclExecuteCompressor(
      compressor, compressor, cocclCompressorOperationCompress, input,
      output, rank, 0, input.datatype, input.elements, stream);
}

ncclResult_t ncclDecompress(
    void* compressor, const cocclCompressorView& input,
    cocclCompressorView* output, cudaStream_t stream) {
  if (input.datatype == COCCL_COMPRESSOR_RAW_PASSTHROUGH) {
    if (input.bytes > output->capacityBytes) return ncclInvalidUsage;
    CUDACHECK(cudaMemcpyAsync(output->data, input.data, input.bytes,
                              cudaMemcpyDeviceToDevice, stream));
    output->bytes = input.bytes;
    return ncclSuccess;
  }
  return cocclExecuteCompressor(
      compressor, compressor, cocclCompressorOperationDecompress, input,
      output, -1, 0, output->datatype, output->elements, stream);
}

ncclResult_t ncclDecompressReduce(
    void* compressor, ncclComm_t ownerComm,
    const cocclCompressorView& input, cocclCompressorView* output,
    size_t reduceChunks, cudaStream_t stream) {
  if (input.frameMetadata == nullptr &&
      input.datatype != COCCL_COMPRESSOR_RAW_PASSTHROUGH &&
      cocclCompressorSupports(
          compressor, cocclCompressorCapabilityDecompressReduce)) {
    return cocclExecuteCompressor(
        compressor, compressor,
        cocclCompressorOperationDecompressReduce, input, output, -1,
        reduceChunks, output->datatype, output->elements, stream);
  }

  const size_t decompressedElements = output->elements * reduceChunks;
  const size_t decompressedBytes =
      decompressedElements * (size_t)ncclTypeSize(output->datatype);
  cocclBufferHandle workspace = {};
  ncclResult_t result = cocclStageGetBuffer(
      ownerComm, decompressedBytes, stream, &workspace);
  if (result == ncclSuccess) {
    cocclCompressorView decompressed = {
        workspace.ptr, workspace.bytes, decompressedBytes,
        decompressedElements, input.chunks, output->datatype, nullptr, 0};
    result = ncclDecompress(compressor, input, &decompressed, stream);
  }
  if (result == ncclSuccess) {
    result = ncclReduceChunk(
        workspace.ptr, output->elements, output->data, output->datatype,
        reduceChunks, stream);
  }
  if (result == ncclSuccess) {
    output->bytes =
        output->elements * (size_t)ncclTypeSize(output->datatype);
    output->chunks = input.chunks / reduceChunks;
  }
  const ncclResult_t releaseResult = cocclStageReleaseBuffer(&workspace, stream);
  return result == ncclSuccess ? releaseResult : result;
}

ncclResult_t ncclDecompReduceComp(
    void* decoder, void* encoder, ncclComm_t ownerComm,
    const cocclCompressorView& input, cocclCompressorView* output,
    size_t reduceChunks, ncclDataType_t originalDatatype,
    size_t originalElements, cudaStream_t stream) {
  if (input.frameMetadata == nullptr &&
      input.datatype != COCCL_COMPRESSOR_RAW_PASSTHROUGH &&
      cocclCompressorDescriptor(decoder) ==
          cocclCompressorDescriptor(encoder) &&
      cocclCompressorSupports(
          decoder, cocclCompressorCapabilityDecompressReduceCompress)) {
    const ncclResult_t fused = cocclExecuteCompressor(
        encoder, decoder,
        cocclCompressorOperationDecompressReduceCompress, input, output,
        -1, reduceChunks, originalDatatype, originalElements, stream);
    if (fused != ncclInvalidUsage) return fused;
  }

  const size_t decompressedElements = originalElements * reduceChunks;
  // Opt-in ZFP staging bound for flat, block-aligned FP32 TwoShot AR.
  // Do not apply to framed codecs, multi-output shapes, tails or fused codecs.
  const char* batchText=std::getenv("COCCL_ZFP_REDUCE_BATCH");
  if (batchText && *batchText && input.frameMetadata==nullptr &&
      originalDatatype==ncclFloat32 && originalElements%4==0 &&
      input.chunks==reduceChunks && reduceChunks>1 &&
      input.bytes%reduceChunks==0 && input.elements%reduceChunks==0 &&
      std::strcmp(cocclCompressorDescriptor(decoder)->name,"zfp")==0) {
    char* end=nullptr;errno=0;unsigned long parsed=std::strtoul(batchText,&end,10);
    if(errno||*end||!parsed||parsed>reduceChunks)return ncclInvalidArgument;
    size_t batch=parsed,rowBytes=originalElements*sizeof(float);
    if(originalElements>SIZE_MAX/sizeof(float)/(batch+1))return ncclInvalidArgument;
    cocclBufferHandle staging={};
    ncclResult_t status=cocclStageGetBuffer(ownerComm,rowBytes*(batch+1),stream,&staging);
    if(status!=ncclSuccess)return status;
    if(cudaMemsetAsync(staging.ptr,0,rowBytes,stream)!=cudaSuccess)status=ncclUnhandledCudaError;
    const size_t encodedStride=input.bytes/reduceChunks;
    for(size_t start=0;start<reduceChunks&&status==ncclSuccess;start+=batch){
      size_t count=std::min(batch,reduceChunks-start);
      cocclCompressorView encoded=input;
      encoded.data=static_cast<char*>(input.data)+start*encodedStride;
      encoded.bytes=encoded.capacityBytes=count*encodedStride;
      encoded.elements=input.elements/reduceChunks*count;encoded.chunks=count;
      cocclCompressorView plain={static_cast<char*>(staging.ptr)+rowBytes,rowBytes*batch,rowBytes*count,
        originalElements*count,count,originalDatatype,nullptr,0};
      status=ncclDecompress(decoder,encoded,&plain,stream);
      if(status==ncclSuccess)status=ncclReduceChunk(staging.ptr,originalElements,staging.ptr,
        originalDatatype,count+1,stream);
    }
    if(status==ncclSuccess){
      cocclCompressorView reduced={staging.ptr,rowBytes,rowBytes,originalElements,1,originalDatatype,nullptr,0};
      status=ncclCompress(encoder,reduced,output,ownerComm->rank,stream);
    }
    const ncclResult_t released=cocclStageReleaseBuffer(&staging,stream);
    return status==ncclSuccess?released:status;
  }
  const size_t decompressedBytes =
      decompressedElements * (size_t)ncclTypeSize(originalDatatype);
  const size_t reducedBytes =
      originalElements * (size_t)ncclTypeSize(originalDatatype);
  cocclBufferHandle workspace = {};
  ncclResult_t result = cocclStageGetBuffer(
      ownerComm, decompressedBytes, stream, &workspace);
  if (result == ncclSuccess) {
    cocclCompressorView decompressed = {
        workspace.ptr, workspace.bytes, decompressedBytes,
        decompressedElements, input.chunks, originalDatatype, nullptr, 0};
    result = ncclDecompress(decoder, input, &decompressed, stream);
  }
  if (result == ncclSuccess) {
    result = ncclReduceChunk(
        workspace.ptr, originalElements, workspace.ptr, originalDatatype,
        reduceChunks, stream);
  }
  if (result == ncclSuccess) {
    const cocclCompressorView reduced = {
        workspace.ptr, reducedBytes, reducedBytes, originalElements,
        input.chunks / reduceChunks, originalDatatype, nullptr, 0};
    result = ncclCompress(
        encoder, reduced, output, ownerComm->rank, stream);
  }
  const ncclResult_t releaseResult = cocclStageReleaseBuffer(&workspace, stream);
  return result == ncclSuccess ? releaseResult : result;
}
