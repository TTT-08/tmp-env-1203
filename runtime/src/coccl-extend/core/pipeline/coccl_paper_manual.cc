// Matched experimental baseline: single-node, fixed codec, TwoShot, depth=1.
// Shares codec kernels/communication APIs, but never invokes the planner/executor.
#include "core/pipeline/coccl_paper_manual.h"
#include "core/pipeline/coccl_pipeline_internal.h"
#include "core/runtime/coccl_prepared_call.h"
#include "core/compression/compress.h"
#include "core/memory/coccl_buffer_management.h"
#include "comm.h"
#include "checks.h"
#include <algorithm>
#include <array>
#include <map>

namespace {
using Capacities=std::array<size_t,4>;

ncclResult_t manualShape(const cocclInfo& info,void* codec,Capacities* cap,size_t* arena) {
  const size_t ranks=info.comm->nRanks, chunk=info.count/ranks;
  size_t raw=0,rawChunk=0,a=0,c=0;
  if (!cocclPipelineCheckedMultiply(info.count,(size_t)ncclTypeSize(info.datatype),&raw) ||
      !cocclPipelineCheckedMultiply(chunk,(size_t)ncclTypeSize(info.datatype),&rawChunk)) return ncclInvalidArgument;
  NCCLCHECK(cocclGetCompressorEncodedSizeBound(codec,cocclCompressorOperationCompress,
      info.count,ranks,info.datatype,&a));
  NCCLCHECK(cocclGetCompressorEncodedSizeBound(codec,cocclCompressorOperationCompress,
      chunk,1,info.datatype,&c));
  a=std::min(a,raw); c=std::min(c,rawChunk);
  if (cocclCompressorSupports(codec,cocclCompressorCapabilityDecompressReduceCompress)) {
    size_t fused=0;
    NCCLCHECK(cocclGetCompressorEncodedSizeBound(codec,cocclCompressorOperationDecompressReduceCompress,
        chunk,1,info.datatype,&fused));
    if (fused<=rawChunk) c=std::max(c,fused);
  }
  size_t gathered=0;
  if (!cocclPipelineCheckedMultiply(c,ranks,&gathered) ||
      !cocclAlignPipelineBytes(a,&(*cap)[0]) || !cocclAlignPipelineBytes(a,&(*cap)[1]) ||
      !cocclAlignPipelineBytes(c,&(*cap)[2]) || !cocclAlignPipelineBytes(gathered,&(*cap)[3])) return ncclInvalidArgument;
  *arena=0;
  for (int i=1;i<4;++i) {
    size_t adjacent=0;
    if (!cocclPipelineCheckedAdd((*cap)[i-1],(*cap)[i],&adjacent)) return ncclInvalidArgument;
    *arena=std::max(*arena,adjacent);
  }
  return ncclSuccess;
}

ncclResult_t manualSequence(const cocclInfo& info,void* codec,const Capacities& cap,void* const ptr[4]) {
  const size_t ranks=info.comm->nRanks,raw=info.count*(size_t)ncclTypeSize(info.datatype);
  cocclCompressorView input={const_cast<void*>(info.sendbuff),raw,raw,info.count,ranks,info.datatype,nullptr,0};
  cocclCompressorView encoded={ptr[0],cap[0],0,0,ranks,ncclInt8,nullptr,0};
  NCCLCHECK(ncclCompress(codec,input,&encoded,info.comm->rank,info.stream));
  if (encoded.bytes%ranks || encoded.bytes>cap[1]) return ncclInvalidUsage;
  ncclCollConfig_t config=NCCL_COLLCONFIG_INITIALIZER;
  config.userProfilerTag=info.profilerTag;
  NCCLCHECK(ncclAlltoAllConfig(encoded.data,ptr[1],encoded.bytes/ranks,ncclUint8,info.comm,info.stream,&config));
  cocclCompressorView exchanged=encoded;
  exchanged.data=ptr[1]; exchanged.capacityBytes=cap[1];
  cocclCompressorView reduced={ptr[2],cap[2],0,0,1,ncclInt8,nullptr,0};
  NCCLCHECK(ncclDecompReduceComp(codec,codec,info.comm,exchanged,&reduced,ranks,
                                info.datatype,info.count/ranks,info.stream));
  if (reduced.bytes>cap[3]/ranks) return ncclInvalidUsage;
  NCCLCHECK(ncclAllGatherConfig(reduced.data,ptr[3],reduced.bytes,ncclUint8,info.comm,info.stream,&config));
  cocclCompressorView gathered=reduced;
  gathered.data=ptr[3]; gathered.capacityBytes=cap[3]; gathered.bytes*=ranks;
  gathered.elements*=ranks; gathered.chunks*=ranks;
  cocclCompressorView output={info.recvbuff,raw,0,info.count,ranks,info.datatype,nullptr,0};
  return ncclDecompress(codec,gathered,&output,info.stream);
}

struct IndependentWindows {
  Capacities capacity={}; void* ptr[4]={}; ncclWindow_t window[4]={}; void* ordinary[4]={};
  cudaEvent_t done=nullptr; cudaStream_t lastStream=nullptr; bool recorded=false;
};
thread_local std::map<ncclComm_t,IndependentWindows> independent;

ncclResult_t destroyWindows(ncclComm_t comm,IndependentWindows& w) {
  ncclResult_t result=ncclSuccess;
  auto keep=[&](ncclResult_t r){ if(result==ncclSuccess) result=r; };
  if (w.recorded && cudaEventSynchronize(w.done)!=cudaSuccess) result=ncclUnhandledCudaError;
  for (int i=0;i<4;++i) {
    if(w.window[i]) keep(ncclCommWindowDeregister(comm,w.window[i]));
    if(w.ordinary[i]) keep(ncclCommDeregister(comm,w.ordinary[i]));
    if(w.ptr[i]) keep(ncclMemFree(w.ptr[i]));
  }
  if(w.done && cudaEventDestroy(w.done)!=cudaSuccess) keep(ncclUnhandledCudaError);
  INFO(COCCL_MEMORY,"COCCL_PAPER_MANUAL_WINDOWS rank=%d phase=release result=%d",comm->rank,(int)result);
  w={}; return result;
}

ncclResult_t getWindows(const cocclInfo& info,const Capacities& cap,IndependentWindows** result) {
  auto& w=independent[info.comm];
  if (w.capacity!=cap) {
    NCCLCHECK(destroyWindows(info.comm,w));
    int symmetric=0; size_t total=0; ncclResult_t status=ncclSuccess;
    for (int i=0;i<4 && status==ncclSuccess;++i) {
      status=ncclMemAlloc(&w.ptr[i],cap[i]);
      if (status==ncclSuccess) status=ncclCommWindowRegister(info.comm,w.ptr[i],cap[i],&w.window[i],NCCL_WIN_COLL_SYMMETRIC);
      if (status==ncclSuccess && !w.window[i]) status=ncclCommRegister(info.comm,w.ptr[i],cap[i],&w.ordinary[i]);
      symmetric+=w.window[i]!=nullptr; total+=cap[i];
    }
    if (status==ncclSuccess && cudaEventCreateWithFlags(&w.done,cudaEventDisableTiming)!=cudaSuccess) status=ncclUnhandledCudaError;
    if (status!=ncclSuccess) { (void)destroyWindows(info.comm,w); return status; }
    w.capacity=cap;
    INFO(COCCL_MEMORY,"COCCL_PAPER_MANUAL_WINDOWS rank=%d phase=create windows=4 symmetric=%d bytes=%zu",info.comm->rank,symmetric,total);
  }
  if (w.recorded && w.lastStream!=info.stream) CUDACHECK(cudaStreamWaitEvent(info.stream,w.done,0));
  *result=&w; return ncclSuccess;
}
} // namespace

ncclResult_t cocclPaperManualTwoShot(const cocclPreparedCall* prepared,bool separateWindows) {
  const cocclInfo& info=prepared->info;
  void* codec=prepared->compressors.get(cocclCompressionScope::Intra);
  if (info.comm->nNodes!=1 || info.datatype!=ncclFloat32 || info.count==0 || info.count%(size_t)info.comm->nRanks ||
      !codec || cocclCompressorSupports(codec,cocclCompressorCapabilityFramed)) return ncclInvalidUsage;
  Capacities cap; size_t arena=0;
  NCCLCHECK(manualShape(info,codec,&cap,&arena));
  INFO(COCCL_PIPELINE,"COCCL_PAPER_MANUAL rank=%d mode=%s bytes=%zu arena=%zu depth=1",info.comm->rank,
       separateWindows?"independent_windows":"shared_arena",info.count*(size_t)ncclTypeSize(info.datatype),arena);
  if (separateWindows) {
    IndependentWindows* w=nullptr; NCCLCHECK(getWindows(info,cap,&w));
    ncclResult_t result=manualSequence(info,codec,cap,w->ptr);
    if (result!=ncclSuccess) (void)cudaStreamSynchronize(info.stream);
    if (cudaEventRecord(w->done,info.stream)!=cudaSuccess) return ncclUnhandledCudaError;
    w->recorded=true; w->lastStream=info.stream; return result;
  }
  cocclBufferHandle lease={};
  NCCLCHECK(cocclGetBufferForComm(info.comm,info.comm,arena,cocclBufferRegistrationKind::Symmetric,info.stream,&lease));
  char* base=static_cast<char*>(lease.ptr);
  void* ptr[4]={base,base+arena-cap[1],base,base+arena-cap[3]};
  ncclResult_t result=manualSequence(info,codec,cap,ptr);
  if (result!=ncclSuccess) (void)cudaStreamSynchronize(info.stream);
  const ncclResult_t released=cocclReleaseBuffer(&lease,info.stream);
  return result==ncclSuccess?released:result;
}

ncclResult_t cocclPaperManualCommDestroy(ncclComm_t comm) {
  auto found=independent.find(comm);
  if(found==independent.end()) return ncclSuccess;
  ncclResult_t result=destroyWindows(comm,found->second);
  independent.erase(found); return result;
}
