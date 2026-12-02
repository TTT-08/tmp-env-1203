// ZipCCL §3.2 Design-2 All-to-All using the existing ZipCCL wire format.
// A native host call keeps the fixed section in flight while the second NCCL
// communicator exchanges dynamic sizes and then the exception bytes.
#include <cuda_runtime.h>
#include <nccl.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <new>

extern "C" size_t zip_static_bytes(size_t);
extern "C" int zip_encode_tiled(const void*,void*,void*,void*,const void*,size_t,int,void*);
extern "C" int zip_encode_static_tiled(const void*,void*,void*,const void*,size_t,int,void*);
extern "C" int zip_encode_dynamic_tiled(const void*,const void*,void*,size_t,int,void*);
extern "C" int zip_decode_tiled(const void*,const void*,void*,const void*,size_t,int,size_t,void*);

namespace {
struct Context {
  int rank=0,world=0;
  int local_per_node=0;
  bool pipeline=false;
  size_t elements=0,per=0,padded=0,stride=0;
  ncclComm_t static_comm=nullptr,dynamic_comm=nullptr;
  cudaStream_t static_stream=nullptr,dynamic_stream=nullptr,codec_stream=nullptr;
  cudaEvent_t ready=nullptr,remote_ready=nullptr,
              static_done=nullptr,dynamic_done=nullptr,payload_done=nullptr;
  uint8_t *send_static=nullptr,*send_dynamic=nullptr;
  uint8_t *recv_static=nullptr,*recv_dynamic=nullptr;
  uint32_t *counts=nullptr,*send_meta=nullptr,*recv_meta=nullptr;
  int *recv_bases=nullptr;
  uint32_t *host_send=nullptr,*host_recv=nullptr;
  bool trace=false;
  cudaEvent_t phase[13]{};
};
enum Phase {EncodeStart,EncodeEnd,StaticStart,StaticEnd,
            MetaStart,MetaEnd,DynamicStart,DynamicEnd,DecodeStart,DecodeEnd,
            RemoteEncodeEnd,LocalStaticStart,LocalStaticEnd};

__global__ void pack_meta(const uint32_t* counts,const int* bases,
                          uint32_t* meta,int world) {
  int peer=blockIdx.x*blockDim.x+threadIdx.x;
  if(peer<world) {meta[peer*2]=counts[peer];meta[peer*2+1]=(uint32_t)bases[peer];}
}
__global__ void unpack_bases(const uint32_t* meta,int* bases,int world) {
  int peer=blockIdx.x*blockDim.x+threadIdx.x;
  if(peer<world)bases[peer]=(int)meta[peer*2+1];
}

void release(Context* c) {
  if(!c)return;
  if(c->static_comm)ncclCommDestroy(c->static_comm);
  if(c->dynamic_comm)ncclCommDestroy(c->dynamic_comm);
  if(c->ready)cudaEventDestroy(c->ready);
  if(c->remote_ready)cudaEventDestroy(c->remote_ready);
  if(c->static_done)cudaEventDestroy(c->static_done);
  if(c->dynamic_done)cudaEventDestroy(c->dynamic_done);
  if(c->payload_done)cudaEventDestroy(c->payload_done);
  for(cudaEvent_t event:c->phase)if(event)cudaEventDestroy(event);
  if(c->static_stream)cudaStreamDestroy(c->static_stream);
  if(c->dynamic_stream)cudaStreamDestroy(c->dynamic_stream);
  if(c->codec_stream)cudaStreamDestroy(c->codec_stream);
  cudaFree(c->send_static);cudaFree(c->send_dynamic);
  cudaFree(c->recv_static);cudaFree(c->recv_dynamic);
  cudaFree(c->counts);cudaFree(c->send_meta);cudaFree(c->recv_meta);
  cudaFree(c->recv_bases);
  if(c->host_send)cudaFreeHost(c->host_send);
  if(c->host_recv)cudaFreeHost(c->host_recv);
  delete c;
}

int create(Context* c,const ncclUniqueId* static_id,const ncclUniqueId* dynamic_id) {
  cudaError_t e;
#define CUDA_OK(call) do {e=(call);if(e!=cudaSuccess)return int(e);} while(0)
#define NCCL_OK(call) do {ncclResult_t r=(call);if(r!=ncclSuccess)return -int(r);} while(0)
  CUDA_OK(cudaStreamCreateWithFlags(&c->static_stream,cudaStreamNonBlocking));
  CUDA_OK(cudaStreamCreateWithFlags(&c->dynamic_stream,cudaStreamNonBlocking));
  CUDA_OK(cudaStreamCreateWithFlags(&c->codec_stream,cudaStreamNonBlocking));
  CUDA_OK(cudaEventCreateWithFlags(&c->ready,cudaEventDisableTiming));
  CUDA_OK(cudaEventCreateWithFlags(&c->remote_ready,cudaEventDisableTiming));
  CUDA_OK(cudaEventCreateWithFlags(&c->static_done,cudaEventDisableTiming));
  CUDA_OK(cudaEventCreateWithFlags(&c->dynamic_done,cudaEventDisableTiming));
  CUDA_OK(cudaEventCreateWithFlags(&c->payload_done,cudaEventDisableTiming));
  if(c->trace)for(cudaEvent_t& event:c->phase)CUDA_OK(cudaEventCreate(&event));
  CUDA_OK(cudaMalloc(&c->send_static,c->world*c->stride));
  CUDA_OK(cudaMalloc(&c->send_dynamic,c->world*c->padded));
  CUDA_OK(cudaMalloc(&c->recv_static,c->world*c->stride));
  CUDA_OK(cudaMalloc(&c->recv_dynamic,c->world*c->padded));
  CUDA_OK(cudaMalloc(&c->counts,c->world*sizeof(uint32_t)));
  CUDA_OK(cudaMalloc(&c->send_meta,c->world*2*sizeof(uint32_t)));
  CUDA_OK(cudaMalloc(&c->recv_meta,c->world*2*sizeof(uint32_t)));
  CUDA_OK(cudaMalloc(&c->recv_bases,c->world*sizeof(int)));
  CUDA_OK(cudaMallocHost(&c->host_send,c->world*2*sizeof(uint32_t)));
  CUDA_OK(cudaMallocHost(&c->host_recv,c->world*2*sizeof(uint32_t)));
  NCCL_OK(ncclCommInitRank(&c->static_comm,c->world,*static_id,c->rank));
  NCCL_OK(ncclCommInitRank(&c->dynamic_comm,c->world,*dynamic_id,c->rank));
#undef CUDA_OK
#undef NCCL_OK
  return 0;
}
}

extern "C" int zip_native_get_unique_id(void* bytes,size_t capacity) {
  if(!bytes || capacity<sizeof(ncclUniqueId))return -100;
  ncclUniqueId id;
  ncclResult_t r=ncclGetUniqueId(&id);
  if(r!=ncclSuccess)return -int(r);
  __builtin_memcpy(bytes,&id,sizeof(id));
  return 0;
}
extern "C" size_t zip_native_unique_id_bytes() {return sizeof(ncclUniqueId);}

extern "C" int zip_native_create(void** handle,int rank,int world,size_t elements,
                                  const void* static_id,const void* dynamic_id) {
  if(!handle || !static_id || !dynamic_id || rank<0 || world<1 || rank>=world ||
     !elements || elements%world || elements/world>UINT32_MAX)return -100;
  Context* c=new(std::nothrow) Context;
  if(!c)return -101;
  c->rank=rank;c->world=world;c->elements=elements;c->per=elements/world;
  const char* pipeline=getenv("ZIP_A2A_PIPELINE");
  c->pipeline=pipeline && pipeline[0]=='1';
  const char* local=getenv("ZIP_A2A_GPUS_PER_NODE");
  c->local_per_node=local?atoi(local):0;
  if(c->pipeline && (c->local_per_node<1 ||
                     world!=2*c->local_per_node ||
                     (c->local_per_node&(c->local_per_node-1)))) {
    delete c;return -103;
  }
  const char* trace=getenv("ZIP_NATIVE_PHASE_TRACE");
  c->trace=trace && trace[0]=='1';
  c->padded=((c->per+1023)/1024)*1024;c->stride=zip_static_bytes(c->per);
  int status=create(c,(const ncclUniqueId*)static_id,(const ncclUniqueId*)dynamic_id);
  if(status) {release(c);return status;}
  *handle=c;return 0;
}
extern "C" void zip_native_destroy(void* handle) {release((Context*)handle);}

static int zip_native_alltoall_fused(void* handle,const void* input,
                                    void* output,const void* bases,void* stream) {
  Context* c=(Context*)handle;
  // CUDA's legacy default stream is represented by a null handle.
  if(!c || !input || !output || !bases)return -100;
  auto caller=(cudaStream_t)stream;
  cudaError_t e;
#define CUDA_OK(call) do {e=(call);if(e!=cudaSuccess)return int(e);} while(0)
#define NCCL_OK(call) do {ncclResult_t r=(call);if(r!=ncclSuccess)return -int(r);} while(0)
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[EncodeStart],caller));
  int status=zip_encode_tiled(input,c->send_static,c->send_dynamic,c->counts,
                              bases,c->per,c->world,stream);
  if(status)return status;
  pack_meta<<<(c->world+127)/128,128,0,caller>>>(c->counts,(const int*)bases,
                                                c->send_meta,c->world);
  CUDA_OK(cudaGetLastError());
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[EncodeEnd],caller));
  CUDA_OK(cudaEventRecord(c->ready,caller));
  CUDA_OK(cudaStreamWaitEvent(c->static_stream,c->ready,0));
  CUDA_OK(cudaStreamWaitEvent(c->dynamic_stream,c->ready,0));

  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[StaticStart],c->static_stream));
  CUDA_OK(cudaMemcpyAsync(c->recv_static+c->rank*c->stride,
                          c->send_static+c->rank*c->stride,c->stride,
                          cudaMemcpyDeviceToDevice,c->static_stream));
  NCCL_OK(ncclGroupStart());
  for(int peer=0;peer<c->world;peer++)if(peer!=c->rank) {
    NCCL_OK(ncclSend(c->send_static+peer*c->stride,c->stride,ncclUint8,
                     peer,c->static_comm,c->static_stream));
    NCCL_OK(ncclRecv(c->recv_static+peer*c->stride,c->stride,ncclUint8,
                     peer,c->static_comm,c->static_stream));
  }
  NCCL_OK(ncclGroupEnd());
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[StaticEnd],c->static_stream));
  CUDA_OK(cudaEventRecord(c->static_done,c->static_stream));

  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[MetaStart],c->dynamic_stream));
  CUDA_OK(cudaMemcpyAsync(c->recv_meta+c->rank*2,c->send_meta+c->rank*2,
                          2*sizeof(uint32_t),cudaMemcpyDeviceToDevice,c->dynamic_stream));
  NCCL_OK(ncclGroupStart());
  for(int peer=0;peer<c->world;peer++)if(peer!=c->rank) {
    NCCL_OK(ncclSend(c->send_meta+peer*2,2,ncclUint32,peer,
                     c->dynamic_comm,c->dynamic_stream));
    NCCL_OK(ncclRecv(c->recv_meta+peer*2,2,ncclUint32,peer,
                     c->dynamic_comm,c->dynamic_stream));
  }
  NCCL_OK(ncclGroupEnd());
  CUDA_OK(cudaMemcpyAsync(c->host_send,c->send_meta,c->world*2*sizeof(uint32_t),
                          cudaMemcpyDeviceToHost,c->dynamic_stream));
  CUDA_OK(cudaMemcpyAsync(c->host_recv,c->recv_meta,c->world*2*sizeof(uint32_t),
                          cudaMemcpyDeviceToHost,c->dynamic_stream));
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[MetaEnd],c->dynamic_stream));
  CUDA_OK(cudaStreamSynchronize(c->dynamic_stream));

  for(int peer=0;peer<c->world;peer++)
    if(c->host_send[peer*2]>c->padded || c->host_recv[peer*2]>c->padded)
      return -102;
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[DynamicStart],c->dynamic_stream));
  int self_count=(int)c->host_recv[c->rank*2];
  CUDA_OK(cudaMemcpyAsync(c->recv_dynamic+c->rank*c->padded,
                          c->send_dynamic+c->rank*c->padded,self_count,
                          cudaMemcpyDeviceToDevice,c->dynamic_stream));
  NCCL_OK(ncclGroupStart());
  for(int peer=0;peer<c->world;peer++)if(peer!=c->rank) {
    size_t send_count=c->host_send[peer*2],recv_count=c->host_recv[peer*2];
    if(send_count)NCCL_OK(ncclSend(c->send_dynamic+peer*c->padded,send_count,
                                  ncclUint8,peer,c->dynamic_comm,c->dynamic_stream));
    if(recv_count)NCCL_OK(ncclRecv(c->recv_dynamic+peer*c->padded,recv_count,
                                  ncclUint8,peer,c->dynamic_comm,c->dynamic_stream));
  }
  NCCL_OK(ncclGroupEnd());
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[DynamicEnd],c->dynamic_stream));
  CUDA_OK(cudaEventRecord(c->dynamic_done,c->dynamic_stream));
  CUDA_OK(cudaStreamWaitEvent(caller,c->static_done,0));
  CUDA_OK(cudaStreamWaitEvent(caller,c->dynamic_done,0));
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[DecodeStart],caller));
  unpack_bases<<<(c->world+127)/128,128,0,caller>>>(c->recv_meta,c->recv_bases,c->world);
  CUDA_OK(cudaGetLastError());
  status=zip_decode_tiled(c->recv_static,c->recv_dynamic,output,c->recv_bases,
                          c->per,c->world,c->padded,stream);
  if(c->trace && !status)CUDA_OK(cudaEventRecord(c->phase[DecodeEnd],caller));
#undef CUDA_OK
#undef NCCL_OK
  return status;
}

// Paper Design-2 data flow with two batches of peer tiles. The first encoder
// kernel writes only the cross-node half of the already allocated wire
// buffers. Once that half is ready, its static P2P group advances on the
// static communicator while the same caller stream encodes the node-local
// half. The second existing communicator handles local static P2P, metadata,
// and dynamic exceptions in order. No device staging allocation is added.
static int zip_native_alltoall_pipeline(void* handle,const void* input,
                                       void* output,const void* bases,
                                       void* stream) {
  Context* c=(Context*)handle;
  if(!c || !input || !output || !bases)return -100;
  auto caller=(cudaStream_t)stream;
  cudaError_t e;
#define CUDA_OK(call) do {e=(call);if(e!=cudaSuccess)return int(e);} while(0)
#define NCCL_OK(call) do {ncclResult_t r=(call);if(r!=ncclSuccess)return -int(r);} while(0)
  const int local=c->local_per_node;
  const int remote_first=(c->rank<local)?local:0;
  const int local_first=(c->rank<local)?0:local;
  auto encode_half=[&](int first)->int {
    const auto* src=(const uint16_t*)input+size_t(first)*c->per;
    auto* stat=c->send_static+size_t(first)*c->stride;
    auto* dyn=c->send_dynamic+size_t(first)*c->padded;
    return zip_encode_tiled(src,stat,dyn,c->counts+first,
                            (const int*)bases+first,c->per,local,stream);
  };

  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[EncodeStart],caller));
  int status=encode_half(remote_first);
  if(status)return status;
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[RemoteEncodeEnd],caller));
  CUDA_OK(cudaEventRecord(c->remote_ready,caller));
  status=encode_half(local_first);
  if(status)return status;
  pack_meta<<<(c->world+127)/128,128,0,caller>>>(
      c->counts,(const int*)bases,c->send_meta,c->world);
  CUDA_OK(cudaGetLastError());
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[EncodeEnd],caller));
  CUDA_OK(cudaEventRecord(c->ready,caller));

  CUDA_OK(cudaStreamWaitEvent(c->static_stream,c->remote_ready,0));
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[StaticStart],c->static_stream));
  NCCL_OK(ncclGroupStart());
  for(int peer=remote_first;peer<remote_first+local;peer++) {
    NCCL_OK(ncclSend(c->send_static+size_t(peer)*c->stride,c->stride,
                     ncclUint8,peer,c->static_comm,c->static_stream));
    NCCL_OK(ncclRecv(c->recv_static+size_t(peer)*c->stride,c->stride,
                     ncclUint8,peer,c->static_comm,c->static_stream));
  }
  NCCL_OK(ncclGroupEnd());
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[StaticEnd],c->static_stream));
  CUDA_OK(cudaEventRecord(c->static_done,c->static_stream));

  CUDA_OK(cudaStreamWaitEvent(c->dynamic_stream,c->ready,0));
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[LocalStaticStart],c->dynamic_stream));
  CUDA_OK(cudaMemcpyAsync(c->recv_static+size_t(c->rank)*c->stride,
                          c->send_static+size_t(c->rank)*c->stride,c->stride,
                          cudaMemcpyDeviceToDevice,c->dynamic_stream));
  if(local>1) {
    NCCL_OK(ncclGroupStart());
    for(int peer=local_first;peer<local_first+local;peer++)if(peer!=c->rank) {
      NCCL_OK(ncclSend(c->send_static+size_t(peer)*c->stride,c->stride,
                       ncclUint8,peer,c->dynamic_comm,c->dynamic_stream));
      NCCL_OK(ncclRecv(c->recv_static+size_t(peer)*c->stride,c->stride,
                       ncclUint8,peer,c->dynamic_comm,c->dynamic_stream));
    }
    NCCL_OK(ncclGroupEnd());
  }
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[LocalStaticEnd],c->dynamic_stream));

  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[MetaStart],c->dynamic_stream));
  CUDA_OK(cudaMemcpyAsync(c->recv_meta+c->rank*2,c->send_meta+c->rank*2,
                          2*sizeof(uint32_t),cudaMemcpyDeviceToDevice,
                          c->dynamic_stream));
  NCCL_OK(ncclGroupStart());
  for(int peer=0;peer<c->world;peer++)if(peer!=c->rank) {
    NCCL_OK(ncclSend(c->send_meta+peer*2,2,ncclUint32,peer,
                     c->dynamic_comm,c->dynamic_stream));
    NCCL_OK(ncclRecv(c->recv_meta+peer*2,2,ncclUint32,peer,
                     c->dynamic_comm,c->dynamic_stream));
  }
  NCCL_OK(ncclGroupEnd());
  CUDA_OK(cudaMemcpyAsync(c->host_send,c->send_meta,
                          size_t(c->world)*2*sizeof(uint32_t),
                          cudaMemcpyDeviceToHost,c->dynamic_stream));
  CUDA_OK(cudaMemcpyAsync(c->host_recv,c->recv_meta,
                          size_t(c->world)*2*sizeof(uint32_t),
                          cudaMemcpyDeviceToHost,c->dynamic_stream));
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[MetaEnd],c->dynamic_stream));
  CUDA_OK(cudaStreamSynchronize(c->dynamic_stream));
  for(int peer=0;peer<c->world;peer++)
    if(c->host_send[peer*2]>c->padded || c->host_recv[peer*2]>c->padded)
      return -102;

  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[DynamicStart],c->dynamic_stream));
  int self_count=(int)c->host_recv[c->rank*2];
  CUDA_OK(cudaMemcpyAsync(c->recv_dynamic+size_t(c->rank)*c->padded,
                          c->send_dynamic+size_t(c->rank)*c->padded,
                          self_count,cudaMemcpyDeviceToDevice,c->dynamic_stream));
  NCCL_OK(ncclGroupStart());
  for(int peer=0;peer<c->world;peer++)if(peer!=c->rank) {
    size_t send_count=c->host_send[peer*2],recv_count=c->host_recv[peer*2];
    if(send_count)NCCL_OK(ncclSend(c->send_dynamic+size_t(peer)*c->padded,
                                  send_count,ncclUint8,peer,c->dynamic_comm,
                                  c->dynamic_stream));
    if(recv_count)NCCL_OK(ncclRecv(c->recv_dynamic+size_t(peer)*c->padded,
                                  recv_count,ncclUint8,peer,c->dynamic_comm,
                                  c->dynamic_stream));
  }
  NCCL_OK(ncclGroupEnd());
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[DynamicEnd],c->dynamic_stream));
  CUDA_OK(cudaEventRecord(c->dynamic_done,c->dynamic_stream));
  CUDA_OK(cudaStreamWaitEvent(caller,c->static_done,0));
  CUDA_OK(cudaStreamWaitEvent(caller,c->dynamic_done,0));
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[DecodeStart],caller));
  unpack_bases<<<(c->world+127)/128,128,0,caller>>>(
      c->recv_meta,c->recv_bases,c->world);
  CUDA_OK(cudaGetLastError());
  status=zip_decode_tiled(c->recv_static,c->recv_dynamic,output,c->recv_bases,
                          c->per,c->world,c->padded,stream);
  if(c->trace && !status)CUDA_OK(cudaEventRecord(c->phase[DecodeEnd],caller));
#undef CUDA_OK
#undef NCCL_OK
  return status;
}

extern "C" int zip_native_alltoall(void* handle,const void* input,
                                    void* output,const void* bases,void* stream) {
  auto* c=(Context*)handle;
  if(!c)return -100;
  return (c->pipeline?zip_native_alltoall_pipeline:
          zip_native_alltoall_fused)(handle,input,output,bases,stream);
}

// Compatibility with the current Python loader; not used in this A/B.
extern "C" int zip_native_alltoall_metadata_first(void* handle,
    const void* input,void* output,const void* bases,void* stream) {
  return zip_native_alltoall_fused(handle,input,output,bases,stream);
}

// Split codec pipeline: the static frame (including exact exception counts
// and warp offsets) is generated first. Its NCCL transfer overlaps exception
// byte packing and dynamic-size exchange on two other CUDA streams. No new
// global-memory staging buffer is added; the wire format is unchanged.
extern "C" int zip_native_alltoall_split_static(void* handle,const void* input,
    void* output,const void* bases,void* stream) {
  Context* c=(Context*)handle;
  if(!c || !input || !output || !bases)return -100;
  auto caller=(cudaStream_t)stream;
  cudaError_t e;
#define CUDA_OK(call) do {e=(call);if(e!=cudaSuccess)return int(e);} while(0)
#define NCCL_OK(call) do {ncclResult_t r=(call);if(r!=ncclSuccess)return -int(r);} while(0)
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[EncodeStart],caller));
  int status=zip_encode_static_tiled(input,c->send_static,c->counts,bases,
                                      c->per,c->world,stream);
  if(status)return status;
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[EncodeEnd],caller));
  CUDA_OK(cudaEventRecord(c->ready,caller));
  CUDA_OK(cudaStreamWaitEvent(c->static_stream,c->ready,0));
  CUDA_OK(cudaStreamWaitEvent(c->dynamic_stream,c->ready,0));
  CUDA_OK(cudaStreamWaitEvent(c->codec_stream,c->ready,0));

  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[StaticStart],c->static_stream));
  CUDA_OK(cudaMemcpyAsync(c->recv_static+c->rank*c->stride,
                          c->send_static+c->rank*c->stride,c->stride,
                          cudaMemcpyDeviceToDevice,c->static_stream));
  NCCL_OK(ncclGroupStart());
  for(int peer=0;peer<c->world;peer++)if(peer!=c->rank) {
    NCCL_OK(ncclSend(c->send_static+peer*c->stride,c->stride,ncclUint8,
                     peer,c->static_comm,c->static_stream));
    NCCL_OK(ncclRecv(c->recv_static+peer*c->stride,c->stride,ncclUint8,
                     peer,c->static_comm,c->static_stream));
  }
  NCCL_OK(ncclGroupEnd());
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[StaticEnd],c->static_stream));
  CUDA_OK(cudaEventRecord(c->static_done,c->static_stream));

  status=zip_encode_dynamic_tiled(input,c->send_static,c->send_dynamic,
                                   c->per,c->world,c->codec_stream);
  if(status)return status;
  CUDA_OK(cudaEventRecord(c->payload_done,c->codec_stream));

  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[MetaStart],c->dynamic_stream));
  pack_meta<<<(c->world+127)/128,128,0,c->dynamic_stream>>>(
      c->counts,(const int*)bases,c->send_meta,c->world);
  CUDA_OK(cudaGetLastError());
  CUDA_OK(cudaMemcpyAsync(c->recv_meta+c->rank*2,c->send_meta+c->rank*2,
                          2*sizeof(uint32_t),cudaMemcpyDeviceToDevice,c->dynamic_stream));
  NCCL_OK(ncclGroupStart());
  for(int peer=0;peer<c->world;peer++)if(peer!=c->rank) {
    NCCL_OK(ncclSend(c->send_meta+peer*2,2,ncclUint32,peer,
                     c->dynamic_comm,c->dynamic_stream));
    NCCL_OK(ncclRecv(c->recv_meta+peer*2,2,ncclUint32,peer,
                     c->dynamic_comm,c->dynamic_stream));
  }
  NCCL_OK(ncclGroupEnd());
  CUDA_OK(cudaMemcpyAsync(c->host_send,c->send_meta,c->world*2*sizeof(uint32_t),
                          cudaMemcpyDeviceToHost,c->dynamic_stream));
  CUDA_OK(cudaMemcpyAsync(c->host_recv,c->recv_meta,c->world*2*sizeof(uint32_t),
                          cudaMemcpyDeviceToHost,c->dynamic_stream));
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[MetaEnd],c->dynamic_stream));
  CUDA_OK(cudaStreamSynchronize(c->dynamic_stream));
  for(int peer=0;peer<c->world;peer++)
    if(c->host_send[peer*2]>c->padded || c->host_recv[peer*2]>c->padded)
      return -102;

  CUDA_OK(cudaStreamWaitEvent(c->dynamic_stream,c->payload_done,0));
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[DynamicStart],c->dynamic_stream));
  int self_count=(int)c->host_recv[c->rank*2];
  CUDA_OK(cudaMemcpyAsync(c->recv_dynamic+c->rank*c->padded,
                          c->send_dynamic+c->rank*c->padded,self_count,
                          cudaMemcpyDeviceToDevice,c->dynamic_stream));
  NCCL_OK(ncclGroupStart());
  for(int peer=0;peer<c->world;peer++)if(peer!=c->rank) {
    size_t send_count=c->host_send[peer*2],recv_count=c->host_recv[peer*2];
    if(send_count)NCCL_OK(ncclSend(c->send_dynamic+peer*c->padded,send_count,
                                  ncclUint8,peer,c->dynamic_comm,c->dynamic_stream));
    if(recv_count)NCCL_OK(ncclRecv(c->recv_dynamic+peer*c->padded,recv_count,
                                  ncclUint8,peer,c->dynamic_comm,c->dynamic_stream));
  }
  NCCL_OK(ncclGroupEnd());
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[DynamicEnd],c->dynamic_stream));
  CUDA_OK(cudaEventRecord(c->dynamic_done,c->dynamic_stream));
  CUDA_OK(cudaStreamWaitEvent(caller,c->static_done,0));
  CUDA_OK(cudaStreamWaitEvent(caller,c->dynamic_done,0));
  if(c->trace)CUDA_OK(cudaEventRecord(c->phase[DecodeStart],caller));
  unpack_bases<<<(c->world+127)/128,128,0,caller>>>(c->recv_meta,c->recv_bases,c->world);
  CUDA_OK(cudaGetLastError());
  status=zip_decode_tiled(c->recv_static,c->recv_dynamic,output,c->recv_bases,
                          c->per,c->world,c->padded,stream);
  if(c->trace && !status)CUDA_OK(cudaEventRecord(c->phase[DecodeEnd],caller));
#undef CUDA_OK
#undef NCCL_OK
  return status;
}

extern "C" int zip_native_alltoall_baseline(void* handle,const void* input,
                                             void* output,void* stream) {
  Context* c=(Context*)handle;
  if(!c || !input || !output)return -100;
  auto caller=(cudaStream_t)stream;
  size_t per_bytes=c->per*sizeof(uint16_t);
  cudaError_t e;
#define CUDA_OK(call) do {e=(call);if(e!=cudaSuccess)return int(e);} while(0)
#define NCCL_OK(call) do {ncclResult_t r=(call);if(r!=ncclSuccess)return -int(r);} while(0)
  CUDA_OK(cudaEventRecord(c->ready,caller));
  CUDA_OK(cudaStreamWaitEvent(c->static_stream,c->ready,0));
  CUDA_OK(cudaMemcpyAsync((uint8_t*)output+c->rank*per_bytes,
                          (const uint8_t*)input+c->rank*per_bytes,per_bytes,
                          cudaMemcpyDeviceToDevice,c->static_stream));
  NCCL_OK(ncclGroupStart());
  for(int peer=0;peer<c->world;peer++)if(peer!=c->rank) {
    NCCL_OK(ncclSend((const uint8_t*)input+peer*per_bytes,per_bytes,
                     ncclUint8,peer,c->static_comm,c->static_stream));
    NCCL_OK(ncclRecv((uint8_t*)output+peer*per_bytes,per_bytes,
                     ncclUint8,peer,c->static_comm,c->static_stream));
  }
  NCCL_OK(ncclGroupEnd());
  CUDA_OK(cudaEventRecord(c->static_done,c->static_stream));
  CUDA_OK(cudaStreamWaitEvent(caller,c->static_done,0));
#undef CUDA_OK
#undef NCCL_OK
  return 0;
}

extern "C" size_t zip_native_last_payload_bytes(void* handle) {
  Context* c=(Context*)handle;
  if(!c)return 0;
  size_t total=c->world*c->stride;
  for(int peer=0;peer<c->world;peer++)total+=c->host_send[peer*2];
  return total;
}

// Requires the caller to have synchronized the stream after alltoall.
// The five intervals may overlap; they are not components to add together.
extern "C" int zip_native_phase_ms(void* handle,float* out,size_t capacity) {
  Context* c=(Context*)handle;
  if(!c || !out || capacity<5 || !c->trace)return -100;
  const int pairs[5][2]={{EncodeStart,EncodeEnd},{StaticStart,StaticEnd},
                         {MetaStart,MetaEnd},{DynamicStart,DynamicEnd},
                         {DecodeStart,DecodeEnd}};
  for(int i=0;i<5;i++) {
    cudaError_t e=cudaEventElapsedTime(&out[i],c->phase[pairs[i][0]],
                                      c->phase[pairs[i][1]]);
    if(e!=cudaSuccess)return int(e);
  }
  return 0;
}

extern "C" int zip_native_pipeline_phase_ms(void* handle,float* out,
                                             size_t capacity) {
  Context* c=(Context*)handle;
  if(!c || !out || capacity<3 || !c->trace || !c->pipeline)return -100;
  const int pairs[3][2]={{EncodeStart,RemoteEncodeEnd},
                         {LocalStaticStart,LocalStaticEnd},
                         {StaticStart,StaticEnd}};
  for(int i=0;i<3;i++) {
    cudaError_t e=cudaEventElapsedTime(&out[i],c->phase[pairs[i][0]],
                                      c->phase[pairs[i][1]]);
    if(e!=cudaSuccess)return int(e);
  }
  return 0;
}
