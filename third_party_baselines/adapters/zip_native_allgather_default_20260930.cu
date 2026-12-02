// ZipCCL §3.1 All-Gather candidate. It preserves the existing static and
// exception wire sections, then gathers each section with NCCL AllGather.
// The dynamic section uses the largest actual exception count as the common
// gather width. It occupies the existing world * padded receive capacity.
#include <cuda_runtime.h>
#include <nccl.h>
#include <dlfcn.h>
#include <string>
#include <mutex>
static decltype(&ncclAllGather) bound_ncclAllGather=nullptr;
static decltype(&ncclCommDestroy) bound_ncclCommDestroy=nullptr;
static decltype(&ncclCommInitRank) bound_ncclCommInitRank=nullptr;
static decltype(&ncclGetUniqueId) bound_ncclGetUniqueId=nullptr;
static decltype(&ncclGetVersion) bound_ncclGetVersion=nullptr;
extern "C" int suiteZipBindNccl(const char* path) {
static std::mutex mutex;std::lock_guard<std::mutex> guard(mutex);
static void* handle=nullptr;static std::string current;
if(!path)return 1;if(handle)return current==path?0:1;
handle=dlopen(path,RTLD_NOW|RTLD_LOCAL|RTLD_DEEPBIND);if(!handle)return 2;
bound_ncclAllGather=reinterpret_cast<decltype(&ncclAllGather)>(dlsym(handle,"ncclAllGather"));if(!bound_ncclAllGather){dlclose(handle);handle=nullptr;return 3;}
bound_ncclCommDestroy=reinterpret_cast<decltype(&ncclCommDestroy)>(dlsym(handle,"ncclCommDestroy"));if(!bound_ncclCommDestroy){dlclose(handle);handle=nullptr;return 3;}
bound_ncclCommInitRank=reinterpret_cast<decltype(&ncclCommInitRank)>(dlsym(handle,"ncclCommInitRank"));if(!bound_ncclCommInitRank){dlclose(handle);handle=nullptr;return 3;}
bound_ncclGetUniqueId=reinterpret_cast<decltype(&ncclGetUniqueId)>(dlsym(handle,"ncclGetUniqueId"));if(!bound_ncclGetUniqueId){dlclose(handle);handle=nullptr;return 3;}
bound_ncclGetVersion=reinterpret_cast<decltype(&ncclGetVersion)>(dlsym(handle,"ncclGetVersion"));if(!bound_ncclGetVersion){dlclose(handle);handle=nullptr;return 3;}
current=path;return 0;}
extern "C" int suiteZipNcclVersion(int* version){return bound_ncclGetVersion?bound_ncclGetVersion(version):1;}

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <new>

extern "C" size_t zip_static_bytes(size_t);
extern "C" int zip_encode_tiled(const void*, void*, void*, void*, const void*,
                                 size_t, int, void*);
extern "C" int zip_decode_tiled_compact(const void*, const void*, void*,
                                         const void*, size_t, int, size_t, void*);
extern "C" int zip_decode_tiled_compact_direct(const void*, const void*, void*,
                                                const void*, size_t, int,
                                                size_t, void*);
extern "C" int zip_decode_tiled_compact_prefix(const void*, const void*, void*,
                                                const void*, size_t, int,
                                                size_t, void*);

namespace {
enum Phase { EncodeBegin, EncodeEnd, StaticBegin, StaticEnd,
             MetadataBegin, MetadataEnd, DynamicBegin, DynamicEnd,
             DecodeBegin, DecodeEnd };

struct Context {
  int rank=0, world=0;
  size_t elements=0, padded=0, stride=0, last_payload=0;
  ncclComm_t static_comm=nullptr, dynamic_comm=nullptr;
  cudaStream_t static_stream=nullptr, dynamic_stream=nullptr;
  cudaEvent_t ready=nullptr, static_done=nullptr, dynamic_done=nullptr;
  cudaEvent_t phase[10]{};
  bool trace=false;
  bool direct_decode=false;
  bool prefix_decode=false;
  uint8_t *send_static=nullptr, *send_dynamic=nullptr;
  uint8_t *recv_static=nullptr, *recv_dynamic=nullptr;
  uint32_t *count=nullptr, *send_meta=nullptr, *recv_meta=nullptr;
  uint32_t *host_recv=nullptr;
  int *recv_bases=nullptr;
};

__global__ void pack_meta(const uint32_t* count, const int* base,
                          uint32_t* meta) {
  if(threadIdx.x==0) {meta[0]=count[0];meta[1]=(uint32_t)base[0];}
}

__global__ void unpack_bases(const uint32_t* meta, int* bases, int world) {
  int rank=blockIdx.x*blockDim.x+threadIdx.x;
  if(rank<world)bases[rank]=(int)meta[2*rank+1];
}

void release(Context* c) {
  if(!c)return;
  if(c->static_comm)bound_ncclCommDestroy(c->static_comm);
  if(c->dynamic_comm)bound_ncclCommDestroy(c->dynamic_comm);
  if(c->ready)cudaEventDestroy(c->ready);
  if(c->static_done)cudaEventDestroy(c->static_done);
  if(c->dynamic_done)cudaEventDestroy(c->dynamic_done);
  for(auto event:c->phase)if(event)cudaEventDestroy(event);
  if(c->static_stream)cudaStreamDestroy(c->static_stream);
  if(c->dynamic_stream)cudaStreamDestroy(c->dynamic_stream);
  cudaFree(c->send_static);cudaFree(c->send_dynamic);
  cudaFree(c->recv_static);cudaFree(c->recv_dynamic);
  cudaFree(c->count);cudaFree(c->send_meta);cudaFree(c->recv_meta);
  cudaFree(c->recv_bases);
  if(c->host_recv)cudaFreeHost(c->host_recv);
  delete c;
}

int create(Context* c, const ncclUniqueId* static_id,
           const ncclUniqueId* dynamic_id) {
  cudaError_t e;
#define CU(call) do {e=(call);if(e!=cudaSuccess)return int(e);} while(0)
#define NC(call) do {auto r=(call);if(r!=ncclSuccess)return -int(r);} while(0)
  CU(cudaStreamCreateWithFlags(&c->static_stream,cudaStreamNonBlocking));
  CU(cudaStreamCreateWithFlags(&c->dynamic_stream,cudaStreamNonBlocking));
  CU(cudaEventCreateWithFlags(&c->ready,cudaEventDisableTiming));
  CU(cudaEventCreateWithFlags(&c->static_done,cudaEventDisableTiming));
  CU(cudaEventCreateWithFlags(&c->dynamic_done,cudaEventDisableTiming));
  if(c->trace)for(auto& event:c->phase)CU(cudaEventCreate(&event));
  CU(cudaMalloc(&c->send_static,c->stride));
  CU(cudaMalloc(&c->send_dynamic,c->padded));
  CU(cudaMalloc(&c->recv_static,size_t(c->world)*c->stride));
  CU(cudaMalloc(&c->recv_dynamic,size_t(c->world)*c->padded));
  CU(cudaMalloc(&c->count,sizeof(uint32_t)));
  CU(cudaMalloc(&c->send_meta,2*sizeof(uint32_t)));
  CU(cudaMalloc(&c->recv_meta,size_t(c->world)*2*sizeof(uint32_t)));
  CU(cudaMalloc(&c->recv_bases,size_t(c->world)*sizeof(int)));
  CU(cudaMallocHost(&c->host_recv,size_t(c->world)*2*sizeof(uint32_t)));
  NC(bound_ncclCommInitRank(&c->static_comm,c->world,*static_id,c->rank));
  NC(bound_ncclCommInitRank(&c->dynamic_comm,c->world,*dynamic_id,c->rank));
#undef CU
#undef NC
  return 0;
}
}

extern "C" size_t zip_ag_candidate_unique_id_bytes() {return sizeof(ncclUniqueId);}
extern "C" int zip_ag_candidate_get_unique_id(void* dst,size_t capacity) {
  if(!dst || capacity<sizeof(ncclUniqueId))return -100;
  ncclUniqueId id;
  auto r=bound_ncclGetUniqueId(&id);
  if(r!=ncclSuccess)return -int(r);
  __builtin_memcpy(dst,&id,sizeof(id));
  return 0;
}

extern "C" int zip_ag_candidate_create(void** handle,int rank,int world,
                                         size_t elements,const void* static_id,
                                         const void* dynamic_id) {
  if(!handle || !static_id || !dynamic_id || rank<0 || rank>=world ||
     world<1 || !elements || elements>UINT32_MAX)return -100;
  Context* c=new(std::nothrow) Context;
  if(!c)return -101;
  c->rank=rank;c->world=world;c->elements=elements;
  c->padded=((elements+1023)/1024)*1024;
  c->stride=zip_static_bytes(elements);
  const char* trace=getenv("ZIP_AG_CANDIDATE_TRACE");
  c->trace=trace && trace[0]=='1';
  const char* direct=getenv("ZIP_AG_DIRECT_DECODE");
  c->direct_decode=direct && direct[0]=='1';
  const char* prefix=getenv("ZIP_AG_PREFIX_DECODE");
  c->prefix_decode=prefix && prefix[0]=='1';
  int status=create(c,(const ncclUniqueId*)static_id,
                    (const ncclUniqueId*)dynamic_id);
  if(status){release(c);return status;}
  *handle=c;
  return 0;
}

extern "C" void zip_ag_candidate_destroy(void* handle) {
  release((Context*)handle);
}

extern "C" int zip_ag_candidate_call(void* handle,const void* input,void* output,
                                      const void* base,void* stream) {
  auto c=(Context*)handle;
  if(!c || !input || !output || !base)return -100;
  auto caller=(cudaStream_t)stream;
  cudaError_t e;
#define CU(call) do {e=(call);if(e!=cudaSuccess)return int(e);} while(0)
#define NC(call) do {auto r=(call);if(r!=ncclSuccess)return -int(r);} while(0)
  if(c->trace)CU(cudaEventRecord(c->phase[EncodeBegin],caller));
  int status=zip_encode_tiled(input,c->send_static,c->send_dynamic,c->count,
                              base,c->elements,1,stream);
  if(status)return status;
  pack_meta<<<1,1,0,caller>>>(c->count,(const int*)base,c->send_meta);
  CU(cudaGetLastError());
  if(c->trace)CU(cudaEventRecord(c->phase[EncodeEnd],caller));
  CU(cudaEventRecord(c->ready,caller));
  CU(cudaStreamWaitEvent(c->static_stream,c->ready,0));
  CU(cudaStreamWaitEvent(c->dynamic_stream,c->ready,0));

  if(c->trace)CU(cudaEventRecord(c->phase[StaticBegin],c->static_stream));
  NC(bound_ncclAllGather(c->send_static,c->recv_static,c->stride,ncclUint8,
                   c->static_comm,c->static_stream));
  if(c->trace)CU(cudaEventRecord(c->phase[StaticEnd],c->static_stream));
  CU(cudaEventRecord(c->static_done,c->static_stream));

  if(c->trace)CU(cudaEventRecord(c->phase[MetadataBegin],c->dynamic_stream));
  NC(bound_ncclAllGather(c->send_meta,c->recv_meta,2,ncclUint32,
                   c->dynamic_comm,c->dynamic_stream));
  CU(cudaMemcpyAsync(c->host_recv,c->recv_meta,
                     size_t(c->world)*2*sizeof(uint32_t),
                     cudaMemcpyDeviceToHost,c->dynamic_stream));
  if(c->trace)CU(cudaEventRecord(c->phase[MetadataEnd],c->dynamic_stream));
  CU(cudaStreamSynchronize(c->dynamic_stream));

  uint32_t max_count=0;
  for(int rank=0;rank<c->world;rank++) {
    uint32_t count=c->host_recv[rank*2];
    if(count>c->elements)return -102;
    if(count>max_count)max_count=count;
  }
  c->last_payload=c->stride+max_count;
  uint32_t own_count=c->host_recv[c->rank*2];
  if(max_count>own_count)
    CU(cudaMemsetAsync(c->send_dynamic+own_count,0,max_count-own_count,
                       c->dynamic_stream));
  if(c->trace)CU(cudaEventRecord(c->phase[DynamicBegin],c->dynamic_stream));
  if(max_count)
    NC(bound_ncclAllGather(c->send_dynamic,c->recv_dynamic,max_count,ncclUint8,
                     c->dynamic_comm,c->dynamic_stream));
  if(c->trace)CU(cudaEventRecord(c->phase[DynamicEnd],c->dynamic_stream));
  CU(cudaEventRecord(c->dynamic_done,c->dynamic_stream));

  CU(cudaStreamWaitEvent(caller,c->static_done,0));
  CU(cudaStreamWaitEvent(caller,c->dynamic_done,0));
  if(c->trace)CU(cudaEventRecord(c->phase[DecodeBegin],caller));
  unpack_bases<<<(c->world+127)/128,128,0,caller>>>(c->recv_meta,
                                                       c->recv_bases,c->world);
  CU(cudaGetLastError());
  if(c->prefix_decode)
    status=zip_decode_tiled_compact_prefix(c->recv_static,c->recv_dynamic,
                                           output,c->recv_bases,c->elements,
                                           c->world,max_count,stream);
  else if(c->direct_decode)
    status=zip_decode_tiled_compact_direct(c->recv_static,c->recv_dynamic,
                                           output,c->recv_bases,c->elements,
                                           c->world,max_count,stream);
  else
    status=zip_decode_tiled_compact(c->recv_static,c->recv_dynamic,output,
                                    c->recv_bases,c->elements,c->world,
                                    max_count,stream);
  if(c->trace && !status)CU(cudaEventRecord(c->phase[DecodeEnd],caller));
#undef CU
#undef NC
  return status;
}

extern "C" size_t zip_ag_candidate_last_payload_bytes(void* handle) {
  auto c=(Context*)handle;
  return c?c->last_payload:0;
}

// Read only after the caller has synchronized its stream.
extern "C" int zip_ag_candidate_phase_ms(void* handle,float* out,size_t capacity) {
  auto c=(Context*)handle;
  if(!c || !c->trace || !out || capacity<5)return -100;
  const int pairs[5][2]={{EncodeBegin,EncodeEnd},{StaticBegin,StaticEnd},
                         {MetadataBegin,MetadataEnd},{DynamicBegin,DynamicEnd},
                         {DecodeBegin,DecodeEnd}};
  for(int i=0;i<5;i++) {
    auto e=cudaEventElapsedTime(&out[i],c->phase[pairs[i][0]],
                                c->phase[pairs[i][1]]);
    if(e!=cudaSuccess)return int(e);
  }
  return 0;
}
