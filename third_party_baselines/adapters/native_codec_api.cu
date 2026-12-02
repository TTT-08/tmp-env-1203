// Native host-side codec extension. This is NOT persistent-kernel codec fusion.
// All per-call metadata exchange uses the selected library's GPU collectives;
// no Python peer loop or Gloo metadata exchange occurs inside Run.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nccl.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <cstdlib>
#include <map>

extern "C" {
void* cocclBridgeCreate(const char*,const char*,const char*,int,int,int);
void cocclBridgeDestroy(void*);
int cocclBridgeBindStream(void*,void*);
int cocclBridgeFramesTyped(void*,int,const void*,size_t,size_t,void*,size_t,void*,int,int,int,int,int);
const char* cocclBridgeLastError();
int cocclBridgeBound(void*,size_t,int,size_t*);
int cocclBridgeFramed(void*);
int cocclBridgeEncode(void*,const void*,size_t,int,void*,size_t,void*,int,int,int,int,size_t*,uint32_t*,size_t*);
int cocclBridgeDecode(void*,const void*,size_t,uint32_t,size_t,void*,void*,size_t,int,int,int,int,int);
int cocclBridgeMemory(void*,size_t*,size_t*,size_t*);
int cocclBridgeAllocationStats(void*,size_t*,size_t*);
}
namespace {
thread_local std::string last;
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void result(ncclResult_t e){if(e!=ncclSuccess)throw std::runtime_error("backend collective failed: "+std::to_string((int)e));}
void codec_result(int e){if(e)throw std::runtime_error(cocclBridgeLastError());}
size_t product(size_t a,size_t b){if(b&&a>SIZE_MAX/b)throw std::runtime_error("size overflow");return a*b;}
struct Device {
 void* ptr=nullptr;size_t bytes=0;
 Device()=default;Device(const Device&)=delete;Device&operator=(const Device&)=delete;
 ~Device(){cudaFree(ptr);}
 void alloc(size_t n){if(!n)return;check(cudaMalloc(&ptr,n));bytes=n;}
 uint8_t* at(size_t n=0){return (uint8_t*)ptr+n;}
};
struct Backend {
 void* library=nullptr;std::string path;
 decltype(&ncclCommSplit) split=nullptr;decltype(&ncclCommDestroy) destroy=nullptr;
 decltype(&ncclAllGather) ag=nullptr;decltype(&ncclSend) send=nullptr;
 decltype(&ncclRecv) recv=nullptr;decltype(&ncclGroupStart) begin=nullptr;
 decltype(&ncclGroupEnd) end=nullptr;
 template<class T>T sym(const char*n){auto p=dlsym(library,n);if(!p)throw std::runtime_error(std::string("missing ")+n);return reinterpret_cast<T>(p);}
 Backend(const char*p):path(p){
  library=dlopen(p,RTLD_NOW|RTLD_LOCAL|RTLD_DEEPBIND);if(!library)throw std::runtime_error(dlerror());
  ag=sym<decltype(ag)>("ncclAllGather");send=sym<decltype(send)>("ncclSend");recv=sym<decltype(recv)>("ncclRecv");
  split=sym<decltype(split)>("ncclCommSplit");destroy=sym<decltype(destroy)>("ncclCommDestroy");
  begin=sym<decltype(begin)>("ncclGroupStart");end=sym<decltype(end)>("ncclGroupEnd");
 }
 ~Backend(){if(library)dlclose(library);}
};
struct Subcomms {ncclComm_t intra=nullptr,inter=nullptr;std::shared_ptr<Backend> backend;};
std::map<ncclComm_t,Subcomms> groups;
std::mutex groupLock;
Subcomms subcomms(std::shared_ptr<Backend>b,ncclComm_t parent,int rank,int local){
 std::lock_guard<std::mutex> g(groupLock);
 auto it=groups.find(parent);if(it!=groups.end())return it->second;
 Subcomms c;c.backend=b;
 result(b->split(parent,rank/local,rank,&c.intra,nullptr));
 result(b->split(parent,rank%local,rank,&c.inter,nullptr));
 groups.emplace(parent,c);return c;
}
__global__ void hierarchy_pack_bytes(const uint8_t*x,uint8_t*y,size_t n,int world,int local,size_t width){
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
 size_t chunk=(n/world)*width,total=n*width;int nodes=world/local;
 for(;i<total;i+=(size_t)gridDim.x*blockDim.x){
  size_t dest=i/chunk,source=(dest%nodes)*local+dest/nodes;y[i]=x[source*chunk+i%chunk];
 }
}
struct CodecHandle {
 void* p=nullptr;
 ~CodecHandle(){if(p)cocclBridgeDestroy(p);}
};
__global__ void sum_rows(const float*x,float*y,size_t n,int rows){
 size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;
 for(;i<n;i+=gridDim.x*(size_t)blockDim.x){float v=0;for(int r=0;r<rows;r++)v+=x[(size_t)r*n+i];y[i]=v;}
}
__global__ void sum_rows_bf16(const __nv_bfloat16*x,__nv_bfloat16*y,size_t n,int rows){
 size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;
 for(;i<n;i+=gridDim.x*(size_t)blockDim.x){float v=0;for(int r=0;r<rows;r++)v+=__bfloat162float(x[(size_t)r*n+i]);y[i]=__float2bfloat16(v);}
}
struct Plan {
 struct Frame {uint64_t bytes;uint32_t mode,reserved;};
 std::shared_ptr<Backend> backend;CodecHandle codec;
 ncclComm_t comm;cudaStream_t stream=nullptr;int op,rank,world,device,nodes; int datatype; size_t typeBytes;
 cudaEvent_t ready=nullptr,done=nullptr;
 bool framed=false,inflight=false,hierarchy=false;
 bool cacheFixed=false,prepared=false,nativeFixedAG=false;
 std::vector<uint64_t> preparedLocal;
 size_t input_count,per,capacity=0;Device tx,rx,send_meta,recv_meta,codec_meta,decoded,partial,packed;
 std::vector<uint64_t> local,all;
 std::unique_ptr<Plan> rs,ag;
 uint64_t calls=0,sent=0,received=0,encoded_frames=0,raw_frames=0;
 std::mutex lock;
 Plan(std::shared_ptr<Backend>b,const char*plugin,const char*name,const char*cfg,int o,size_t n,int r,int p,int d,int nd,ncclComm_t c,int dt=(int)ncclFloat32,bool hierarchical=false):
  backend(b),comm(c),op(o),rank(r),world(p),device(d),nodes(nd),datatype(dt),typeBytes(dt==(int)ncclFloat32?4:2),input_count(n),per(o==0?n:n/p){
  if(n==0||p<1||r<0||r>=p||o<0||o>3||nd<1||p%nd||(o!=0&&n%(size_t)p))throw std::runtime_error("invalid plan");
  if(dt!=(int)ncclFloat32&&dt!=(int)ncclBfloat16)throw std::runtime_error("unsupported dtype");
  check(cudaSetDevice(d));check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
  check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
  if(o==2 && hierarchical && nd>1){
   hierarchy=true;int localRanks=p/nd;auto c=subcomms(b,comm,r,localRanks);
   packed.alloc(product(n,typeBytes));partial.alloc(product(n/localRanks,typeBytes));
   rs.reset(new Plan(b,plugin,name,cfg,2,n,r%localRanks,localRanks,d,1,c.intra,dt,false));
   ag.reset(new Plan(b,plugin,name,cfg,2,n/localRanks,r/localRanks,nd,d,nd,c.inter,dt,false));return;
  }
  if(o==3){
   partial.alloc(product(n/p,typeBytes));
   rs.reset(new Plan(b,plugin,name,cfg,2,n,r,p,d,nd,c,dt));
   ag.reset(new Plan(b,plugin,name,cfg,0,n/p,r,p,d,nd,c,dt));return;
  }
  codec.p=cocclBridgeCreate(plugin,name,cfg,d,nd,p/nd);if(!codec.p)throw std::runtime_error(cocclBridgeLastError());
  codec_result(cocclBridgeBindStream(codec.p,stream));
  framed=cocclBridgeFramed(codec.p)!=0;
  const char* fast=std::getenv("BENCH_FIXED_METADATA_CACHE");
  cacheFixed=false; // Minimal adapter: no added fixed-metadata cache.
  const char* agFlag=std::getenv("BENCH_FIXED_NATIVE_AG");
  nativeFixedAG=false; // No added compressed-payload AG shortcut.
  codec_result(cocclBridgeBound(codec.p,per,datatype,&capacity));
  // Fixed codecs advertise a safe encoded bound (including passthrough where
  // needed). Do not inflate their buffers to raw input size. Framed variable
  // codecs keep room for the explicit raw fallback.
  if(cocclBridgeFramed(codec.p))capacity=std::max(capacity,product(per,typeBytes));
  tx.alloc(product(capacity,o==0?1:p));rx.alloc(product(capacity,p));
  local.resize((size_t)p*3);all.resize((size_t)p*p*3);
  send_meta.alloc(product(local.size(),sizeof(uint64_t)));recv_meta.alloc(product(all.size(),sizeof(uint64_t)));
  codec_meta.alloc(product(16,p));
  if(o==2)decoded.alloc(product(product(per,p),typeBytes));
 }
 ~Plan(){if(stream)cudaStreamSynchronize(stream);if(codec.p){cocclBridgeDestroy(codec.p);codec.p=nullptr;}
   if(ready)cudaEventDestroy(ready);if(done)cudaEventDestroy(done);if(stream)cudaStreamDestroy(stream);}
 size_t own_bytes()const{return tx.bytes+rx.bytes+send_meta.bytes+recv_meta.bytes+codec_meta.bytes+decoded.bytes+partial.bytes;}
 void stats(uint64_t*out){
  if(op==3 || hierarchy){uint64_t a[9]{},b[9]{};rs->stats(a);ag->stats(b);for(int i=0;i<9;i++)out[i]=a[i]+b[i];out[0]+=partial.bytes+packed.bytes;out[8]=calls;return;}
  size_t peak=0,reserved=0,persistent=0,allocs=0,frees=0;
  codec_result(cocclBridgeMemory(codec.p,&peak,&reserved,&persistent));codec_result(cocclBridgeAllocationStats(codec.p,&allocs,&frees));
  out[0]=own_bytes();out[1]=reserved;out[2]=persistent;out[3]=allocs;out[4]=frees;out[5]=sent;out[6]=encoded_frames;out[7]=raw_frames;out[8]=calls;
 }
 void run(const uint8_t*x,uint8_t*y){
  check(cudaSetDevice(device));calls++;sent=received=encoded_frames=raw_frames=0;
  if(hierarchy){
   hierarchy_pack_bytes<<<(unsigned)std::min<size_t>(65535,(input_count*typeBytes+255)/256),256,0,stream>>>(x,packed.at(),input_count,world,world/nodes,typeBytes);
   check(cudaGetLastError());check(cudaEventRecord(ready,stream));check(cudaStreamWaitEvent(rs->stream,ready));
   rs->run(packed.at(),partial.at());check(cudaStreamWaitEvent(ag->stream,rs->done));
   ag->run(partial.at(),y);check(cudaStreamWaitEvent(stream,ag->done));check(cudaEventRecord(done,stream));return;
  }
  if(op==3){
   check(cudaEventRecord(ready,stream));check(cudaStreamWaitEvent(rs->stream,ready));
   rs->run(x,(uint8_t*)partial.ptr);check(cudaStreamWaitEvent(ag->stream,rs->done));
   ag->run((uint8_t*)partial.ptr,y);check(cudaStreamWaitEvent(stream,ag->done));
   check(cudaEventRecord(done,stream));return;
  }
  size_t frameCount=op==0?1:world;
  std::vector<Frame> metadata(world);
  if(framed){
   codec_result(cocclBridgeFramesTyped(codec.p,0,x,per,frameCount,tx.ptr,capacity,codec_meta.ptr,rank,world,nodes,world/nodes,datatype));
   check(cudaMemcpyAsync(metadata.data(),codec_meta.ptr,frameCount*sizeof(Frame),cudaMemcpyDeviceToHost,stream));
   check(cudaStreamSynchronize(stream)); // Required: host NCCL count needs variable frame sizes.
  }else{
   for(size_t d=0;d<frameCount;d++){
    size_t wire=0,slot=0;uint32_t mode=0;
    codec_result(cocclBridgeEncode(codec.p,x+d*per*typeBytes,per,datatype,tx.at(d*capacity),capacity,codec_meta.ptr,
      rank,world,nodes,world/nodes,&wire,&mode,&slot));
    metadata[d]={wire,mode,0};
   }
  }
  for(int d=0;d<(int)frameCount;d++){
   size_t wire=metadata[d].bytes,slot=capacity;uint32_t mode=metadata[d].mode;
   if(wire==0||wire>capacity||slot>capacity||mode>1)throw std::runtime_error("invalid outgoing codec frame");
   local[3*d]=wire;local[3*d+1]=mode;local[3*d+2]=slot;
  }
  if(op==0)for(int d=1;d<world;d++)std::copy_n(local.data(),3,local.data()+3*d);
  if(cacheFixed && prepared){
   // Immutable fixed-rate plan; a changed shape must invalidate the whole plan
   // on ALL ranks. Never silently choose a rank-local collective fallback.
   if(local!=preparedLocal)throw std::runtime_error("fixed codec metadata changed; recreate plan on all ranks");
  }else{
   check(cudaMemcpyAsync(send_meta.ptr,local.data(),send_meta.bytes,cudaMemcpyHostToDevice,stream));
   const char* metaP2p=std::getenv("BENCH_METADATA_P2P");
   if(nodes==1 && world>2 && metaP2p && std::string(metaP2p)=="1"){
    result(backend->begin());ncclResult_t status=ncclSuccess;
    for(int peer=0;peer<world;peer++)if(peer!=rank){
     auto a=backend->send(send_meta.ptr,local.size(),ncclUint64,peer,comm,stream);
     auto b=backend->recv(recv_meta.at((size_t)peer*send_meta.bytes),local.size(),ncclUint64,peer,comm,stream);
     if(a!=ncclSuccess)status=a;if(b!=ncclSuccess)status=b;
    }
    auto e=backend->end();result(status);result(e);
    check(cudaMemcpyAsync(recv_meta.at((size_t)rank*send_meta.bytes),send_meta.ptr,send_meta.bytes,cudaMemcpyDeviceToDevice,stream));
   }else result(backend->ag(send_meta.ptr,recv_meta.ptr,local.size(),ncclUint64,comm,stream));
   check(cudaMemcpyAsync(all.data(),recv_meta.ptr,recv_meta.bytes,cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
   if(cacheFixed){preparedLocal=local;prepared=true;}
  }
  for(int origin=0;origin<world;origin++){
   size_t k=((size_t)origin*world+rank)*3;
   if(all[k]==0||all[k]>capacity||all[k+1]>1||all[k+2]>capacity)throw std::runtime_error("invalid incoming codec frame");
  }
  size_t receiveStride=capacity;
  bool uniformAG=nativeFixedAG && op==0;
  for(size_t k=0;uniformAG && k<all.size();k+=3)uniformAG=all[k]==local[0] && all[k+1]==local[1];
  if(uniformAG){
   receiveStride=local[0];
   result(backend->ag(tx.ptr,rx.ptr,receiveStride,ncclUint8,comm,stream));
   sent=received=receiveStride*(world-1);encoded_frames=local[1]==0?world-1:0;raw_frames=local[1]?world-1:0;
  }else{
  result(backend->begin());ncclResult_t status=ncclSuccess;
  for(int peer=0;peer<world;peer++){
   if(peer==rank)continue;
   auto a=backend->send(tx.at(op==0?0:(size_t)peer*capacity),local[3*peer],ncclUint8,peer,comm,stream);
   auto b=backend->recv(rx.at((size_t)peer*capacity),all[((size_t)peer*world+rank)*3],ncclUint8,peer,comm,stream);
   if(a!=ncclSuccess)status=a;if(b!=ncclSuccess)status=b;
   sent+=local[3*peer];received+=all[((size_t)peer*world+rank)*3];
   if(local[3*peer+1]==0)encoded_frames++;else raw_frames++;
  }
  auto end=backend->end();result(status);result(end);
  check(cudaMemcpyAsync(rx.at((size_t)rank*capacity),tx.at(op==0?0:(size_t)rank*capacity),local[3*rank],cudaMemcpyDeviceToDevice,stream));
  }
  if(framed){
   for(int origin=0;origin<world;origin++){size_t k=((size_t)origin*world+rank)*3;metadata[origin]={all[k],(uint32_t)all[k+1],0};}
   // Persistent host metadata: async H2D must not outlive a local vector.
   frameMeta=metadata;
   check(cudaMemcpyAsync(codec_meta.ptr,frameMeta.data(),world*sizeof(Frame),cudaMemcpyHostToDevice,stream));
   codec_result(cocclBridgeFramesTyped(codec.p,1,rx.ptr,per,world,op==2?decoded.ptr:y,capacity,codec_meta.ptr,rank,world,nodes,world/nodes,datatype));
  }else{
   for(int origin=0;origin<world;origin++){
    size_t k=((size_t)origin*world+rank)*3;
    void* destination=op==2?static_cast<void*>(decoded.at((size_t)origin*per*typeBytes)):static_cast<void*>(y+(size_t)origin*per*typeBytes);
    codec_result(cocclBridgeDecode(codec.p,rx.at((size_t)origin*receiveStride),all[k],(uint32_t)all[k+1],all[k+2],
      codec_meta.ptr,destination,per,datatype,rank,world,nodes,world/nodes));
   }
  }
  if(op==2){if(datatype==(int)ncclBfloat16){sum_rows_bf16<<<(unsigned)std::min<size_t>(65535,(per+255)/256),256,0,stream>>>((__nv_bfloat16*)decoded.ptr,(__nv_bfloat16*)y,per,world);}else sum_rows<<<(unsigned)std::min<size_t>(65535,(per+255)/256),256,0,stream>>>((float*)decoded.ptr,(float*)y,per,world);check(cudaGetLastError());}
  check(cudaEventRecord(done,stream));
 }
 std::vector<Frame> frameMeta;
};
}
extern "C" const char* benchNativeCodecLastError(){return last.c_str();}
extern "C" const char* benchNativeCodecScope(){return "native-host-plugin-extension; GPU metadata via selected backend; not original paper persistent-kernel codec fusion";}
extern "C" void* benchTypedCodecCreate(const char*backend,const char*plugin,const char*codec,const char*config,int op,size_t n,int rank,int world,int device,int nodes,void*comm,int dtype){
 try{if(!backend||!plugin||!codec||!comm)throw std::runtime_error("null create argument");return new Plan(std::make_shared<Backend>(backend),plugin,codec,config,op,n,rank,world,device,nodes,(ncclComm_t)comm,dtype,op==2 && std::getenv("BENCH_HIER_RS") && std::string(std::getenv("BENCH_HIER_RS"))=="1");}catch(const std::exception&e){last=e.what();return nullptr;}
}
extern "C" int benchNativeCodecRun(void*handle,const void*input,void*output,void*caller_stream){
 try{auto*p=(Plan*)handle;if(!p||!input||!output||input==output||!caller_stream)throw std::runtime_error("invalid non-inplace run");
  std::lock_guard<std::mutex>g(p->lock);
  if(p->inflight&&cudaEventQuery(p->done)!=cudaSuccess)throw std::runtime_error("plan already in flight; wait on caller stream before reuse");
  check(cudaEventRecord(p->ready,(cudaStream_t)caller_stream));check(cudaStreamWaitEvent(p->stream,p->ready));
  p->run((const uint8_t*)input,(uint8_t*)output);check(cudaStreamWaitEvent((cudaStream_t)caller_stream,p->done));p->inflight=true;
  return 0;}catch(const std::exception&e){last=e.what();return 1;}
}
extern "C" int benchNativeCodecStats(void*handle,uint64_t*out,size_t count){try{if(!handle||!out||count<9)throw std::runtime_error("invalid stats");((Plan*)handle)->stats(out);return 0;}catch(const std::exception&e){last=e.what();return 1;}}
extern "C" void benchNativeCodecDestroy(void*handle){delete (Plan*)handle;}


extern "C" int benchHierCommRelease(void* parent){
 try{std::lock_guard<std::mutex> g(groupLock);auto it=groups.find((ncclComm_t)parent);if(it==groups.end())return 0;
 check(cudaDeviceSynchronize());result(it->second.backend->destroy(it->second.inter));result(it->second.backend->destroy(it->second.intra));groups.erase(it);return 0;
 }catch(const std::exception&e){last=e.what();return 1;}
}


