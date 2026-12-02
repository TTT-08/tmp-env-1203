// Layout-only extension to legacy COCCL. Does not import the new planner/pool.
// Library calls keep the original communicator and compression implementation.
#include <cuda_runtime.h>
#include <nccl.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>
#include <mutex>
#include <limits>

namespace {
thread_local std::string error;
struct Plan {
 void* library=nullptr; ncclComm_t comm=nullptr;
 int op=0,world=0,depth=1; size_t n=0,per=0,capacity=0,workspace=0;
 float *packed=nullptr,*received=nullptr,*partial=nullptr;
 unsigned long long pack_calls=0,unpack_calls=0,collective_calls=0;
 using CopyFn=ncclResult_t(*)(const void*,void*,size_t,ncclDataType_t,ncclComm_t,cudaStream_t);
 using ReduceFn=ncclResult_t(*)(const void*,void*,size_t,ncclDataType_t,ncclRedOp_t,ncclComm_t,cudaStream_t);
 CopyFn copy=nullptr,gather=nullptr; ReduceFn reduce=nullptr;
 std::mutex lock;
};
__global__ void pack_rows(const float* src,float* dst,size_t pitch,size_t offset,size_t count,size_t rows){
 size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;
 for(;i<count*rows;i+=gridDim.x*(size_t)blockDim.x)dst[i]=src[(i/count)*pitch+offset+i%count];
}
__global__ void unpack_rows(const float* src,float* dst,size_t pitch,size_t offset,size_t count,size_t rows){
 size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;
 for(;i<count*rows;i+=gridDim.x*(size_t)blockDim.x)dst[(i/count)*pitch+offset+i%count]=src[i];
}
int fail(const std::string& s){error=s;return 1;}
int ck(cudaError_t e,const char* where){return e==cudaSuccess?0:fail(std::string(where)+": "+cudaGetErrorString(e));}
unsigned blocks(size_t n){return (unsigned)std::min<size_t>(65535,(n+255)/256);}
void release(Plan* p){if(!p)return;cudaFree(p->packed);cudaFree(p->received);cudaFree(p->partial);if(p->library)dlclose(p->library);delete p;}
}
extern "C" const char* oldPackedLastError(){return error.c_str();}
// op: 0 AG, 1 A2A, 2 RS, 3 AR. input_elements follows mathematical input size.
extern "C" void* oldPackedCreate(const char* library,int op,size_t input_elements,int world,int depth,void* comm){
 error.clear();
 if(!library||!comm||op<0||op>3||world<1||depth<1||!input_elements||
    (op!=0&&input_elements%(size_t)world)){fail("invalid plan dimensions");return nullptr;}
 Plan* p=new Plan();p->comm=(ncclComm_t)comm;p->op=op;p->world=world;p->depth=depth;p->n=input_elements;
 p->per=op==0||op==3?input_elements:input_elements/world;
 if((size_t)depth>p->per){fail("depth exceeds per-peer elements");release(p);return nullptr;}
 p->library=dlopen(library,RTLD_NOW|RTLD_LOCAL|RTLD_DEEPBIND);
 if(!p->library){fail(dlerror());release(p);return nullptr;}
 const bool modern=dlsym(p->library,"cocclAllGatherComp")!=nullptr;
 const char* oldsymbols[]={"ncclAllGatherComp","ncclAllToAllComp","ncclReduceScatterCompOneShot","ncclAllReduceCompTwoShot"};
 const char* newsymbols[]={"cocclAllGatherComp","cocclAllToAllComp","cocclReduceScatterCompOneShot","cocclAllReduceCompTwoShot"};
 const char**symbols=modern?newsymbols:oldsymbols;
 void* fn=dlsym(p->library,symbols[op]);
 if(!fn){fail(std::string("missing legacy entry: ")+symbols[op]);release(p);return nullptr;}
 p->copy=reinterpret_cast<Plan::CopyFn>(fn);p->reduce=reinterpret_cast<Plan::ReduceFn>(fn);
 if(depth>1&&op!=3){
  p->capacity=(p->per+depth-1)/depth;
  if(p->capacity>SIZE_MAX/sizeof(float)/(size_t)world){fail("workspace overflow");release(p);return nullptr;}
  size_t bytes=p->capacity*world*sizeof(float);
  if((op==1||op==2)&&ck(cudaMalloc((void**)&p->packed,bytes),"pack allocation")){release(p);return nullptr;}
  if((op==0||op==1)&&ck(cudaMalloc((void**)&p->received,bytes),"unpack allocation")){release(p);return nullptr;}
  p->workspace=(p->packed?bytes:0)+(p->received?bytes:0);
 }
 return p;
}
extern "C" int oldPackedRun(void* handle,const void* input,void* output,void* stream_ptr){
 auto*p=(Plan*)handle;if(!p||!input||!output||input==output)return fail("only non-inplace FP32 supported");
 std::lock_guard<std::mutex> guard(p->lock);cudaStream_t s=(cudaStream_t)stream_ptr;
 const float*x=(const float*)input;float*y=(float*)output;
 // Uniform aligned slicing avoids per-call legacy codec shape changes except
 // for a separately validated tail. No algorithm or precision is changed.
 size_t chunk=(p->per+p->depth-1)/p->depth;
 for(size_t begin=0;begin<p->per;begin+=chunk){
  size_t n=std::min(chunk,p->per-begin);const float*send=x+begin;float*recv=y+begin;
  if(p->depth>1&&(p->op==1||p->op==2)){
   pack_rows<<<blocks(n*p->world),256,0,s>>>(x,p->packed,p->per,begin,n,p->world);
   if(ck(cudaGetLastError(),"pack rows"))return 1;send=p->packed;p->pack_calls++;
  }
  if(p->depth>1&&(p->op==0||p->op==1))recv=p->received;
  ncclResult_t status=p->op<2?p->copy(send,recv,n,ncclFloat32,p->comm,s):p->reduce(send,recv,n,ncclFloat32,ncclSum,p->comm,s);
  p->collective_calls++;
  if(status!=ncclSuccess)return fail("legacy collective status "+std::to_string((int)status));
  if(p->depth>1&&(p->op==0||p->op==1)){
   unpack_rows<<<blocks(n*p->world),256,0,s>>>(p->received,y,p->per,begin,n,p->world);
   if(ck(cudaGetLastError(),"unpack rows"))return 1;p->unpack_calls++;
  }
  // Legacy routines may use multiple/private streams. A slice cannot overwrite
  // temporary storage until its consumer has finished. Included in host timing.
  if(ck(cudaStreamSynchronize(s),"slice completion"))return 1;
 }
 return 0;
}
extern "C" int oldPackedStats(void* handle,unsigned long long* out,size_t length){
 auto*p=(Plan*)handle;if(!p||!out||length<5)return fail("invalid stats");
 out[0]=p->workspace;out[1]=p->pack_calls;out[2]=p->unpack_calls;out[3]=p->collective_calls;out[4]=p->depth;return 0;
}
extern "C" void oldPackedDestroy(void* handle){release((Plan*)handle);}
// Standalone device layout acceptance, including non-divisible tails.
extern "C" int oldPackedLayoutTest(size_t rows,size_t columns,int depth){
 if(!rows||!columns||depth<1||(size_t)depth>columns||rows>SIZE_MAX/columns/sizeof(float))return 1;
 size_t count=rows*columns,bytes=count*sizeof(float),chunk=(columns+depth-1)/depth;
 std::vector<float> input(count),output(count);for(size_t i=0;i<count;++i)input[i]=(float)(i%100003);
 float *x=nullptr,*y=nullptr,*tmp=nullptr;int status=0;
 if(cudaMalloc((void**)&x,bytes)!=cudaSuccess||cudaMalloc((void**)&y,bytes)!=cudaSuccess||cudaMalloc((void**)&tmp,bytes)!=cudaSuccess)status=1;
 if(!status){cudaMemcpy(x,input.data(),bytes,cudaMemcpyHostToDevice);cudaMemset(y,0,bytes);
  for(size_t off=0;off<columns;off+=chunk){size_t n=std::min(chunk,columns-off);
   pack_rows<<<blocks(rows*n),256>>>(x,tmp,columns,off,n,rows);
   unpack_rows<<<blocks(rows*n),256>>>(tmp,y,columns,off,n,rows);
  }
  if(cudaDeviceSynchronize()!=cudaSuccess||cudaMemcpy(output.data(),y,bytes,cudaMemcpyDeviceToHost)!=cudaSuccess||input!=output)status=2;
 }
 cudaFree(x);cudaFree(y);cudaFree(tmp);return status;
}
