#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
static thread_local unsigned long long benchQsgdSeed=0;
extern "C" void benchQsgdSetSeed(unsigned long long seed){benchQsgdSeed=seed;}
// The common norm/step is selected by the caller so int32 SUM remains valid.
// No additional global-memory scratch or COCCL codec is used.
__global__ void benchQsgdKernel(const float* x,int32_t* q,size_t n,float step,int32_t* status,unsigned long long seed){
 for(size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(size_t)blockDim.x*gridDim.x){
  double value=(double)x[i]/(double)step;
  if(!isfinite(value)||fabs(value)>2147483646.0){q[i]=0;atomicOr((unsigned int*)status,1u);continue;}
  double magnitude=fabs(value),base=floor(magnitude),fraction=magnitude-base;
  curandStatePhilox4_32_10_t rng;curand_init(seed,(unsigned long long)i,0,&rng);
  double uniform=((double)curand(&rng)+0.5)*(1.0/4294967296.0);
  int32_t code=(int32_t)(base+(uniform<fraction));q[i]=value<0?-code:code;
 }
}
extern "C" int benchQsgdQuantize(const void* input,void* output,size_t count,float step,void* status,void* stream){
 if(!input||!output||!count||!status||!std::isfinite(step)||step<=0)return (int)cudaErrorInvalidValue;
 cudaStream_t s=(cudaStream_t)stream;cudaError_t e=cudaMemsetAsync(status,0,2*sizeof(int32_t),s);if(e!=cudaSuccess)return (int)e;
 benchQsgdKernel<<<(unsigned)std::min<size_t>(65535,(count+255)/256),256,0,s>>>((const float*)input,(int32_t*)output,count,step,(int32_t*)status,benchQsgdSeed);
 return (int)cudaGetLastError();
}
