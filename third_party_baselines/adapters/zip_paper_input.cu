// Benchmark-only input generator. Matches coccl_paper_input.h pattern 1 and
// bench_coccl_native.cu's BF16 cast, seed 20260930, rank and element index.
// Kept here so the Zip benchmark remains runnable from the source review tree.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

__device__ __forceinline__ float paper_uniform(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
  x *= 0x846ca68bu; x ^= x >> 16;
  return float((x >> 8)+1u)/16777217.0f;
}
__global__ void fill_coccl_gaussian(__nv_bfloat16* dst,size_t count,int rank,
                                    unsigned seed) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
      i<count;i+=size_t(gridDim.x)*blockDim.x) {
    uint32_t h=uint32_t(i)^(uint32_t(i>>32)*7919u)^
               (uint32_t(rank)*2654435761u)^seed;
    float u=paper_uniform(h);
    float value=sqrtf(-2.0f*logf(u))*cosf(6.283185307f*paper_uniform(h+12345u));
    dst[i]=__float2bfloat16(value);
  }
}
extern "C" int zip_fill_coccl_gaussian(void* output,size_t count,int rank,
                                         void* stream) {
  if(!output || !count || rank<0)return int(cudaErrorInvalidValue);
  size_t blocks=(count+255)/256;
  if(blocks>1024)blocks=1024;
  fill_coccl_gaussian<<<blocks,256,0,(cudaStream_t)stream>>>(
      (__nv_bfloat16*)output,count,rank,20260930u);
  return cudaGetLastError();
}
