// Independent paper-based ZipCCL encode variant: two input tiles in shared
// memory, cp.async prefetch, one global exception allocation per CTA, and
// aligned 128-bit static stores. Same wire format as zip_codec.cu.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
namespace {
constexpr unsigned tile_size=4096;
__device__ void prefetch(const uint16_t* src,uint16_t* dst,size_t begin,size_t n) {
  for(unsigned v=threadIdx.x;v<tile_size/8;v+=blockDim.x) {
    size_t i=begin+v*8;
    if(i+8<=n && ((uintptr_t)(src+i)&15)==0) {
      unsigned shared=(unsigned)__cvta_generic_to_shared(dst+v*8);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
                   "r"(shared),"l"(src+i):"memory");
    } else {
      for(unsigned j=0;j<8;j++) dst[v*8+j]=i+j<n?src[i+j]:0;
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__global__ void encode_tiled(const uint16_t* input,uint8_t* stat,uint8_t* dyn,
                             uint32_t* counts,const int* bases,size_t n,size_t stride) {
  __shared__ __align__(16) uint16_t tiles[2][tile_size];
  __shared__ __align__(16) uint8_t sm[tile_size];
  __shared__ __align__(16) uint32_t planes[3][128];
  __shared__ uint32_t totals[4],offsets[4];
  unsigned tid=threadIdx.x,lane=tid&31,warp=tid/32;
  size_t first=(size_t)blockIdx.x*2*tile_size;
  size_t warps=(n+1023)/1024,groups=warps*32,padded=warps*1024;
  unsigned peer=blockIdx.y;
  const uint16_t* src=input+(size_t)peer*n;
  uint8_t* dst=stat+(size_t)peer*stride;
  uint32_t* output_planes=(uint32_t*)(dst+padded);
  int base=bases[peer];
  prefetch(src,tiles[0],first,n);
  for(unsigned stage=0;stage<2;stage++) {
    size_t begin=first+(size_t)stage*tile_size;
    if(begin>=n) break;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    // Issue the next tile before processing the current tile.
    if(stage==0 && begin+tile_size<n) prefetch(src,tiles[1],begin+tile_size,n);
    unsigned total=0,masks[32];uint16_t values[32];
    uint16_t next_bits=tiles[stage][warp*1024+lane];
    #pragma unroll
    for(unsigned j=0;j<32;j++) {
      unsigned local=warp*1024+j*32+lane;
      bool valid=begin+local<n;
      uint16_t bits=next_bits;values[j]=bits;
      if(j+1<32)next_bits=tiles[stage][local+32];
      unsigned exponent=(bits>>7)&255;
      unsigned code=(exponent>=(unsigned)base && exponent<(unsigned)base+7)?exponent-base+1:0;
      masks[j]=__ballot_sync(0xffffffff,valid && code==0);
      total+=__popc(masks[j]);
      sm[local]=uint8_t(((bits>>8)&128)|(bits&127));
      #pragma unroll
      for(unsigned b=0;b<3;b++) {
        unsigned mask=__ballot_sync(0xffffffff,valid && ((code>>b)&1));
        if(lane==0) planes[b][warp*32+j]=mask;
      }
    }
    if(lane==0)totals[warp]=total;
    __syncthreads();
    if(tid==0) {
      unsigned start=atomicAdd(counts+peer,totals[0]+totals[1]+totals[2]+totals[3]);
      for(unsigned w=0;w<4;w++) {offsets[w]=start;start+=totals[w];}
    }
    __syncthreads();
    unsigned start=offsets[warp];
    #pragma unroll
    for(unsigned j=0;j<32;j++) {
      unsigned exceptions=masks[j];
      if((exceptions>>lane)&1)
        dyn[(size_t)peer*padded+start+__popc(exceptions&((1u<<lane)-1u))]=uint8_t((values[j]>>7)&255);
      start+=__popc(exceptions);
    }
    size_t warp0=begin/1024;
    unsigned active=(unsigned)min((size_t)4,warps-warp0);
    for(unsigned v=tid;v<active*64;v+=blockDim.x)
      ((uint4*)(dst+begin))[v]=((uint4*)sm)[v];
    for(unsigned b=0;b<3;b++)
      for(unsigned v=tid;v<active*8;v+=blockDim.x)
        ((uint4*)(output_planes+b*groups+warp0*32))[v]=((uint4*)planes[b])[v];
    if(tid<active)output_planes[3*groups+warp0+tid]=offsets[tid];
    __syncthreads();
  }
}
}
extern "C" int zip_encode_tiled(const void* input,void* stat,void* dyn,void* counts,
                                const void* bases,size_t n,int peers,void* stream) {
  if(!n || peers<1 || peers>65535 || n>UINT32_MAX)return int(cudaErrorInvalidValue);
  auto s=(cudaStream_t)stream;
  auto e=cudaMemsetAsync(counts,0,peers*sizeof(uint32_t),s);if(e!=cudaSuccess)return e;
  size_t warps=(n+1023)/1024,stride=((warps*1412+127)/128)*128;
  encode_tiled<<<dim3((n+8191)/8192,peers),128,0,s>>>((const uint16_t*)input,
      (uint8_t*)stat,(uint8_t*)dyn,(uint32_t*)counts,(const int*)bases,n,stride);
  return cudaGetLastError();
}
