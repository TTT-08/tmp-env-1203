// Independent implementation of the BF16 exponent scheme in ZipCCL §4.
// This file is not an author artifact. See README.md for fidelity boundaries.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

// Each warp encodes 1024 consecutive values. Static data contains sign/mantissa,
// three exponent bitplanes, then the dynamic exponent offset for each warp.
// Peer segments are processed directly; no split/combine tensor copies.
__global__ void encode(const uint16_t* in,uint8_t* stat,uint8_t* dyn,
                       uint32_t* counts,const int* bases,size_t n,size_t stride) {
  int peer=blockIdx.y,lane=threadIdx.x&31;
  size_t warp=(size_t)blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  size_t warps=(n+1023)/1024,groups=warps*32,padded=groups*32;
  if(warp>=warps)return;
  int base=bases[peer];uint16_t values[32];unsigned masks[32],total=0;
  uint8_t* s=stat+(size_t)peer*stride;
  uint32_t* plane=(uint32_t*)(s+padded);
  #pragma unroll
  for(int j=0;j<32;j++) {
    size_t i=warp*1024+j*32+lane;bool valid=i<n;
    uint16_t bits=valid?in[(size_t)peer*n+i]:0;values[j]=bits;
    int exponent=(bits>>7)&255;
    unsigned code=(exponent>=base && exponent<base+7)?exponent-base+1:0;
    masks[j]=__ballot_sync(0xffffffff,valid && code==0);total+=__popc(masks[j]);
    s[i]=uint8_t(((bits>>8)&128)|(bits&127));
    for(int b=0;b<3;b++) {
      unsigned mask=__ballot_sync(0xffffffff,valid && ((code>>b)&1));
      if(lane==0)plane[b*groups+warp*32+j]=mask;
    }
  }
  uint32_t start=0;
  if(lane==0)start=atomicAdd(counts+peer,total);
  start=__shfl_sync(0xffffffff,start,0);
  if(lane==0)plane[3*groups+warp]=start;
  #pragma unroll
  for(int j=0;j<32;j++) {
    unsigned exceptions=masks[j];
    if((exceptions>>lane)&1) {
      unsigned before=exceptions & ((1u<<lane)-1u);
      dyn[(size_t)peer*padded+start+__popc(before)]=uint8_t((values[j]>>7)&255);
    }
    start+=__popc(exceptions);
  }
}
__global__ void decode(const uint8_t* stat,const uint8_t* dyn,uint16_t* out,
                       const int* bases,size_t n,size_t stride,size_t dynstride) {
  int peer=blockIdx.y,lane=threadIdx.x&31;
  size_t warp=(size_t)blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  size_t warps=(n+1023)/1024,groups=warps*32,padded=groups*32;
  if(warp>=warps)return;
  const uint8_t* s=stat+(size_t)peer*stride;
  const uint32_t* plane=(const uint32_t*)(s+padded);
  unsigned start=plane[3*groups+warp];
  #pragma unroll
  for(int j=0;j<32;j++) {
    size_t i=warp*1024+j*32+lane;
    uint32_t b0=plane[warp*32+j],b1=plane[groups+warp*32+j],b2=plane[2*groups+warp*32+j];
    unsigned code=((b0>>lane)&1)|(((b1>>lane)&1)<<1)|(((b2>>lane)&1)<<2);
    unsigned exceptions=~(b0|b1|b2);
    if(i<n) {
      int exponent=code?bases[peer]+code-1:
         dyn[(size_t)peer*dynstride+start+__popc(exceptions&((1u<<lane)-1u))];
      uint16_t sm=s[i];out[(size_t)peer*n+i]=((sm&128)<<8)|(exponent<<7)|(sm&127);
    }
    start+=__popc(exceptions);
  }
}
extern "C" size_t zip_static_bytes(size_t n) {
  size_t warps=(n+1023)/1024;return ((warps*(1024+384+4)+127)/128)*128;
}
extern "C" int zip_encode(const void* in,void* stat,void* dyn,void* counts,
                          const void* bases,size_t n,int peers,void* stream) {
  if(!n || peers<1 || peers>65535)return int(cudaErrorInvalidValue);
  auto s=(cudaStream_t)stream;
  auto e=cudaMemsetAsync(counts,0,peers*sizeof(uint32_t),s);if(e!=cudaSuccess)return e;
  encode<<<dim3((n+4095)/4096,peers),128,0,s>>>((const uint16_t*)in,(uint8_t*)stat,
    (uint8_t*)dyn,(uint32_t*)counts,(const int*)bases,n,zip_static_bytes(n));
  return cudaGetLastError();
}
extern "C" int zip_decode(const void* stat,const void* dyn,void* out,const void* bases,
                          size_t n,int peers,size_t dynstride,void* stream) {
  if(!n || peers<1 || peers>65535)return int(cudaErrorInvalidValue);
  decode<<<dim3((n+4095)/4096,peers),128,0,(cudaStream_t)stream>>>((const uint8_t*)stat,
    (const uint8_t*)dyn,(uint16_t*)out,(const int*)bases,n,zip_static_bytes(n),dynstride);
  return cudaGetLastError();
}
