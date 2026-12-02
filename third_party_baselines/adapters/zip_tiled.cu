// Independent paper-based ZipCCL encode variant: two input tiles in shared
// memory, cp.async prefetch, one global exception allocation per tile, and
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
    #pragma unroll
    for(unsigned j=0;j<32;j++) {
      unsigned local=warp*1024+j*32+lane;
      bool valid=begin+local<n;
      uint16_t bits=tiles[stage][local];values[j]=bits;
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

// Split version of the same wire format. The fixed section and exact exception
// count become available before the variable exception bytes are written.
// This permits the static NCCL transfer to overlap the latter GPU work.
__global__ void encode_static_tiled(const uint16_t* input,uint8_t* stat,
                                    uint32_t* counts,const int* bases,
                                    size_t n,size_t stride) {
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
    if(begin>=n)break;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if(stage==0 && begin+tile_size<n)prefetch(src,tiles[1],begin+tile_size,n);
    unsigned total=0;
    #pragma unroll
    for(unsigned j=0;j<32;j++) {
      unsigned local=warp*1024+j*32+lane;
      bool valid=begin+local<n;
      uint16_t bits=tiles[stage][local];
      unsigned exponent=(bits>>7)&255;
      unsigned code=(exponent>=(unsigned)base && exponent<(unsigned)base+7)?exponent-base+1:0;
      unsigned exceptions=__ballot_sync(0xffffffff,valid && code==0);
      total+=__popc(exceptions);
      sm[local]=uint8_t(((bits>>8)&128)|(bits&127));
      #pragma unroll
      for(unsigned b=0;b<3;b++) {
        unsigned mask=__ballot_sync(0xffffffff,valid && ((code>>b)&1));
        if(lane==0)planes[b][warp*32+j]=mask;
      }
    }
    if(lane==0)totals[warp]=total;
    __syncthreads();
    if(tid==0) {
      unsigned start=atomicAdd(counts+peer,totals[0]+totals[1]+totals[2]+totals[3]);
      for(unsigned w=0;w<4;w++) {offsets[w]=start;start+=totals[w];}
    }
    __syncthreads();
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

__global__ void encode_dynamic_tiled(const uint16_t* input,const uint8_t* stat,
                                     uint8_t* dyn,size_t n,size_t stride) {
  unsigned lane=threadIdx.x&31;
  size_t warp=(size_t)blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  size_t warps=(n+1023)/1024,groups=warps*32,padded=warps*1024;
  if(warp>=warps)return;
  unsigned peer=blockIdx.y;
  const uint32_t* plane=(const uint32_t*)(stat+(size_t)peer*stride+padded);
  unsigned start=plane[3*groups+warp];
  #pragma unroll
  for(unsigned j=0;j<32;j++) {
    size_t i=warp*1024+j*32+lane;
    unsigned b0=plane[warp*32+j],b1=plane[groups+warp*32+j];
    unsigned b2=plane[2*groups+warp*32+j];
    unsigned valid=__ballot_sync(0xffffffff,i<n);
    unsigned exceptions=~(b0|b1|b2)&valid;
    if((exceptions>>lane)&1) {
      uint16_t bits=input[(size_t)peer*n+i];
      dyn[(size_t)peer*padded+start+__popc(exceptions&((1u<<lane)-1u))]=
          uint8_t((bits>>7)&255);
    }
    start+=__popc(exceptions);
  }
}

// The decoder mirrors the paper's two-stage pipeline: cp.async moves the next
// aligned static tile while warps reconstruct the current tile from shared
// memory, and each lane preloads the next 32-value row into registers before
// decoding the current row. The wire format remains identical to zip_codec.cu.
__device__ void prefetch_static(const uint8_t* stat, uint8_t* sm,
                                uint32_t planes[3][128], size_t begin,
                                size_t active_warps, size_t groups,
                                size_t padded) {
  const uint32_t* global_planes=(const uint32_t*)(stat+padded);
  for(size_t v=threadIdx.x;v<active_warps*64;v+=blockDim.x) {
    unsigned shared=(unsigned)__cvta_generic_to_shared(sm+v*16);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
                 "r"(shared),"l"(stat+begin+v*16):"memory");
  }
  for(unsigned b=0;b<3;b++)
    for(size_t v=threadIdx.x;v<active_warps*8;v+=blockDim.x) {
      unsigned shared=(unsigned)__cvta_generic_to_shared((uint8_t*)planes[b]+v*16);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
                   "r"(shared),"l"((const uint8_t*)(global_planes+b*groups+begin/32)+v*16):"memory");
    }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__global__ void decode_tiled(const uint8_t* stat,const uint8_t* dyn,
                             uint16_t* out,const int* bases,size_t n,
                             size_t stride,size_t dynstride) {
  __shared__ __align__(16) uint8_t sm[2][tile_size];
  __shared__ __align__(16) uint32_t planes[2][3][128];
  __shared__ __align__(16) uint16_t reconstructed[tile_size];
  unsigned tid=threadIdx.x,lane=tid&31,warp=tid/32;
  size_t warps=(n+1023)/1024,groups=warps*32,padded=warps*1024;
  size_t first=(size_t)blockIdx.x*2*tile_size;
  unsigned peer=blockIdx.y;
  const uint8_t* src=stat+(size_t)peer*stride;
  const uint8_t* exceptions=dyn+(size_t)peer*dynstride;
  uint16_t* dst=out+(size_t)peer*n;
  int base=bases[peer];
  size_t active0=min((size_t)4,warps-first/1024);
  prefetch_static(src,sm[0],planes[0],first,active0,groups,padded);
  for(unsigned stage=0;stage<2;stage++) {
    size_t begin=first+(size_t)stage*tile_size;
    if(begin>=n)break;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    size_t active=min((size_t)4,warps-begin/1024);
    if(stage==0 && begin+tile_size<n) {
      size_t next=min((size_t)4,warps-(begin+tile_size)/1024);
      prefetch_static(src,sm[1],planes[1],begin+tile_size,next,groups,padded);
    }
    if(warp<active) {
      unsigned start=((const uint32_t*)(src+padded))[3*groups+begin/1024+warp];
      uint8_t next_sm=sm[stage][warp*1024+lane];
      uint32_t next_b0=planes[stage][0][warp*32];
      uint32_t next_b1=planes[stage][1][warp*32];
      uint32_t next_b2=planes[stage][2][warp*32];
      #pragma unroll
      for(unsigned j=0;j<32;j++) {
        uint8_t current_sm=next_sm;
        uint32_t b0=next_b0,b1=next_b1,b2=next_b2;
        if(j+1<32) {
          next_sm=sm[stage][warp*1024+(j+1)*32+lane];
          next_b0=planes[stage][0][warp*32+j+1];
          next_b1=planes[stage][1][warp*32+j+1];
          next_b2=planes[stage][2][warp*32+j+1];
        }
        unsigned code=((b0>>lane)&1)|(((b1>>lane)&1)<<1)|(((b2>>lane)&1)<<2);
        unsigned mask=~(b0|b1|b2);
        bool valid=begin+warp*1024+j*32+lane<n;
        unsigned exp=0;
        if(valid)exp=code?(unsigned)(base+code-1):
          (unsigned)exceptions[start+__popc(mask&((1u<<lane)-1u))];
        reconstructed[warp*1024+j*32+lane]=
          uint16_t(((current_sm&128u)<<8)|(exp<<7)|(current_sm&127u));
        start+=__popc(mask);
      }
    }
    __syncthreads();
    size_t valid=min((size_t)tile_size,n-begin);
    if((((uintptr_t)(dst+begin))&15)==0 && valid==tile_size) {
      for(size_t v=tid;v<tile_size/8;v+=blockDim.x)
        ((uint4*)(dst+begin))[v]=((const uint4*)reconstructed)[v];
    } else {
      for(size_t v=tid;v<valid;v+=blockDim.x)
        dst[begin+v]=reconstructed[v];
    }
    __syncthreads();
  }
}

// Candidate-only decoder: retain the paper's double-buffered static prefetch
// but write each reconstructed warp row directly to the final output. This
// tests whether avoiding a second shared-memory tile and vector-copy pass
// improves large All-Gather output without changing the wire format.
__global__ void decode_tiled_direct(const uint8_t* stat,const uint8_t* dyn,
                                    uint16_t* out,const int* bases,size_t n,
                                    size_t stride,size_t dynstride) {
  __shared__ __align__(16) uint8_t sm[2][tile_size];
  __shared__ __align__(16) uint32_t planes[2][3][128];
  unsigned tid=threadIdx.x,lane=tid&31,warp=tid/32;
  size_t warps=(n+1023)/1024,groups=warps*32,padded=warps*1024;
  size_t first=(size_t)blockIdx.x*2*tile_size;
  unsigned peer=blockIdx.y;
  const uint8_t* src=stat+(size_t)peer*stride;
  const uint8_t* exceptions=dyn+(size_t)peer*dynstride;
  uint16_t* dst=out+(size_t)peer*n;
  int base=bases[peer];
  size_t active0=min((size_t)4,warps-first/1024);
  prefetch_static(src,sm[0],planes[0],first,active0,groups,padded);
  for(unsigned stage=0;stage<2;stage++) {
    size_t begin=first+(size_t)stage*tile_size;
    if(begin>=n)break;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    size_t active=min((size_t)4,warps-begin/1024);
    if(stage==0 && begin+tile_size<n) {
      size_t next=min((size_t)4,warps-(begin+tile_size)/1024);
      prefetch_static(src,sm[1],planes[1],begin+tile_size,next,groups,padded);
    }
    if(warp<active) {
      unsigned start=((const uint32_t*)(src+padded))[3*groups+begin/1024+warp];
      uint8_t next_sm=sm[stage][warp*1024+lane];
      uint32_t next_b0=planes[stage][0][warp*32];
      uint32_t next_b1=planes[stage][1][warp*32];
      uint32_t next_b2=planes[stage][2][warp*32];
      #pragma unroll
      for(unsigned j=0;j<32;j++) {
        uint8_t current_sm=next_sm;
        uint32_t b0=next_b0,b1=next_b1,b2=next_b2;
        if(j+1<32) {
          next_sm=sm[stage][warp*1024+(j+1)*32+lane];
          next_b0=planes[stage][0][warp*32+j+1];
          next_b1=planes[stage][1][warp*32+j+1];
          next_b2=planes[stage][2][warp*32+j+1];
        }
        unsigned code=((b0>>lane)&1)|(((b1>>lane)&1)<<1)|(((b2>>lane)&1)<<2);
        unsigned mask=~(b0|b1|b2);
        size_t index=begin+warp*1024+j*32+lane;
        if(index<n) {
          unsigned exp=code?(unsigned)(base+code-1):
            (unsigned)exceptions[start+__popc(mask&((1u<<lane)-1u))];
          dst[index]=uint16_t(((current_sm&128u)<<8)|(exp<<7)|(current_sm&127u));
        }
        start+=__popc(mask);
      }
    }
    __syncthreads();
  }
}

// Paper-layout candidate: preserve shared reconstruction and vector output,
// but replace the row-by-row zero-point offset dependence with one warp-wide
// exclusive scan of the 32 row counts. The format and global scratch are
// unchanged; a separate entry point keeps the stable decoder untouched.
__global__ void decode_tiled_prefix(const uint8_t* stat,const uint8_t* dyn,
                                    uint16_t* out,const int* bases,size_t n,
                                    size_t stride,size_t dynstride) {
  __shared__ __align__(16) uint8_t sm[2][tile_size];
  __shared__ __align__(16) uint32_t planes[2][3][128];
  __shared__ __align__(16) uint16_t reconstructed[tile_size];
  unsigned tid=threadIdx.x,lane=tid&31,warp=tid/32;
  size_t warps=(n+1023)/1024,groups=warps*32,padded=warps*1024;
  size_t first=(size_t)blockIdx.x*2*tile_size;
  unsigned peer=blockIdx.y;
  const uint8_t* src=stat+(size_t)peer*stride;
  const uint8_t* exceptions=dyn+(size_t)peer*dynstride;
  uint16_t* dst=out+(size_t)peer*n;
  int base=bases[peer];
  size_t active0=min((size_t)4,warps-first/1024);
  prefetch_static(src,sm[0],planes[0],first,active0,groups,padded);
  for(unsigned stage=0;stage<2;stage++) {
    size_t begin=first+(size_t)stage*tile_size;
    if(begin>=n)break;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    size_t active=min((size_t)4,warps-begin/1024);
    if(stage==0 && begin+tile_size<n) {
      size_t next=min((size_t)4,warps-(begin+tile_size)/1024);
      prefetch_static(src,sm[1],planes[1],begin+tile_size,next,groups,padded);
    }
    if(warp<active) {
      unsigned start=((const uint32_t*)(src+padded))[3*groups+begin/1024+warp];
      unsigned my_b0=planes[stage][0][warp*32+lane];
      unsigned my_b1=planes[stage][1][warp*32+lane];
      unsigned my_b2=planes[stage][2][warp*32+lane];
      size_t row_begin=begin+warp*1024+lane*32;
      unsigned valid_count=(row_begin>=n?0:
                            (unsigned)min((size_t)32,n-row_begin));
      unsigned valid_mask=(valid_count==32?0xffffffffu:
                           (valid_count?((1u<<valid_count)-1u):0u));
      unsigned own_count=__popc(~(my_b0|my_b1|my_b2)&valid_mask);
      unsigned inclusive=own_count;
      #pragma unroll
      for(unsigned offset=1;offset<32;offset<<=1) {
        unsigned previous=__shfl_up_sync(0xffffffff,inclusive,offset);
        if(lane>=offset)inclusive+=previous;
      }
      unsigned row_offset=inclusive-own_count;
      #pragma unroll
      for(unsigned j=0;j<32;j++) {
        size_t index=begin+warp*1024+j*32+lane;
        unsigned b0=planes[stage][0][warp*32+j];
        unsigned b1=planes[stage][1][warp*32+j];
        unsigned b2=planes[stage][2][warp*32+j];
        unsigned code=((b0>>lane)&1)|(((b1>>lane)&1)<<1)|(((b2>>lane)&1)<<2);
        unsigned mask=~(b0|b1|b2);
        unsigned offset=__shfl_sync(0xffffffff,row_offset,j);
        unsigned exp=0;
        if(index<n)exp=code?(unsigned)(base+code-1):
          (unsigned)exceptions[start+offset+
                               __popc(mask&((1u<<lane)-1u))];
        uint8_t sign_mantissa=sm[stage][warp*1024+j*32+lane];
        reconstructed[warp*1024+j*32+lane]=
          uint16_t(((sign_mantissa&128u)<<8)|(exp<<7)|(sign_mantissa&127u));
      }
    }
    __syncthreads();
    size_t valid=min((size_t)tile_size,n-begin);
    if((((uintptr_t)(dst+begin))&15)==0 && valid==tile_size) {
      for(size_t v=tid;v<tile_size/8;v+=blockDim.x)
        ((uint4*)(dst+begin))[v]=((const uint4*)reconstructed)[v];
    } else {
      for(size_t v=tid;v<valid;v+=blockDim.x)
        dst[begin+v]=reconstructed[v];
    }
    __syncthreads();
  }
}

// §3.1 candidate: one 128-byte-aligned compressed block per rank, containing
// the unchanged static wire section followed by its exception bytes. Shared
// reconstruction and vector output remain the same as decode_tiled; only the
// address of each peer's section changes.
__global__ void decode_tiled_packed_kernel(const uint8_t* payload,
                                            uint16_t* out,const int* bases,
                                            size_t n,size_t static_stride,
                                            size_t payload_stride) {
  __shared__ __align__(16) uint8_t sm[2][tile_size];
  __shared__ __align__(16) uint32_t planes[2][3][128];
  __shared__ __align__(16) uint16_t reconstructed[tile_size];
  unsigned tid=threadIdx.x,lane=tid&31,warp=tid/32;
  size_t warps=(n+1023)/1024,groups=warps*32,padded=warps*1024;
  size_t first=(size_t)blockIdx.x*2*tile_size;
  unsigned peer=blockIdx.y;
  const uint8_t* src=payload+(size_t)peer*payload_stride;
  const uint8_t* exceptions=src+static_stride;
  uint16_t* dst=out+(size_t)peer*n;
  int base=bases[peer];
  size_t active0=min((size_t)4,warps-first/1024);
  prefetch_static(src,sm[0],planes[0],first,active0,groups,padded);
  for(unsigned stage=0;stage<2;stage++) {
    size_t begin=first+(size_t)stage*tile_size;
    if(begin>=n)break;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    size_t active=min((size_t)4,warps-begin/1024);
    if(stage==0 && begin+tile_size<n) {
      size_t next=min((size_t)4,warps-(begin+tile_size)/1024);
      prefetch_static(src,sm[1],planes[1],begin+tile_size,next,groups,padded);
    }
    if(warp<active) {
      unsigned start=((const uint32_t*)(src+padded))[3*groups+begin/1024+warp];
      uint8_t next_sm=sm[stage][warp*1024+lane];
      uint32_t next_b0=planes[stage][0][warp*32];
      uint32_t next_b1=planes[stage][1][warp*32];
      uint32_t next_b2=planes[stage][2][warp*32];
      #pragma unroll
      for(unsigned j=0;j<32;j++) {
        uint8_t current_sm=next_sm;
        uint32_t b0=next_b0,b1=next_b1,b2=next_b2;
        if(j+1<32) {
          next_sm=sm[stage][warp*1024+(j+1)*32+lane];
          next_b0=planes[stage][0][warp*32+j+1];
          next_b1=planes[stage][1][warp*32+j+1];
          next_b2=planes[stage][2][warp*32+j+1];
        }
        unsigned code=((b0>>lane)&1)|(((b1>>lane)&1)<<1)|(((b2>>lane)&1)<<2);
        unsigned mask=~(b0|b1|b2);
        bool valid=begin+warp*1024+j*32+lane<n;
        unsigned exp=0;
        if(valid)exp=code?(unsigned)(base+code-1):
          (unsigned)exceptions[start+__popc(mask&((1u<<lane)-1u))];
        reconstructed[warp*1024+j*32+lane]=
          uint16_t(((current_sm&128u)<<8)|(exp<<7)|(current_sm&127u));
        start+=__popc(mask);
      }
    }
    __syncthreads();
    size_t valid=min((size_t)tile_size,n-begin);
    if((((uintptr_t)(dst+begin))&15)==0 && valid==tile_size) {
      for(size_t v=tid;v<tile_size/8;v+=blockDim.x)
        ((uint4*)(dst+begin))[v]=((const uint4*)reconstructed)[v];
    } else {
      for(size_t v=tid;v<valid;v+=blockDim.x)
        dst[begin+v]=reconstructed[v];
    }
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
extern "C" int zip_encode_static_tiled(const void* input,void* stat,void* counts,
                                        const void* bases,size_t n,int peers,
                                        void* stream) {
  if(!n || peers<1 || peers>65535 || n>UINT32_MAX)return int(cudaErrorInvalidValue);
  auto s=(cudaStream_t)stream;
  auto e=cudaMemsetAsync(counts,0,peers*sizeof(uint32_t),s);if(e!=cudaSuccess)return e;
  size_t warps=(n+1023)/1024,stride=((warps*1412+127)/128)*128;
  encode_static_tiled<<<dim3((n+8191)/8192,peers),128,0,s>>>(
      (const uint16_t*)input,(uint8_t*)stat,(uint32_t*)counts,
      (const int*)bases,n,stride);
  return cudaGetLastError();
}
extern "C" int zip_encode_dynamic_tiled(const void* input,const void* stat,
                                         void* dyn,size_t n,int peers,
                                         void* stream) {
  if(!n || peers<1 || peers>65535 || n>UINT32_MAX)return int(cudaErrorInvalidValue);
  size_t warps=(n+1023)/1024,stride=((warps*1412+127)/128)*128;
  encode_dynamic_tiled<<<dim3((warps+3)/4,peers),128,0,(cudaStream_t)stream>>>(
      (const uint16_t*)input,(const uint8_t*)stat,(uint8_t*)dyn,n,stride);
  return cudaGetLastError();
}
extern "C" int zip_decode_tiled(const void* stat,const void* dyn,void* out,
                                 const void* bases,size_t n,int peers,
                                 size_t dynstride,void* stream) {
  if(!n || peers<1 || peers>65535 || n>UINT32_MAX || dynstride<((n+1023)/1024)*1024)
    return int(cudaErrorInvalidValue);
  size_t warps=(n+1023)/1024,stride=((warps*1412+127)/128)*128;
  decode_tiled<<<dim3((n+8191)/8192,peers),128,0,(cudaStream_t)stream>>>(
      (const uint8_t*)stat,(const uint8_t*)dyn,(uint16_t*)out,(const int*)bases,
      n,stride,dynstride);
  return cudaGetLastError();
}

// The All-Gather candidate first receives dynamic sections contiguously at
// the maximum actual exception count. Its host-side metadata validation
// guarantees each peer's count is at most dynstride, so the decoder can use a
// smaller stride without an extra split/combine copy. The stable entry point
// above keeps its original padded-capacity contract.
extern "C" int zip_decode_tiled_compact(const void* stat,const void* dyn,
                                         void* out,const void* bases,size_t n,
                                         int peers,size_t dynstride,void* stream) {
  if(!n || peers<1 || peers>65535 || n>UINT32_MAX || dynstride>n)
    return int(cudaErrorInvalidValue);
  size_t warps=(n+1023)/1024,stride=((warps*1412+127)/128)*128;
  decode_tiled<<<dim3((n+8191)/8192,peers),128,0,(cudaStream_t)stream>>>(
      (const uint8_t*)stat,(const uint8_t*)dyn,(uint16_t*)out,(const int*)bases,
      n,stride,dynstride);
  return cudaGetLastError();
}

extern "C" int zip_decode_tiled_compact_direct(const void* stat,
                                                const void* dyn,void* out,
                                                const void* bases,size_t n,
                                                int peers,size_t dynstride,
                                                void* stream) {
  if(!n || peers<1 || peers>65535 || n>UINT32_MAX || dynstride>n)
    return int(cudaErrorInvalidValue);
  size_t warps=(n+1023)/1024,stride=((warps*1412+127)/128)*128;
  decode_tiled_direct<<<dim3((n+8191)/8192,peers),128,0,
                         (cudaStream_t)stream>>>(
      (const uint8_t*)stat,(const uint8_t*)dyn,(uint16_t*)out,
      (const int*)bases,n,stride,dynstride);
  return cudaGetLastError();
}

extern "C" int zip_decode_tiled_compact_prefix(const void* stat,
                                                const void* dyn,void* out,
                                                const void* bases,size_t n,
                                                int peers,size_t dynstride,
                                                void* stream) {
  if(!n || peers<1 || peers>65535 || n>UINT32_MAX || dynstride>n)
    return int(cudaErrorInvalidValue);
  size_t warps=(n+1023)/1024,stride=((warps*1412+127)/128)*128;
  decode_tiled_prefix<<<dim3((n+8191)/8192,peers),128,0,
                         (cudaStream_t)stream>>>(
      (const uint8_t*)stat,(const uint8_t*)dyn,(uint16_t*)out,
      (const int*)bases,n,stride,dynstride);
  return cudaGetLastError();
}

extern "C" int zip_decode_tiled_packed(const void* payload,void* out,
                                        const void* bases,size_t n,int peers,
                                        size_t payload_stride,void* stream) {
  if(!n || peers<1 || peers>65535 || n>UINT32_MAX ||
     payload_stride&127)
    return int(cudaErrorInvalidValue);
  size_t warps=(n+1023)/1024;
  size_t static_stride=((warps*1412+127)/128)*128;
  if(payload_stride<static_stride || payload_stride>static_stride+n+127)
    return int(cudaErrorInvalidValue);
  decode_tiled_packed_kernel<<<dim3((n+8191)/8192,peers),128,0,
                                (cudaStream_t)stream>>>(
      (const uint8_t*)payload,(uint16_t*)out,(const int*)bases,n,
      static_stride,payload_stride);
  return cudaGetLastError();
}
