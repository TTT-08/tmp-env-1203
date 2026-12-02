// NCCLZ paper-based component reconstruction, NOT the fused NCCL implementation.
// Implements interface quantization, device Raw/FixedLen arbitration and frames.
// GPU Huffman and encode/decode insertion into NCCL primitives remain unavailable.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <stddef.h>
struct Header {uint32_t magic,mode,count,width,payload_bytes,invalid;uint32_t reserve[26];};
static_assert(sizeof(Header)==128,"aligned frame header");
__device__ uint32_t zig(int32_t x){return (uint32_t(x)<<1)^uint32_t(-(x<0));}
__global__ void quant(const float* in,int32_t* out,size_t n,float step,uint32_t* invalid) {
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){float q=roundf(in[i]/step);if(!isfinite(q)||q>=2147483648.0f||q< -2147483648.0f){atomicExch(invalid,1u);out[i]=0;}else out[i]=(int32_t)q;}
}
__global__ void dequant(const int32_t* in,float* out,size_t n,float step) {
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=float(in[i])*step;
}
__global__ void init(Header* h,size_t n){h->magic=0x4e435a52;h->mode=0;h->count=n;h->width=0;h->payload_bytes=n*4;h->invalid=0;}
__global__ void width_scan(const int32_t* in,size_t n,Header* h) {
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;uint32_t w=i<n?32-__clz(zig(in[i])):0;
 for(int d=16;d;d>>=1)w=max(w,__shfl_down_sync(0xffffffff,w,d));
 if((threadIdx.x&31)==0)atomicMax(&h->width,w);
}
__global__ void arbitrate(Header* h,size_t cap,float bandwidth,float codec_gbs,uint32_t gain) {
 h->width=max(1u,h->width);
 uint64_t bytes=((uint64_t(h->count)+31)/32)*h->width*4;
 double raw_time=double(h->count)*4/bandwidth;
 double coded_time=4000.0+double(h->count)*8/codec_gbs+double(bytes)/bandwidth;
 bool fits=bytes+128<=cap;
 bool smaller=(bytes+128)*1000 < uint64_t(h->count)*4*(1000-gain);
 if(fits&&smaller&&coded_time<raw_time){h->mode=1;h->payload_bytes=bytes;}
 else if(uint64_t(h->count)*4+128>cap)h->invalid=1;
}
__global__ void pack(const int32_t* in,Header* h) {
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(h->invalid)return;
 uint32_t* out=(uint32_t*)(h+1);
 if(h->mode==0){if(i<h->count)out[i]=uint32_t(in[i]);return;}
 size_t group=i/32;uint32_t x=i<h->count?zig(in[i]):0;int lane=threadIdx.x&31;
 if(group>=(h->count+31)/32)return;
 for(uint32_t bit=0;bit<h->width;bit++){
  uint32_t mask=__ballot_sync(0xffffffff,(x>>bit)&1);
  if(lane==0)out[group*h->width+bit]=mask;
 }
}
__global__ void unpack(const Header* h,int32_t* out,size_t expected,size_t frame_bytes,uint32_t* error) {
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=expected)return;
 uint64_t payload=h->mode==0 ? uint64_t(expected)*4 :
                  ((uint64_t(expected)+31)/32)*h->width*4;
 if(h->magic!=0x4e435a52 || h->invalid || h->count!=expected || h->mode>1 ||
    h->width>32 || h->width==0 || h->payload_bytes!=payload ||
    uint64_t(frame_bytes)<128+payload){atomicExch(error,1u);return;}
 const uint32_t* in=(const uint32_t*)(h+1);
 if(h->mode==0){out[i]=int32_t(in[i]);return;}
 uint32_t x=0;for(uint32_t bit=0;bit<h->width;bit++)x|=((in[(i/32)*h->width+bit]>>(i%32))&1)<<bit;
 out[i]=int32_t((x>>1)^uint32_t(-int32_t(x&1)));
}
extern "C" int nz_quantize(const void* x,void* q,size_t n,float step,void* error,void* stream) {
 if(!n||!(step>0)||!isfinite(step))return cudaErrorInvalidValue;
 auto s=(cudaStream_t)stream;cudaMemsetAsync(error,0,4,s);
 quant<<<(n+255)/256,256,0,s>>>((const float*)x,(int32_t*)q,n,step,(uint32_t*)error);return cudaGetLastError();
}
extern "C" int nz_dequantize(const void* q,void* x,size_t n,float step,void* stream) {
 dequant<<<(n+255)/256,256,0,(cudaStream_t)stream>>>((const int32_t*)q,(float*)x,n,step);return cudaGetLastError();
}
extern "C" int nz_encode(const void* q,void* frame,size_t n,size_t cap,float bandwidth,float codec_gbs,unsigned gain,void* stream) {
 if(!n||n>1048576||cap<128||bandwidth<=0||codec_gbs<=0||gain>999)return cudaErrorInvalidValue;
 auto s=(cudaStream_t)stream;init<<<1,1,0,s>>>((Header*)frame,n);
 width_scan<<<(n+255)/256,256,0,s>>>((const int32_t*)q,n,(Header*)frame);
 arbitrate<<<1,1,0,s>>>((Header*)frame,cap,bandwidth,codec_gbs,gain);
 pack<<<(n+255)/256,256,0,s>>>((const int32_t*)q,(Header*)frame);return cudaGetLastError();
}
extern "C" int nz_decode(const void* frame,size_t frame_bytes,void* q,size_t n,void* error,void* stream) {
 if(!n||n>1048576||frame_bytes<128)return cudaErrorInvalidValue;
 auto s=(cudaStream_t)stream;cudaMemsetAsync(error,0,4,s);
 unpack<<<(n+255)/256,256,0,s>>>((const Header*)frame,(int32_t*)q,n,frame_bytes,(uint32_t*)error);return cudaGetLastError();
}
