#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include "../a800-20260929/src/coccl/tests/coccl-tests/src/coccl_paper_input.h"
static inline float zip_uniform(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
  x *= 0x846ca68bu; x ^= x >> 16;
  return float((x >> 8)+1u)/16777217.0f;
}
static inline float zip_value(uint64_t index,int rank,unsigned seed) {
  uint32_t h=uint32_t(index)^(uint32_t(index>>32)*7919u)^
             (uint32_t(rank)*2654435761u)^seed;
  float u=zip_uniform(h);
  return sqrtf(-2.0f*logf(u))*cosf(6.283185307f*zip_uniform(h+12345u));
}
static inline uint32_t bits(float value) { uint32_t out; memcpy(&out,&value,4); return out; }
static inline uint16_t bf16(float value) { uint32_t x=bits(value); return uint16_t((x+0x7fffu+((x>>16)&1u))>>16); }
int main() {
  unsigned long long compared=0, float_mismatch=0, bf16_mismatch=0;
  for(int rank=0;rank<16;rank++) for(uint64_t k=0;k<10000;k++) {
    uint64_t index=(k*8388617ull)^(k%5==0 ? (1ull<<32) : 0ull);
    float a=cocclPaperValue(index,rank,20260930u,1);
    float b=zip_value(index,rank,20260930u);
    compared++;float_mismatch+=bits(a)!=bits(b);bf16_mismatch+=bf16(a)!=bf16(b);
  }
  printf("compared=%llu float_mismatch=%llu bf16_mismatch=%llu\n",compared,float_mismatch,bf16_mismatch);
  return float_mismatch||bf16_mismatch;
}
