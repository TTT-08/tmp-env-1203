#include "memory_overhead.h"
#include <algorithm>
namespace bench_mem_overhead { thread_local State state; }
extern "C" __attribute__((visibility("default"))) int benchMemMgmtBegin() {
  using namespace bench_mem_overhead;
  if(state.enabled||state.depth)return -1;
  state=State{};state.enabled=true;return 0;
}
extern "C" __attribute__((visibility("default"))) int benchMemMgmtEnd(uint64_t* out,size_t n) {
  using namespace bench_mem_overhead;
  if(!out||n<12||!state.enabled||state.depth)return -1;
  state.enabled=false;
  for(int i=0;i<Kinds;i++){out[i]=state.exclusive[i];out[Kinds+i]=state.count[i];}
  out[10]=state.overflow;out[11]=1;
  return state.overflow?-2:0;
}
extern "C" __attribute__((visibility("default"))) int benchMemMgmtCalibrate(uint64_t* out,size_t n) {
  using namespace bench_mem_overhead;
  if(!out||n<4||state.enabled||state.depth)return -1;
  constexpr size_t N=4096;uint64_t samples[N];state=State{};state.enabled=true;
  const uint64_t start=now();
  for(size_t i=0;i<N;i++){
    const uint64_t before=state.exclusive[Plan];
    {Scope empty(Plan);asm volatile("" ::: "memory");}
    samples[i]=state.exclusive[Plan]-before;
  }
  out[3]=now()-start;state.enabled=false;
  std::sort(samples,samples+N);out[0]=samples[0];out[1]=samples[N/2];out[2]=samples[N-1];
  state=State{};return 0;
}
