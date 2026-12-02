#pragma once
#include <cstddef>
#include <cstdint>
#include <ctime>
namespace bench_mem_overhead {
enum Kind { Plan=0, Acquire=1, Register=2, Release=3, RmaLookup=4, Kinds=5 };
struct State {
  bool enabled=false;
  unsigned depth=0;
  uint64_t exclusive[Kinds]={}, count[Kinds]={}, children[64]={};
  uint64_t overflow=0;
};
extern thread_local State state;
inline uint64_t now() { timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return uint64_t(t.tv_sec)*1000000000ull+t.tv_nsec; }
struct Scope {
  Kind kind; bool active; unsigned level=0; uint64_t start=0;
  explicit Scope(Kind k):kind(k),active(state.enabled) {
    if(!active)return;
    if(state.depth>=64){++state.overflow;active=false;return;}
    level=state.depth++;state.children[level]=0;start=now();
  }
  ~Scope() {
    if(!active)return;
    const uint64_t elapsed=now()-start;
    state.exclusive[kind]+=elapsed-state.children[level];++state.count[kind];
    --state.depth;
    if(level)state.children[level-1]+=elapsed;
  }
};
}
