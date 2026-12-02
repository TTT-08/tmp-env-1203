#include "stage_lifetime.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
namespace {
struct Range { uintptr_t first,last; bool borrowed; };
thread_local bool enabled=false;
thread_local uintptr_t begin=0,end=0;
thread_local cudaStream_t serialStream=nullptr;
thread_local std::vector<Range> ranges;
thread_local uint64_t stats[4]={}; // borrow calls/bytes, fallback calls/bytes
}
CocclStageLifetime::CocclStageLifetime(void* base,size_t bytes,cudaStream_t stream,bool eligible) {
 const char* flag=std::getenv("COCCL_STAGE_LIFETIME");
 if(!eligible || enabled || !base || !bytes || !flag || std::strcmp(flag,"1"))return;
 cudaStreamCaptureStatus capture;
 if(cudaStreamIsCapturing(stream,&capture)!=cudaSuccess || capture!=cudaStreamCaptureStatusNone)return;
 begin=reinterpret_cast<uintptr_t>(base);end=begin+bytes;
 if(end<begin)return;
 ranges.clear();serialStream=stream;enabled=active=true;
}
void CocclStageLifetime::protect(const void* p,size_t bytes) {
 if(!active || !p || !bytes)return;
 uintptr_t first=reinterpret_cast<uintptr_t>(p),last=first+bytes;
 if(last<first)last=UINTPTR_MAX;
 first=std::max(first,begin);last=std::min(last,end);
 if(first<last)ranges.push_back({first,last,false});
}
CocclStageLifetime::~CocclStageLifetime(){if(active){enabled=false;ranges.clear();}}
ncclResult_t cocclStageGetBuffer(ncclComm_t owner,size_t bytes,cudaStream_t stream,cocclBufferHandle* handle) {
 if(enabled && stream==serialStream && bytes) {
  auto ordered=ranges;
  std::sort(ordered.begin(),ordered.end(),[](Range a,Range b){return a.first<b.first;});
  uintptr_t cursor=(begin+255)&~uintptr_t(255);
  for(auto r:ordered){if(cursor<=r.first && bytes<=r.first-cursor)break;cursor=std::max(cursor,(r.last+255)&~uintptr_t(255));}
  if(cursor<=end && bytes<=end-cursor){
   *handle={};handle->ptr=reinterpret_cast<void*>(cursor);handle->bytes=bytes;handle->ownerComm=owner;
   ranges.push_back({cursor,cursor+bytes,true});stats[0]++;stats[1]+=bytes;return ncclSuccess;
  }
 }
 stats[2]++;stats[3]+=bytes;
 return cocclGetUnregisteredBuffer(owner,bytes,stream,handle);
}
ncclResult_t cocclStageReleaseBuffer(cocclBufferHandle* h,cudaStream_t stream) {
 if(h->ptr && !h->block && enabled && stream==serialStream){
  auto it=std::find_if(ranges.begin(),ranges.end(),[&](Range r){return r.borrowed && r.first==reinterpret_cast<uintptr_t>(h->ptr);});
  if(it!=ranges.end()){ranges.erase(it);*h={};return ncclSuccess;}
  return ncclInternalError;
 }
 return cocclReleaseBuffer(h,stream);
}
extern "C" __attribute__((visibility("default"))) int cocclStageLifetimeStats(uint64_t* out,size_t count){
 if(!out || count<4)return 1;std::copy(stats,stats+4,out);return 0;
}
