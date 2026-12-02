#include "core/memory/coccl_buffer_management.h"
#include "memory_overhead.h"
#include "bench_metrics.h"

#include "checks.h"
#include "core/memory/coccl_buffer_internal.h"

#include <map>
#include <memory>
#include <pthread.h>
#include "paper_memory_api.h"
#include <atomic>
#include <mutex>
#include <cstdlib>
#include <cerrno>
#include <limits>
#include <cstdint>
#include <vector>
#include <sstream>
#include <string>
#include "joint_diag.h"

namespace {
std::recursive_mutex budgetMutex;
std::atomic<unsigned long long> budgetRejects{0},poolTrims{0};
bool readMiB(const char* name,size_t* bytes) {
  *bytes=0;const char* s=std::getenv(name);if(!s||!*s)return true;
  if(*s=='-')return false;char* end=nullptr;errno=0;
  unsigned long long v=std::strtoull(s,&end,10);
  if(errno||*end||v>std::numeric_limits<size_t>::max()/(1ull<<20))return false;
  *bytes=(size_t)v*(1ull<<20);return true;
}
}

using namespace coccl_buffer;

namespace {
std::atomic<unsigned long long> pmCalls[PM_EVENT_COUNT],pmBytes[PM_EVENT_COUNT];
std::atomic<size_t> pmPersistent{0},pmScratchPeak{0};
std::atomic<size_t> pmPhysical{0},pmPhysicalPeak{0};
thread_local bool pmFresh=false;
thread_local ncclComm_t suiteOwner=nullptr;
}
void paperMemoryEvent(PaperMemoryEvent kind,size_t bytes) {
  ++pmCalls[kind];pmBytes[kind]+=bytes;
  if(kind==PM_PERSIST_ALLOC)pmPersistent+=bytes;
  if(kind==PM_PERSIST_FREE)pmPersistent-=bytes;
  if(kind==PM_ALLOC){size_t now=pmPhysical.fetch_add(bytes)+bytes,old=pmPhysicalPeak.load();while(old<now&&!pmPhysicalPeak.compare_exchange_weak(old,now)){};}
  if(kind==PM_FREE)pmPhysical-=bytes;
}
void paperMemoryResetPeaks(){pmPhysicalPeak=pmPhysical.load();pmScratchPeak=0;}
extern "C" __attribute__((visibility("default"))) void benchVmmResetPeak(){paperMemoryResetPeaks();}
extern "C" __attribute__((visibility("default"))) void suiteSetPoolOwner(ncclComm_t owner){suiteOwner=owner;}
bool paperFreshBuffers(){return pmFresh;}
bool paperSetFreshBuffers(bool enabled){bool old=pmFresh;pmFresh=enabled;return old;}
void paperScratchPeak(size_t bytes) {
  size_t old=pmScratchPeak.load();
  while(old<bytes&&!pmScratchPeak.compare_exchange_weak(old,bytes)){}
}

namespace {

pthread_mutex_t bufferLock = PTHREAD_MUTEX_INITIALIZER;
// Isolated cache partitions retain the SAME real owner/registration identity.
using FollowupPoolKey = std::pair<ncclComm_t, unsigned>;
std::map<FollowupPoolKey, std::unique_ptr<CommBufferPool>> commPools;
thread_local unsigned followupPrimitiveNamespace = 0;
thread_local cocclGraphBufferScope* graphScope = nullptr;
struct AlternatingLease {
  unsigned long long owner, registeredComm, generation, block, ptr, offset, bytes, stream;
};
thread_local bool alternatingTraceEnabled=false;
thread_local std::vector<AlternatingLease> alternatingTrace;
thread_local size_t alternatingTraceDropped=0;
std::map<void*,unsigned long long> alternatingBlockIds;
unsigned long long alternatingNextId=0;
void alternatingRecord(const cocclBufferHandle* b,ncclComm_t registered,cudaStream_t stream) {
  if(!alternatingTraceEnabled)return;
  if(alternatingTrace.size()>=65536){++alternatingTraceDropped;return;}
  auto& id=alternatingBlockIds[b->block];if(!id)id=++alternatingNextId;
  auto* base=static_cast<BufferBlock*>(b->block);void* begin=nullptr;
  if(base->backend==BufferBackend::Legacy)begin=static_cast<LegacyBlock*>(base)->ptr;
#if CUDART_VERSION >= 11030
  else begin=static_cast<VmmBlock*>(base)->ptr;
#endif
  alternatingTrace.push_back({(uintptr_t)b->ownerComm,(uintptr_t)registered,id,(uintptr_t)b->block,
       (uintptr_t)b->ptr,(uintptr_t)b->ptr-(uintptr_t)begin,b->bytes,(uintptr_t)stream});
}

CommBufferPool* findPool(ncclComm_t comm, unsigned partition = 0) {
  auto found = commPools.find({comm, partition});
  return found == commPools.end() ? nullptr : found->second.get();
}

ncclResult_t initPool(ncclComm_t comm, CommBufferPool* pool) {
  pool->ownerComm = comm;
  pool->cudaDev = comm->cudaDev;
  const char* forced = std::getenv("BENCH_POOL_BACKEND");
  if (!forced || (std::strcmp(forced,"legacy") && std::strcmp(forced,"vmm"))) return ncclInvalidArgument;
#if CUDART_VERSION >= 11030
  bool available = false;
  if (!std::strcmp(forced,"vmm")) NCCLCHECK(vmmInit(&pool->vmm, comm, &available));
  if (!std::strcmp(forced,"vmm") && !available) {
    WARN("BENCH_VMM_UNAVAILABLE rank=%d device=%d",comm->rank,comm->cudaDev);
    return ncclInvalidUsage;
  }
  if (available) pool->backend = BufferBackend::Vmm;
#endif
  INFO(COCCL_MEMORY, "COCCL buffer comm %p backend %s", comm,
       pool->backend == BufferBackend::Vmm ? "VMM" : "legacy");
  return ncclSuccess;
}

ncclResult_t deregisterComm(CommBufferPool* pool, ncclComm_t comm) {
#if CUDART_VERSION >= 11030
  if (pool->backend == BufferBackend::Vmm) {
    return vmmDeregisterComm(&pool->vmm, comm);
  }
#endif
  return legacyDeregisterComm(pool, comm);
}

ncclResult_t destroyPool(CommBufferPool* pool) {
#if CUDART_VERSION >= 11030
  if (pool->backend == BufferBackend::Vmm) {
    return vmmDestroy(&pool->vmm);
  }
#endif
  const size_t releasedBytes = pool->totalBytes;
  NCCLCHECK(legacyDestroy(pool));
  INFO(COCCL_MEMORY,
       "COCCL legacy buffer comm %p released %zu bytes", pool->ownerComm,
       releasedBytes);
  return ncclSuccess;
}

ncclResult_t acquire(ncclComm_t ownerComm, ncclComm_t registeredComm,
                     cocclBufferRegistrationKind registration, size_t bytes,
                     cudaStream_t stream,
                     cocclBufferHandle* buffer) {
  bench_mem_overhead::Scope overhead(bench_mem_overhead::Acquire);
  if (ownerComm == nullptr || buffer == nullptr) return ncclInvalidArgument;
  *buffer = {};
  if(suiteOwner) ownerComm=suiteOwner;

  pthread_mutex_lock(&bufferLock);
  CommBufferPool* pool = findPool(ownerComm, followupPrimitiveNamespace);
  if (!pool && followupPrimitiveNamespace && findPool(ownerComm)) {
    std::unique_ptr<CommBufferPool> created(new CommBufferPool());
    ncclResult_t initialized = initPool(ownerComm, created.get());
    if (initialized != ncclSuccess) {
      pthread_mutex_unlock(&bufferLock);
      return initialized;
    }
    pool = created.get();
    commPools.emplace(FollowupPoolKey{ownerComm, followupPrimitiveNamespace}, std::move(created));
  }
  pthread_mutex_unlock(&bufferLock);
  if (pool == nullptr) return ncclInvalidUsage;
  CUDACHECK(cudaSetDevice(pool->cudaDev));
  bytes = alignUp(bytes == 0 ? 1 : bytes);
  std::lock_guard<std::recursive_mutex> budgetGuard(budgetMutex);
  size_t budget=0;if(!readMiB("COCCL_ACTIVE_WORKSPACE_BUDGET_MIB",&budget))return ncclInvalidArgument;
  if(budget) {
    PaperMemoryStats stats;NCCLCHECK(paperMemorySnapshot(&stats));
    if(bytes>budget||stats.active_lease_bytes>budget-bytes){
      ++budgetRejects;
      WARN("COCCL unified workspace budget rejected active=%zu request=%zu budget=%zu",stats.active_lease_bytes,bytes,budget);
      return ncclInvalidUsage;
    }
  }
  paperMemoryEvent(PM_ACQUIRE,bytes);
#if CUDART_VERSION >= 11030
  if (pool->backend == BufferBackend::Vmm) {
    auto result=vmmAcquire(&pool->vmm, registeredComm, registration, bytes,stream,buffer);
    if(result==ncclSuccess)alternatingRecord(buffer,registeredComm,stream);
    return result;
  } else
#endif
  {
    auto result=legacyAcquire(pool,registeredComm,registration,bytes,stream,buffer);
    if(result==ncclSuccess)alternatingRecord(buffer,registeredComm,stream);
    return result;
  }
}

}  // namespace

ncclResult_t cocclBufferCommInit(ncclComm_t comm) {
  if (comm == nullptr) return ncclInvalidArgument;

  pthread_mutex_lock(&bufferLock);
  if (findPool(comm) == nullptr) {
    std::unique_ptr<CommBufferPool> pool(new CommBufferPool());
    ncclResult_t ret = initPool(comm, pool.get());
    if (ret == ncclSuccess) commPools.emplace(FollowupPoolKey{comm, 0}, std::move(pool));
    pthread_mutex_unlock(&bufferLock);
    return ret;
  }
  pthread_mutex_unlock(&bufferLock);
  return ncclSuccess;
}

ncclResult_t cocclBufferCommDestroy(ncclComm_t comm) {
  if (comm == nullptr) return ncclSuccess;

  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&bufferLock);
  // A parent-owned block may also be registered with a hierarchical child.
  for (auto& entry : commPools) {
    if (entry.first.first == comm) continue;
    NCCLCHECKGOTO(deregisterComm(entry.second.get(), comm), ret, exit);
  }

  {
    for (auto found = commPools.begin(); found != commPools.end();) {
      if (found->first.first != comm) { ++found; continue; }
      NCCLCHECKGOTO(destroyPool(found->second.get()), ret, exit);
      found = commPools.erase(found);
    }
  }

exit:
  pthread_mutex_unlock(&bufferLock);
  return ret;
}

ncclResult_t cocclGetBufferForComm(ncclComm_t ownerComm,
                                   ncclComm_t registeredComm, size_t bytes,
                                   cocclBufferRegistrationKind registration,
                                   cudaStream_t stream,
                                   cocclBufferHandle* buffer) {
  if (registeredComm == nullptr) return ncclInvalidArgument;
  return acquire(ownerComm, registeredComm, registration, bytes, stream,
                 buffer);
}

ncclResult_t cocclGetBuffer(ncclComm_t comm, size_t bytes,
                            cudaStream_t stream,
                            cocclBufferHandle* buffer) {
  return cocclGetBufferForComm(
      comm, comm, bytes, cocclBufferRegistrationKind::Ordinary, stream,
      buffer);
}

ncclResult_t cocclGetUnregisteredBuffer(ncclComm_t ownerComm, size_t bytes,
                                        cudaStream_t stream,
                                        cocclBufferHandle* buffer) {
  if (graphScope) {
    if (graphScope->owner != ownerComm)
      return ncclInvalidUsage;
    if (graphScope->replay) {
      const size_t i = graphScope->cursor++;
      if (i >= graphScope->leases.size() || graphScope->requested[i] != bytes ||
          graphScope->streams[i] != stream)
        return ncclInvalidUsage;
      *buffer = graphScope->leases[i];
      return ncclSuccess;
    }
    NCCLCHECK(acquire(ownerComm, nullptr, cocclBufferRegistrationKind::Ordinary,
                      bytes, stream, buffer));
    graphScope->leases.push_back(*buffer);
    graphScope->requested.push_back(bytes);
    graphScope->streams.push_back(stream);
    return ncclSuccess;
  }
  return acquire(ownerComm, nullptr, cocclBufferRegistrationKind::Ordinary,
                 bytes, stream, buffer);
}

ncclResult_t cocclBeginGraphBufferScope(cocclGraphBufferScope* scope, bool replay) {
  if (graphScope || !scope) return ncclInvalidUsage;
  scope->cursor = 0; scope->replay = replay; graphScope = scope;
  return ncclSuccess;
}

ncclResult_t cocclEndGraphBufferScope() {
  if (!graphScope) return ncclInvalidUsage;
  const bool valid = !graphScope->replay || graphScope->cursor == graphScope->leases.size();
  graphScope = nullptr;
  return valid ? ncclSuccess : ncclInvalidUsage;
}

ncclResult_t cocclRegisterBufferForComm(cocclBufferHandle* buffer,
                                        ncclComm_t registeredComm,
                                        cocclBufferRegistrationKind registration) {
  bench_mem_overhead::Scope overhead(bench_mem_overhead::Register);
  if (buffer == nullptr || buffer->slice == nullptr ||
      registeredComm == nullptr) {
    return ncclInvalidArgument;
  }

  BufferBlock* block = static_cast<BufferBlock*>(buffer->block);
#if CUDART_VERSION >= 11030
  if (block->backend == BufferBackend::Vmm) {
    return vmmRegister(buffer, registeredComm, registration);
  } else
#endif
  {
    return legacyRegister(buffer, registeredComm, registration);
  }
}

bool cocclGetBufferRmaInfo(const cocclBufferHandle& buffer,
                           ncclComm_t registeredComm,
                           cocclBufferRmaInfo* info) {
  bench_mem_overhead::Scope overhead(bench_mem_overhead::RmaLookup);
  *info = {};
  BufferBlock* base = static_cast<BufferBlock*>(buffer.block);
  BufferRegistration* found = nullptr;
  bool singleSegment = true;
#if CUDART_VERSION >= 11030
  if (base->backend == BufferBackend::Vmm) {
    VmmBlock* block = static_cast<VmmBlock*>(base);
    singleSegment = block->segments.size() == 1;
    for (BufferRegistration& registration : block->registrations) {
      if (registration.comm == registeredComm) {
        found = &registration;
        break;
      }
    }
  } else
#endif
  {
    LegacyBlock* block = static_cast<LegacyBlock*>(base);
    auto registration = block->registrations.find(registeredComm);
    if (registration != block->registrations.end()) {
      found = &registration->second;
    }
  }
  if (found == nullptr || found->window == nullptr) return false;
  info->window = found->window;
  info->bufferOffset = static_cast<char*>(buffer.ptr) -
      static_cast<char*>(found->ptr);
  info->singleSegment = singleSegment;
  return true;
}

ncclResult_t cocclReleaseBuffer(cocclBufferHandle* buffer,
                                cudaStream_t stream) {
  bench_mem_overhead::Scope overhead(bench_mem_overhead::Release);
  std::lock_guard<std::recursive_mutex> budgetGuard(budgetMutex);
  if (buffer == nullptr || buffer->slice == nullptr) return ncclSuccess;
  if (graphScope) {
    for (const auto& lease : graphScope->leases) {
      if (lease.slice == buffer->slice && lease.block == buffer->block) {
        *buffer = {};
        return ncclSuccess; // The graph, not this stage, owns the lease.
      }
    }
  }

  BufferBlock* block = static_cast<BufferBlock*>(buffer->block);
  ncclResult_t ret = ncclSuccess;
#if CUDART_VERSION >= 11030
  if (block->backend == BufferBackend::Vmm) {
    ret = vmmRelease(buffer, stream);
  } else
#endif
  {
    ret = legacyRelease(buffer, stream);
  }
  if (ret == ncclSuccess) *buffer = {};
  return ret;
}

namespace coccl_buffer {

ncclResult_t registerBuffer(ncclComm_t comm, void* ptr, size_t bytes,
                            cocclBufferRegistrationKind requested,
                            BufferRegistration* registration) {
  *registration = {};
  registration->comm = comm;
  registration->ptr = ptr;
  registration->bytes = bytes;
  registration->kind = requested;
  if (std::getenv("SUITE_DISABLE_REGISTRATION")) return ncclSuccess;
  bench::ColdScope measure(bench::Phase::Workspace);
  if (requested != cocclBufferRegistrationKind::Ordinary) {
    paperMemoryEvent(PM_WINDOW_REGISTER,bytes);
    NCCLCHECK(ncclCommWindowRegister(
        comm, ptr, bytes, &registration->window,
        NCCL_WIN_COLL_SYMMETRIC));
    if (registration->window != nullptr) {
      return ncclSuccess;
    }
  }
  paperMemoryEvent(PM_ORDINARY_REGISTER,bytes);
  NCCLCHECK(ncclCommRegister(comm, ptr, bytes, &registration->handle));
  return ncclSuccess;
}

ncclResult_t upgradeRegistration(
    BufferRegistration* registration,
    cocclBufferRegistrationKind requested) {
  if (std::getenv("SUITE_DISABLE_REGISTRATION")) return ncclSuccess;
  if (registrationSatisfies(*registration, requested)) return ncclSuccess;
  bench::ColdScope measure(bench::Phase::Workspace);
  paperMemoryEvent(PM_WINDOW_REGISTER,registration->bytes);
  NCCLCHECK(ncclCommWindowRegister(
      registration->comm, registration->ptr, registration->bytes,
      &registration->window, NCCL_WIN_COLL_SYMMETRIC));
  registration->kind = requested;
  return ncclSuccess;
}

ncclResult_t deregisterBuffer(BufferRegistration* registration) {
  ncclResult_t ret = ncclSuccess;
  if (registration->window != nullptr) {
    paperMemoryEvent(PM_WINDOW_DEREGISTER,registration->bytes);
    NCCLCHECKGOTO(ncclCommWindowDeregister(
        registration->comm, registration->window), ret, exit);
    registration->window = nullptr;
  }
  if (registration->handle != nullptr) {
    paperMemoryEvent(PM_ORDINARY_DEREGISTER,registration->bytes);
    NCCLCHECKGOTO(ncclCommDeregister(
        registration->comm, registration->handle), ret, exit);
    registration->handle = nullptr;
  }
exit:
  return ret;
}

bool registrationSatisfies(const BufferRegistration& registration,
                           cocclBufferRegistrationKind requested) {
  return requested == cocclBufferRegistrationKind::Ordinary ||
      registration.kind != cocclBufferRegistrationKind::Ordinary;
}

}  // namespace coccl_buffer

ncclResult_t paperMemorySnapshot(PaperMemoryStats* stats) {
  if(!stats)return ncclInvalidArgument;
  *stats={};
  for(int i=0;i<PM_EVENT_COUNT;++i){stats->calls[i]=pmCalls[i].load();stats->bytes[i]=pmBytes[i].load();}
  stats->codec_persistent_live=pmPersistent.load();stats->codec_scratch_call_peak=pmScratchPeak.load();
  stats->pool_physical_peak=pmPhysicalPeak.load();
  pthread_mutex_lock(&bufferLock);
  for(auto& entry:commPools){
    auto* pool=entry.second.get();++stats->pool_count;
#if CUDART_VERSION >= 11030
    if(pool->backend==BufferBackend::Vmm){
      stats->pool_physical+=pool->vmm.physicalBytes;stats->pool_virtual+=pool->vmm.virtualBytes;
      for(auto& b:pool->vmm.blocks){
        ++stats->pool_blocks;bool registered=false;
        for(auto& r:b->registrations)if(r.window||r.handle){stats->registered_logical+=r.bytes;registered=true;stats->symmetric_windows+=r.window!=nullptr;stats->ordinary_handles+=r.handle!=nullptr;}
        if(registered)stats->registered_physical+=b->capacity;
        for(auto& s:b->slices)if(s.state==SliceState::InUse){++stats->active_leases;stats->active_lease_bytes+=s.bytes;}
      }
      continue;
    }
#endif
    stats->pool_physical+=pool->totalBytes;stats->pool_virtual+=pool->totalBytes;
    for(auto& b:pool->blocks){
      ++stats->pool_blocks;bool registered=false;
      for(auto& r:b->registrations)if(r.second.window||r.second.handle){stats->registered_logical+=r.second.bytes;registered=true;stats->symmetric_windows+=r.second.window!=nullptr;stats->ordinary_handles+=r.second.handle!=nullptr;}
      if(registered)stats->registered_physical+=b->capacity;
      for(auto& s:b->slices)if(s.state==SliceState::InUse){++stats->active_leases;stats->active_lease_bytes+=s.bytes;}
    }
  }
  pthread_mutex_unlock(&bufferLock);return ncclSuccess;
}

ncclResult_t paperMemoryReset(int mode) {
  if(mode<0||mode>2)return ncclInvalidArgument;
  if(mode==0)return ncclSuccess;
  CUDACHECK(cudaDeviceSynchronize());
  PaperMemoryStats stats;NCCLCHECK(paperMemorySnapshot(&stats));
  if(stats.active_leases!=0)return ncclInvalidUsage;
  pthread_mutex_lock(&bufferLock);ncclResult_t result=ncclSuccess;
  for(auto& entry:commPools){
    auto* pool=entry.second.get();
    if(mode==2){result=destroyPool(pool);if(result!=ncclSuccess)break;continue;}
#if CUDART_VERSION >= 11030
    if(pool->backend==BufferBackend::Vmm){
      for(auto& b:pool->vmm.blocks){
        for(auto& r:b->registrations){result=coccl_buffer::deregisterBuffer(&r);if(result!=ncclSuccess)break;}
        if(result!=ncclSuccess)break;
        b->registrations.clear();
      }
      if(result==ncclSuccess)pool->vmm.registeredBytes=0;else break;
      continue;
    }
#endif
    for(auto& b:pool->blocks){
      for(auto& r:b->registrations){result=coccl_buffer::deregisterBuffer(&r.second);if(result!=ncclSuccess)break;}
      if(result!=ncclSuccess)break;
      b->registrations.clear();
    }
    if(result!=ncclSuccess)break;
  }
  pthread_mutex_unlock(&bufferLock);return result;
}

bool paperFindWindow(const void* ptr,ncclComm_t comm,ncclWindow_t* window,size_t* offset){
  const uintptr_t address=reinterpret_cast<uintptr_t>(ptr);bool found=false;
  pthread_mutex_lock(&bufferLock);
  for(auto& entry:commPools){
    auto* pool=entry.second.get();
#if CUDART_VERSION >= 11030
    if(pool->backend==BufferBackend::Vmm){
      for(auto& b:pool->vmm.blocks){
        if(b->segments.size()!=1)continue;
        for(auto& r:b->registrations){auto base=reinterpret_cast<uintptr_t>(r.ptr);
          if(r.comm==comm&&r.window&&address>=base&&address-base<r.bytes){*window=r.window;*offset=address-base;found=true;break;}}
        if(found)break;
      }
      if(found)break;continue;
    }
#endif
    for(auto& b:pool->blocks){auto it=b->registrations.find(comm);if(it==b->registrations.end())continue;auto& r=it->second;auto base=reinterpret_cast<uintptr_t>(r.ptr);
      if(r.window&&address>=base&&address-base<r.bytes){*window=r.window;*offset=address-base;found=true;break;}}
    if(found)break;
  }
  pthread_mutex_unlock(&bufferLock);return found;
}

// Diagnostic-only acquisition trace. Disabled during all timed hot rounds.
extern "C" __attribute__((visibility("default"))) int cocclAlternatingTraceBegin() {
  alternatingTrace.clear();alternatingTraceDropped=0;alternatingTraceEnabled=true;return 0;
}
extern "C" __attribute__((visibility("default"))) int cocclAlternatingTraceEnd() {
  alternatingTraceEnabled=false;return alternatingTraceDropped?int(ncclInvalidUsage):0;
}
extern "C" __attribute__((visibility("default"))) int cocclAlternatingTraceRead(
    unsigned long long* out,size_t rows,size_t* count) {
  if(!count)return int(ncclInvalidArgument);*count=alternatingTrace.size();
  if(!out)return 0;if(rows<alternatingTrace.size())return int(ncclInvalidArgument);
  for(size_t i=0;i<alternatingTrace.size();++i){const auto& v=alternatingTrace[i];
    unsigned long long fields[]={v.owner,v.registeredComm,v.generation,v.block,v.ptr,v.offset,v.bytes,v.stream};
    for(size_t j=0;j<8;++j)out[i*8+j]=fields[j];}
  return 0;
}

// Per-owner quiescent trim includes every cache partition. legacyDestroy
// synchronizes the device; this is never part of the hot private/shared test.
extern "C" __attribute__((visibility("default"))) int cocclAlternatingTrimOwner(ncclComm_t owner) {
  std::lock_guard<std::recursive_mutex> guard(budgetMutex);
  pthread_mutex_lock(&bufferLock);
  ncclResult_t result=ncclSuccess;
  if(!findPool(owner)||graphScope){pthread_mutex_unlock(&bufferLock);return int(ncclInvalidUsage);}
  for(auto& entry:commPools){
    if(entry.first.first!=owner)continue;
    auto* pool=entry.second.get();
    if(pool->backend!=BufferBackend::Legacy){pthread_mutex_unlock(&bufferLock);return int(ncclInvalidUsage);}
    for(auto& block:pool->blocks)for(auto& slice:block->slices){
      if(slice.state==SliceState::InUse){pthread_mutex_unlock(&bufferLock);return int(ncclInvalidUsage);}
      if(slice.state==SliceState::Pending && (!slice.doneEvent || cudaEventQuery(slice.doneEvent)!=cudaSuccess)){
        pthread_mutex_unlock(&bufferLock);return int(ncclInvalidUsage);}
    }
  }
  for(auto& entry:commPools){
    if(entry.first.first!=owner)continue;
    auto* pool=entry.second.get();
    for(auto& block:pool->blocks)alternatingBlockIds.erase(block.get());
    result=legacyDestroy(pool);
    if(result!=ncclSuccess)break;
  }
  if(result==ncclSuccess)++poolTrims;
  pthread_mutex_unlock(&bufferLock);return int(result);
}

// Quiescent-call retention policy. Never evict active/graph-owned leases.
extern "C" __attribute__((visibility("default"))) int cocclBudgetFinishCall(int force) {
  std::lock_guard<std::recursive_mutex> guard(budgetMutex);
  size_t cap=0;if(!readMiB("COCCL_POOL_RETAIN_MIB",&cap))return (int)ncclInvalidArgument;
  PaperMemoryStats s;ncclResult_t r=paperMemorySnapshot(&s);if(r!=ncclSuccess)return (int)r;
  if(!force&&(!cap||s.pool_physical<=cap))return 0;
  if(s.active_leases)return (int)ncclInvalidUsage;
  r=paperMemoryReset(2);if(r==ncclSuccess)++poolTrims;return (int)r;
}
extern "C" __attribute__((visibility("default"))) int cocclUnifiedMemoryStats(unsigned long long* out,size_t n) {
  if(!out||n<8)return (int)ncclInvalidArgument;
  PaperMemoryStats s;ncclResult_t r=paperMemorySnapshot(&s);if(r!=ncclSuccess)return (int)r;
  out[0]=s.pool_physical;out[1]=s.pool_physical_peak;out[2]=s.active_lease_bytes;
  out[3]=s.active_leases;out[4]=s.codec_scratch_call_peak;out[5]=s.codec_persistent_live;
  out[6]=budgetRejects.load();out[7]=poolTrims.load();return 0;
}

// Call only at existing step boundaries. One 11-word row per slice.
extern "C" __attribute__((visibility("default"))) int cocclPoolInventory(
    unsigned long long* out, size_t rows, size_t* count) {
  if(!count)return (int)ncclInvalidArgument;
  std::lock_guard<std::recursive_mutex> guard(budgetMutex);
  pthread_mutex_lock(&bufferLock);
  size_t n=0;
  auto emit=[&](ncclComm_t owner,auto& block,int backend,size_t registrations) {
    for(auto& slice:block->slices){
      if(out&&n<rows){auto* r=out+n*11;
        r[0]=(uintptr_t)owner;r[1]=(uintptr_t)block->ptr;r[2]=block->capacity;
        r[3]=slice.offset;r[4]=slice.bytes;r[5]=(int)slice.state;
        r[6]=slice.doneEvent?cudaEventQuery(slice.doneEvent)==cudaSuccess:1;
        r[7]=(uintptr_t)slice.pendingStream;r[8]=registrations;r[9]=backend;r[10]=block->cudaDev;
      }
      ++n;
    }
  };
  for(auto& entry:commPools){auto* p=entry.second.get();
#if CUDART_VERSION >= 11030
    if(p->backend==BufferBackend::Vmm){
      for(auto& b:p->vmm.blocks)emit(entry.first.first,b,1,b->registrations.size());
      continue;
    }
#endif
    for(auto& b:p->blocks)emit(entry.first.first,b,0,b->registrations.size());
  }
  *count=n;pthread_mutex_unlock(&bufferLock);
  return out&&n>rows?(int)ncclInvalidArgument:0;
}

// No allocation, stream operation or synchronization in this setter.
extern "C" __attribute__((visibility("default"))) int benchFollowupSetPrimitiveNamespace(unsigned id) {
  if(id>4 || graphScope)return int(ncclInvalidArgument);
  followupPrimitiveNamespace=id;return 0;
}

// Boundary-only diagnostic: enumerate physical handles and actual slice state.
extern "C" __attribute__((visibility("default"))) const char* benchJointInventory() {
 static thread_local std::string result;
 std::lock_guard<std::recursive_mutex> guard(budgetMutex);
 pthread_mutex_lock(&bufferLock);std::ostringstream o;o<<"[";bool comma=false;
 for(auto& entry:commPools){auto* p=entry.second.get();
#if CUDART_VERSION >= 11030
  if(p->backend==BufferBackend::Vmm)for(auto& b:p->vmm.blocks){
   if(comma)o<<",";comma=true;
   o<<"{\"owner\":"<<(uintptr_t)entry.first.first<<",\"namespace\":"<<entry.first.second<<",\"block_object\":"<<(uintptr_t)b.get()<<",\"base\":"<<(uintptr_t)b->ptr<<",\"capacity\":"<<b->capacity<<",\"backend\":1,\"device\":"<<b->cudaDev<<",\"chunk_bytes\":"<<p->vmm.chunkBytes<<",\"granularity\":"<<p->vmm.granularity<<",\"segments\":[";
   size_t offset=0;for(size_t i=0;i<b->segments.size();++i){if(i)o<<",";auto& s=b->segments[i];o<<"{\"handle\":"<<s.handle<<",\"backing_id\":"<<jointBackingId(s.handle)<<",\"bytes\":"<<s.bytes<<",\"mapping_offset\":"<<offset<<"}";offset+=s.bytes;}
   o<<"],\"slices\":[";bool sc=false;for(auto& s:b->slices){if(sc)o<<",";sc=true;o<<"{\"offset\":"<<s.offset<<",\"bytes\":"<<s.bytes<<",\"state\":"<<int(s.state)<<",\"event_ready\":"<<(s.doneEvent?cudaEventQuery(s.doneEvent)==cudaSuccess:1)<<"}";}
   o<<"],\"registrations\":[";for(size_t i=0;i<b->registrations.size();++i){if(i)o<<",";auto& r=b->registrations[i];o<<"{\"comm\":"<<(uintptr_t)r.comm<<",\"bytes\":"<<r.bytes<<",\"ordinary\":"<<(r.handle?1:0)<<",\"symmetric\":"<<(r.window?1:0)<<"}";}o<<"]}";
  }
#endif
 }
 o<<"]";pthread_mutex_unlock(&bufferLock);result=o.str();return result.c_str();
}

// One diagnostic row per unique physical block, not per registration view.
extern "C" __attribute__((visibility("default"))) int benchFollowupNamespaceInventory(
    unsigned long long* out,size_t rows,size_t* count) {
  if(!count)return int(ncclInvalidArgument);
  std::lock_guard<std::recursive_mutex> guard(budgetMutex);
  pthread_mutex_lock(&bufferLock);size_t n=0;
  auto emit=[&](const FollowupPoolKey& key,auto& block,int backend,size_t registrations){
    if(out && n<rows){unsigned long long values[]={
      (uintptr_t)key.first,key.second,(uintptr_t)block->ptr,block->capacity,
      (unsigned long long)backend,(unsigned long long)block->cudaDev,registrations};
      for(size_t j=0;j<7;++j)out[n*7+j]=values[j];}
    ++n;
  };
  for(auto& entry:commPools){auto* p=entry.second.get();
#if CUDART_VERSION >= 11030
    if(p->backend==BufferBackend::Vmm){
      for(auto& b:p->vmm.blocks)emit(entry.first,b,1,b->registrations.size());continue;}
#endif
    for(auto& b:p->blocks)emit(entry.first,b,0,b->registrations.size());
  }
  *count=n;pthread_mutex_unlock(&bufferLock);
  return out&&n>rows?int(ncclInvalidArgument):0;
}
