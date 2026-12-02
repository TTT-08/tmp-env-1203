#pragma once
#include <stddef.h>
#include <nccl.h>
enum PaperMemoryEvent { PM_ALLOC,PM_FREE,PM_WINDOW_REGISTER,PM_ORDINARY_REGISTER,
  PM_WINDOW_DEREGISTER,PM_ORDINARY_DEREGISTER,PM_ACQUIRE,PM_SCRATCH_ALLOC,
  PM_PERSIST_ALLOC,PM_PERSIST_FREE,PM_EVENT_COUNT };
struct PaperMemoryStats {
  unsigned long long calls[PM_EVENT_COUNT]={},bytes[PM_EVENT_COUNT]={};
  size_t pool_physical=0,pool_virtual=0,registered_logical=0,registered_physical=0;
  size_t active_lease_bytes=0,active_leases=0,pool_blocks=0,pool_count=0;
  size_t codec_persistent_live=0,codec_scratch_call_peak=0;
  size_t pool_physical_peak=0;
  size_t symmetric_windows=0,ordinary_handles=0;
};
void paperMemoryEvent(PaperMemoryEvent kind,size_t bytes=0);
void paperScratchPeak(size_t bytes);
ncclResult_t paperMemorySnapshot(PaperMemoryStats* stats);
// Quiescent process only; rejects live leases, including graph-owned storage.
// 0: retain. 1: drop registrations, retain storage. 2: free pools + registrations.
ncclResult_t paperMemoryReset(int mode);
void paperMemoryResetPeaks();
bool paperFreshBuffers();
bool paperSetFreshBuffers(bool enabled);
bool paperFindWindow(const void* ptr,ncclComm_t comm,ncclWindow_t* window,size_t* offset);
