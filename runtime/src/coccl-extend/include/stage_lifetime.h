#pragma once
#include "core/memory/coccl_buffer_management.h"
#include <cstddef>
// Serial-stream only. Scope lifetime is the host submission of one stage.
struct CocclStageLifetime {
  bool active = false;
  CocclStageLifetime(void* base, size_t bytes, cudaStream_t stream, bool eligible);
  void protect(const void* pointer, size_t bytes);
  ~CocclStageLifetime();
};
ncclResult_t cocclStageGetBuffer(ncclComm_t,size_t,cudaStream_t,cocclBufferHandle*);
ncclResult_t cocclStageReleaseBuffer(cocclBufferHandle*,cudaStream_t);
