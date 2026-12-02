#pragma once
#include <nccl.h>
#include <cstdlib>
ncclComm_t cocclCodecSetScratchOwner(ncclComm_t owner);
struct UnifiedScratchOwnerScope {
  ncclComm_t previous;
  UnifiedScratchOwnerScope(ncclComm_t owner) {
    const char* v=std::getenv("COCCL_UNIFIED_CODEC_SCRATCH");
    // Final runtime default is enabled; explicit 0 is ablation-only.
    previous=cocclCodecSetScratchOwner(!v||v[0]=='1'?owner:nullptr);
  }
  ~UnifiedScratchOwnerScope(){cocclCodecSetScratchOwner(previous);}
};
