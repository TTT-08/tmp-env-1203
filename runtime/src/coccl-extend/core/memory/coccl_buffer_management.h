#ifndef COCCL_BUFFER_MANAGEMENT_H_
#define COCCL_BUFFER_MANAGEMENT_H_

#include <stddef.h>
#include <vector>

#include "nccl.h"

// A workspace lease owned by one NCCL communicator. Primitive code consumes
// ptr/bytes and returns the opaque backend fields through cocclReleaseBuffer.
struct cocclBufferHandle {
  void* ptr = nullptr;
  size_t bytes = 0;
  ncclComm_t ownerComm = nullptr;
  void* block = nullptr;
  void* slice = nullptr;
};

// Internal fixed-plan graph preparation scope. Nested unregistered scratch
// leases are discovered by an eager traversal, then replayed during capture.
struct cocclGraphBufferScope {
  ncclComm_t owner = nullptr;
  cudaStream_t stream = nullptr;
  std::vector<cocclBufferHandle> leases;
  std::vector<size_t> requested;
  std::vector<cudaStream_t> streams;
  size_t cursor = 0;
  bool replay = false;
};
ncclResult_t cocclBeginGraphBufferScope(cocclGraphBufferScope* scope, bool replay);
ncclResult_t cocclEndGraphBufferScope();

struct cocclBufferRmaInfo {
  ncclWindow_t window = nullptr;
  size_t bufferOffset = 0;
  bool singleSegment = false;
};

enum class cocclBufferRegistrationKind {
  Ordinary,
  Symmetric,
  Rma,
};

ncclResult_t cocclBufferCommInit(ncclComm_t comm);
ncclResult_t cocclBufferCommDestroy(ncclComm_t comm);

ncclResult_t cocclGetBuffer(ncclComm_t comm, size_t bytes,
                            cudaStream_t stream,
                            cocclBufferHandle* buffer);
ncclResult_t cocclGetBufferForComm(ncclComm_t ownerComm,
                                   ncclComm_t registeredComm, size_t bytes,
                                   cocclBufferRegistrationKind registration,
                                   cudaStream_t stream,
                                   cocclBufferHandle* buffer);
ncclResult_t cocclGetUnregisteredBuffer(ncclComm_t ownerComm, size_t bytes,
                                        cudaStream_t stream,
                                        cocclBufferHandle* buffer);
ncclResult_t cocclRegisterBufferForComm(cocclBufferHandle* buffer,
                                        ncclComm_t registeredComm,
                                        cocclBufferRegistrationKind registration);
bool cocclGetBufferRmaInfo(const cocclBufferHandle& buffer,
                           ncclComm_t registeredComm,
                           cocclBufferRmaInfo* info);
ncclResult_t cocclReleaseBuffer(cocclBufferHandle* buffer,
                                cudaStream_t stream);

#endif
