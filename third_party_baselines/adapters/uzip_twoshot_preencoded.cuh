#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Standalone benchmark adapter around the fork's exact mode4 codec. One warp
// owns one fixed 128 KiB P2P slice; all temporary stream bytes live on-chip.
#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif
static constexpr uint32_t NCCLZ_HEADER_BYTES = 128;
static constexpr uint32_t NCCLZ_FRAME_MAGIC = 0x4e5a4631u;
struct alignas(16) ncclzFrameHeader {
  uint32_t magic, mode, rawBytes, payloadBytes, invalid, reserved[27];
};
static_assert(sizeof(ncclzFrameHeader) == NCCLZ_HEADER_BYTES);
static constexpr uint32_t ncclShmemScratchWarpSize(int) { return 8192; }
namespace uzip {
static constexpr uint32_t kProbBits = 12;
static constexpr uint32_t kProbTotal = 1u << kProbBits;
static constexpr uint32_t kStateMin = 1u << 16;
static __device__ __forceinline__ void sync(int, int nworkers, int nthreads) {
  if (nworkers == WARP_SIZE && nthreads == WARP_SIZE) __syncwarp();
}
}
#include "uzip-nccl-2.28.3/src/device/uzip_warp_frame.h"

namespace uzip_twoshot {
static constexpr uint32_t kMaxSliceBytes = 128u << 10;
static constexpr uint32_t kSharedBytes = kMaxSliceBytes + NCCLZ_HEADER_BYTES +
                                          sizeof(uzip::p2p::Workspace);

// status belongs to a Phase-1 contribution slot that is dead after reduction.
// Each block writes only failure bits, so a successful preflight leaves zero.
__global__ void preflight(const uint16_t* owner, uint32_t slices,
                          uint32_t sliceBytes, uint32_t* status) {
  uint32_t slice = blockIdx.x, lane = threadIdx.x;
  if (slice >= slices) return;
  extern __shared__ __align__(16) unsigned char shared[];
  char* frame = reinterpret_cast<char*>(shared);
  auto* ws = reinterpret_cast<uzip::p2p::Workspace*>(shared +
      kMaxSliceBytes + NCCLZ_HEADER_BYTES);
  if (lane == 0) { ws->cacheValid = 0; ws->reuseCount = 0; }
  __syncwarp();
  uint32_t payload = uzip::p2p::encode(frame,
      owner + (size_t(slice) * sliceBytes / sizeof(uint16_t)),
      sliceBytes / sizeof(uint16_t), lane, WARP_SIZE, WARP_SIZE, 0, ws);
  if (lane == 0 && (!payload || payload > sliceBytes - NCCLZ_HEADER_BYTES))
    atomicOr(status, 1u);
}

__global__ void commit(uint16_t* owner, uint32_t slices,
                       uint32_t sliceBytes, uint32_t* status) {
  uint32_t slice = blockIdx.x, lane = threadIdx.x;
  if (slice >= slices) return;
  extern __shared__ __align__(16) unsigned char shared[];
  char* frame = reinterpret_cast<char*>(shared);
  auto* ws = reinterpret_cast<uzip::p2p::Workspace*>(shared +
      kMaxSliceBytes + NCCLZ_HEADER_BYTES);
  if (lane == 0) { ws->cacheValid = 0; ws->reuseCount = 0; }
  __syncwarp();
  char* sliceRaw = reinterpret_cast<char*>(owner) + size_t(slice) * sliceBytes;
  uint32_t payload = uzip::p2p::encode(frame,
      reinterpret_cast<const uint16_t*>(sliceRaw),
      sliceBytes / sizeof(uint16_t), lane, WARP_SIZE, WARP_SIZE, 0, ws);
  bool fit = payload && payload <= sliceBytes - NCCLZ_HEADER_BYTES;
  if (lane == 0) {
    if (fit) {
      auto* h = reinterpret_cast<ncclzFrameHeader*>(frame);
      h->magic = NCCLZ_FRAME_MAGIC;
      h->mode = 4;
      h->rawBytes = sliceBytes;
      h->payloadBytes = payload;
      h->invalid = 0;
      h->reserved[0] = sliceBytes / uzip::p2p::kRawBlockBytes;
      h->reserved[1] = 0;
    } else atomicOr(status, 2u);
  }
  __syncwarp();
  if (fit)
    for (uint32_t i = lane; i < NCCLZ_HEADER_BYTES + payload; i += WARP_SIZE)
      sliceRaw[i] = frame[i];
}

__global__ void restore(uint16_t* owner, uint32_t slices,
                        uint32_t sliceBytes, uint32_t* status) {
  uint32_t slice = blockIdx.x, lane = threadIdx.x;
  if (slice >= slices) return;
  extern __shared__ __align__(16) unsigned char shared[];
  char* frame = reinterpret_cast<char*>(shared);
  auto* ws = reinterpret_cast<uzip::p2p::Workspace*>(shared +
      kMaxSliceBytes + NCCLZ_HEADER_BYTES);
  const char* sliceRaw = reinterpret_cast<const char*>(owner) +
                         size_t(slice) * sliceBytes;
  const ncclzFrameHeader* h = reinterpret_cast<const ncclzFrameHeader*>(sliceRaw);
  uint32_t payload = h->payloadBytes;
  bool valid = h->magic == NCCLZ_FRAME_MAGIC && h->mode == 4 &&
               h->rawBytes == sliceBytes && h->invalid == 0 &&
               payload <= sliceBytes - NCCLZ_HEADER_BYTES;
  if (!valid) {
    if (lane == 0) atomicOr(status, 4u);
    return;
  }
  for (uint32_t i = lane; i < NCCLZ_HEADER_BYTES + payload; i += WARP_SIZE)
    frame[i] = sliceRaw[i];
  if (lane == 0) ws->cacheValid = 0;
  __syncwarp();
  bool decoded = uzip::p2p::decode(frame, NCCLZ_HEADER_BYTES + payload,
      owner + size_t(slice) * sliceBytes / sizeof(uint16_t),
      sliceBytes / sizeof(uint16_t), lane, WARP_SIZE, WARP_SIZE, 0, ws);
  if (!decoded && lane == 0) atomicOr(status, 8u);
}
}
