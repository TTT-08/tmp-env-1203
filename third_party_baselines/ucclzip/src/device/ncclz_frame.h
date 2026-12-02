#ifndef NCCLZ_FRAME_H_
#define NCCLZ_FRAME_H_

#include <stdint.h>

// Self-describing NET frame. Mode 0 is byte-exact Raw; mode 1 uses ZigZag
// FixedLen bitplanes for post-quantization 32-bit symbols.
struct alignas(16) ncclzFrameHeader {
  uint32_t magic;
  uint32_t mode;
  uint32_t rawBytes;
  uint32_t payloadBytes;
  uint32_t invalid;
  uint32_t reserved[27];
};
static_assert(sizeof(ncclzFrameHeader) == NCCLZ_HEADER_BYTES, "NCCLZ frame header size");
static constexpr uint32_t NCCLZ_FRAME_MAGIC = 0x4e5a4631u;

static __device__ __forceinline__ void ncclzEncodeRawFrame(
    char* stage, const char* raw, uint32_t rawBytes, int tid, int nworkers) {
  if (tid == 0) {
    ncclzFrameHeader* h = reinterpret_cast<ncclzFrameHeader*>(stage);
    h->magic = NCCLZ_FRAME_MAGIC;
    h->mode = 0;
    h->rawBytes = rawBytes;
    h->payloadBytes = rawBytes;
    h->invalid = 0;
  }
  char* payload = stage + NCCLZ_HEADER_BYTES;
  if (raw == payload) return;
  if (((uintptr_t)payload | (uintptr_t)raw) % alignof(uint4) == 0) {
    uint32_t vectors = rawBytes / sizeof(uint4);
    uint4* dst = reinterpret_cast<uint4*>(payload);
    const uint4* src = reinterpret_cast<const uint4*>(raw);
    for (uint32_t i = tid; i < vectors; i += nworkers) dst[i] = src[i];
    for (uint32_t i = vectors * sizeof(uint4) + tid; i < rawBytes; i += nworkers)
      payload[i] = raw[i];
  } else {
    for (uint32_t i = tid; i < rawBytes; i += nworkers) payload[i] = raw[i];
  }
}

static __device__ __forceinline__ uint32_t ncclzZigZag(uint32_t bits) {
  return (bits << 1) ^ uint32_t(-int32_t(int32_t(bits) < 0));
}

static __device__ __forceinline__ uint32_t ncclzUnZigZag(uint32_t bits) {
  return (bits >> 1) ^ uint32_t(-int32_t(bits & 1));
}

static __device__ __forceinline__ void ncclzEncodeFixedLenFrame(
    char* stage, const char* raw, uint32_t rawBytes, uint32_t width,
    int tid, int nworkers) {
  uint32_t count = rawBytes / sizeof(uint32_t);
  uint32_t groups = (count + 31) / 32;
  if (tid == 0) {
    ncclzFrameHeader* h = reinterpret_cast<ncclzFrameHeader*>(stage);
    h->magic = NCCLZ_FRAME_MAGIC;
    h->mode = 1;
    h->rawBytes = rawBytes;
    h->payloadBytes = groups * width * sizeof(uint32_t);
    h->invalid = 0;
    h->reserved[0] = width;
  }
  const uint32_t* words = reinterpret_cast<const uint32_t*>(raw);
  uint32_t* payload = reinterpret_cast<uint32_t*>(stage + NCCLZ_HEADER_BYTES);
  int lane = tid & 31;
  for (uint32_t group = tid / 32; group < groups; group += nworkers / 32) {
    uint32_t index = group * 32 + lane;
    uint32_t value = index < count ? ncclzZigZag(words[index]) : 0;
    for (uint32_t bit = 0; bit < width; ++bit) {
      uint32_t plane = __ballot_sync(0xffffffff, (value >> bit) & 1);
      if (lane == 0) payload[group * width + bit] = plane;
    }
  }
}

static __device__ __forceinline__ bool ncclzDecodeFrame(
    const char* stage, uint32_t frameBytes, char* raw, uint32_t rawBytes,
    int tid, int nworkers) {
  const volatile ncclzFrameHeader* h = reinterpret_cast<const volatile ncclzFrameHeader*>(stage);
  bool valid = h->magic == NCCLZ_FRAME_MAGIC && h->rawBytes == rawBytes && h->invalid == 0 &&
               ((h->mode == 0 && h->payloadBytes == rawBytes &&
                 frameBytes == rawBytes + NCCLZ_HEADER_BYTES) ||
                (h->mode == 1 && rawBytes > 0 && rawBytes % sizeof(uint32_t) == 0 &&
                 h->reserved[0] >= 1 && h->reserved[0] <= 32 &&
                 h->payloadBytes == ((rawBytes / sizeof(uint32_t) + 31) / 32) *
                                    h->reserved[0] * sizeof(uint32_t) &&
                 frameBytes == NCCLZ_HEADER_BYTES + h->payloadBytes));
  if (!valid) return false;
  if (h->mode == 1) {
    uint32_t width = h->reserved[0];
    uint32_t count = rawBytes / sizeof(uint32_t);
    const volatile uint32_t* payload = reinterpret_cast<const volatile uint32_t*>(
        stage + NCCLZ_HEADER_BYTES);
    int lane = tid & 31;
    for (uint32_t group = tid / 32; group < (count + 31) / 32; group += nworkers / 32) {
      uint32_t encoded = 0;
      for (uint32_t bit = 0; bit < width; ++bit) {
        uint32_t plane = lane == 0 ? payload[group * width + bit] : 0;
        plane = __shfl_sync(0xffffffff, plane, 0);
        encoded |= ((plane >> lane) & 1) << bit;
      }
      uint32_t index = group * 32 + lane;
      if (index < count) {
        uint32_t value = ncclzUnZigZag(encoded);
        if ((uintptr_t)raw % alignof(uint32_t) == 0)
          reinterpret_cast<uint32_t*>(raw)[index] = value;
        else
          for (uint32_t b = 0; b < sizeof(uint32_t); ++b)
            raw[index * sizeof(uint32_t) + b] = char(value >> (8 * b));
      }
    }
    return true;
  }
  const volatile char* payload = stage + NCCLZ_HEADER_BYTES;
  if (raw == stage + NCCLZ_HEADER_BYTES) return true;
  if (((uintptr_t)payload | (uintptr_t)raw) % alignof(uint4) == 0) {
    uint32_t vectors = rawBytes / sizeof(uint4);
    uint4* dst = reinterpret_cast<uint4*>(raw);
    const volatile uint4* src = reinterpret_cast<const volatile uint4*>(payload);
    for (uint32_t i = tid; i < vectors; i += nworkers) {
      uint4 value = {src[i].x, src[i].y, src[i].z, src[i].w};
      dst[i] = value;
    }
    for (uint32_t i = vectors * sizeof(uint4) + tid; i < rawBytes; i += nworkers)
      raw[i] = payload[i];
  } else {
    for (uint32_t i = tid; i < rawBytes; i += nworkers) raw[i] = payload[i];
  }
  return true;
}

#endif
