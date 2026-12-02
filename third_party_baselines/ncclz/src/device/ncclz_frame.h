#ifndef NCCLZ_FRAME_H_
#define NCCLZ_FRAME_H_

#include <stdint.h>

// Self-describing NET frame. Mode 0 is byte-exact Raw; mode 1 uses ZigZag
// FixedLen bitplanes for post-quantization 32-bit symbols; mode 2 preserves
// the sampled dominant-byte prototype; mode 3 is sampled 256-symbol canonical
// Huffman with its own self-describing book and byte-accurate block offsets;
// mode 4 uses the same book and 512-byte superblocks with 32 substreams.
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
  // The Simple primitive may produce Raw bytes directly in the NET frame.
  // In that case only the header needs to be committed before FIFO publish.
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

static __device__ __forceinline__ const char* ncclzRawFramePayload(
    const char* stage, uint32_t frameBytes, uint32_t rawBytes) {
  const volatile ncclzFrameHeader* h =
      reinterpret_cast<const volatile ncclzFrameHeader*>(stage);
  if (h->magic != NCCLZ_FRAME_MAGIC || h->mode != 0 ||
      h->rawBytes != rawBytes || h->payloadBytes != rawBytes || h->invalid != 0 ||
      frameBytes != rawBytes + NCCLZ_HEADER_BYTES) return nullptr;
  return stage + NCCLZ_HEADER_BYTES;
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

// Sampled dominant-byte Huffman context: the most frequent byte -> 0 (one
// bit), every other byte b -> 1 followed by b (nine bits), LSB first. The
// 256-bin sample chooses the one-bit symbol. Each 32-byte block transposes
// the prefix bits into a bitmap followed by the dense eight-bit suffixes so
// its 32 symbols can be decoded by a warp in parallel. A general canonical
// codebook is still needed for the full paper mechanism.
static __device__ __forceinline__ void ncclzHuffmanBlockSizes(
    char* stage, const char* raw, uint32_t rawBytes, uint8_t frequent,
    int tid, int nworkers) {
  const uint32_t blocks = (rawBytes + 31) / 32;
  uint32_t* offsets = reinterpret_cast<uint32_t*>(stage + NCCLZ_HEADER_BYTES);
  const int lane = tid & 31;
  for (uint32_t block = tid / 32; block < blocks; block += nworkers / 32) {
    uint32_t index = block * 32 + lane;
    bool literal = index < rawBytes && uint8_t(raw[index]) != frequent;
    uint32_t mask = __ballot_sync(0xffffffff, literal);
    if (lane == 0) offsets[block] =
        ((sizeof(uint32_t) + __popc(mask) + 3) / 4) * sizeof(uint32_t);
  }
}

static __device__ __forceinline__ void ncclzHuffmanLocalPrefix(
    char* stage, uint32_t rawBytes, uint32_t* tileTotals,
    int tid, int nworkers) {
  const uint32_t blocks = (rawBytes + 31) / 32;
  uint32_t* offsets = reinterpret_cast<uint32_t*>(stage + NCCLZ_HEADER_BYTES);
  const uint32_t tiles = (blocks + 255) / 256;
  for (uint32_t tile = tid; tile < tiles; tile += nworkers) {
    uint32_t position = 0;
    uint32_t begin = tile * 256;
    uint32_t end = min(begin + 256, blocks);
    for (uint32_t block = begin; block < end; ++block) {
      uint32_t bytes = offsets[block];
      offsets[block] = position;
      position += bytes;
    }
    tileTotals[tile] = position;
  }
}

static __device__ __forceinline__ void ncclzHuffmanTilePrefixAndHeader(
    char* stage, uint32_t rawBytes, uint8_t frequent, uint32_t* tileTotals) {
  const uint32_t blocks = (rawBytes + 31) / 32;
  const uint32_t tiles = (blocks + 255) / 256;
  uint32_t position = 0;
  for (uint32_t tile = 0; tile < tiles; ++tile) {
    uint32_t bytes = tileTotals[tile];
    tileTotals[tile] = position;
    position += bytes;
  }
  tileTotals[tiles] = position;
  uint32_t* offsets = reinterpret_cast<uint32_t*>(stage + NCCLZ_HEADER_BYTES);
  offsets[blocks] = position;
  uint32_t tableBytes = (blocks + 1) * sizeof(uint32_t);
  uint32_t payloadBytes = tableBytes + position;
  ncclzFrameHeader* h = reinterpret_cast<ncclzFrameHeader*>(stage);
  h->magic = NCCLZ_FRAME_MAGIC;
  h->rawBytes = rawBytes;
  h->invalid = 0;
  h->reserved[0] = blocks;
  h->reserved[1] = tableBytes;
  h->reserved[2] = 2; // Transposed dominant-byte prefix context.
  h->reserved[3] = frequent;
  // The staging payload capacity is rawBytes. Require a realized 10% gain.
  h->mode = uint64_t(payloadBytes) * 10 <= uint64_t(rawBytes) * 9 ? 2 : 0;
  h->payloadBytes = payloadBytes;
}

static __device__ __forceinline__ void ncclzHuffmanAddTileBases(
    char* stage, uint32_t rawBytes, const uint32_t* tileTotals,
    int tid, int nworkers) {
  const uint32_t blocks = (rawBytes + 31) / 32;
  const uint32_t tiles = (blocks + 255) / 256;
  uint32_t* offsets = reinterpret_cast<uint32_t*>(stage + NCCLZ_HEADER_BYTES);
  for (uint32_t tile = tid; tile < tiles; tile += nworkers) {
    uint32_t base = tileTotals[tile];
    uint32_t begin = tile * 256;
    uint32_t end = min(begin + 256, blocks);
    for (uint32_t block = begin; block < end; ++block)
      offsets[block] += base;
  }
}

static __device__ __forceinline__ void ncclzHuffmanPack(
    char* stage, const char* raw, uint32_t rawBytes,
    int tid, int nworkers) {
  const ncclzFrameHeader* h = reinterpret_cast<const ncclzFrameHeader*>(stage);
  if (h->mode != 2) return;
  const uint32_t blocks = h->reserved[0];
  const uint8_t frequent = uint8_t(h->reserved[3]);
  const uint32_t* offsets = reinterpret_cast<const uint32_t*>(stage + NCCLZ_HEADER_BYTES);
  uint8_t* payload = reinterpret_cast<uint8_t*>(
      stage + NCCLZ_HEADER_BYTES + h->reserved[1]);
  const int lane = tid & 31;
  for (uint32_t block = tid / 32; block < blocks; block += nworkers / 32) {
    uint32_t index = block * 32 + lane;
    uint32_t value = index < rawBytes ? uint8_t(raw[index]) : 0;
    bool literal = index < rawBytes && value != frequent;
    uint32_t mask = __ballot_sync(0xffffffff, literal);
    uint32_t begin = offsets[block];
    if (lane == 0)
      *reinterpret_cast<uint32_t*>(payload + begin) = mask;
    if (literal) {
      uint32_t rank = __popc(mask & ((1u << lane) - 1));
      payload[begin + sizeof(uint32_t) + rank] = uint8_t(value);
    }
    uint32_t used = sizeof(uint32_t) + __popc(mask);
    uint32_t padded = offsets[block + 1] - begin;
    if (uint32_t(lane) < padded - used)
      payload[begin + used + lane] = 0;
  }
}

#include "ncclz_canonical.h"
#include "ncclz_superblock.h"

static __device__ __forceinline__ bool ncclzDecodeFrame(
    const char* stage, uint32_t frameBytes, char* raw, uint32_t rawBytes,
    int tid, int nworkers) {
  const volatile ncclzFrameHeader* h = reinterpret_cast<const volatile ncclzFrameHeader*>(stage);
  if (h->mode == 3)
    return ncclzCanonicalDecode(stage, frameBytes, raw, rawBytes, tid, nworkers);
  if (h->mode == 4)
    return ncclzSuperDecode(stage, frameBytes, raw, rawBytes, tid, nworkers);
  bool valid = h->magic == NCCLZ_FRAME_MAGIC && h->rawBytes == rawBytes && h->invalid == 0 &&
               ((h->mode == 0 && h->payloadBytes == rawBytes &&
                 frameBytes == rawBytes + NCCLZ_HEADER_BYTES) ||
                (h->mode == 1 && rawBytes > 0 && rawBytes % sizeof(uint32_t) == 0 &&
                 h->reserved[0] >= 1 && h->reserved[0] <= 32 &&
                 h->payloadBytes == ((rawBytes / sizeof(uint32_t) + 31) / 32) *
                                    h->reserved[0] * sizeof(uint32_t) &&
                 frameBytes == NCCLZ_HEADER_BYTES + h->payloadBytes) ||
                (h->mode == 2 && rawBytes > 0 && h->reserved[2] == 2 &&
                 h->reserved[3] < 256 &&
                 h->reserved[0] == (rawBytes + 31) / 32 &&
                 h->reserved[1] == (h->reserved[0] + 1) * sizeof(uint32_t) &&
                 h->payloadBytes >= h->reserved[1] &&
                 h->payloadBytes <= rawBytes &&
                 frameBytes == NCCLZ_HEADER_BYTES + h->payloadBytes));
  if (!valid) return false;
  if (h->mode == 2) {
    const uint32_t blocks = h->reserved[0];
    const uint32_t tableBytes = h->reserved[1];
    const uint32_t encodedBytes = h->payloadBytes - tableBytes;
    const uint8_t frequent = uint8_t(h->reserved[3]);
    const volatile uint32_t* offsets = reinterpret_cast<const volatile uint32_t*>(
        stage + NCCLZ_HEADER_BYTES);
    const volatile uint8_t* payload = reinterpret_cast<const volatile uint8_t*>(
        stage + NCCLZ_HEADER_BYTES + tableBytes);
    bool okay = offsets[0] == 0 && offsets[blocks] == encodedBytes;
    for (uint32_t block = tid / 32; block < blocks; block += nworkers / 32) {
      uint32_t lane = tid & 31;
      uint32_t begin = offsets[block], end = offsets[block + 1];
      if (begin > end || end > encodedBytes || ((begin | end) & 3) ||
          end - begin < sizeof(uint32_t)) {
        okay = false;
        continue;
      }
      uint32_t count = min(uint32_t(32), rawBytes - block * 32);
      uint32_t mask = *reinterpret_cast<const volatile uint32_t*>(payload + begin);
      uint32_t validMask = count == 32 ? 0xffffffffu : ((1u << count) - 1);
      uint32_t literals = __popc(mask);
      uint32_t expected = ((sizeof(uint32_t) + literals + 3) / 4) * sizeof(uint32_t);
      if ((mask & ~validMask) || end - begin != expected) {
        okay = false;
        continue;
      }
      if (lane < count) {
        uint32_t value = frequent;
        if (mask & (1u << lane)) {
          uint32_t rank = __popc(mask & ((1u << lane) - 1));
          value = payload[begin + sizeof(uint32_t) + rank];
          if (value == frequent) okay = false;
        }
        raw[block * 32 + lane] = char(value);
      }
    }
    return okay;
  }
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
