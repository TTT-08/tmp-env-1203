#ifndef UZIP_WARP_FRAME_H_
#define UZIP_WARP_FRAME_H_

#include <stdint.h>

// P2P send/recv can execute many peer groups in one NCCL CTA. Each group uses
// only its first warp's existing dynamic-shared scratch. A warp owns one local
// ANS block; fixed-size blocks are followed by an uncompressed BF16 tail.
namespace uzip { namespace p2p {
static constexpr uint32_t kMagic = 0x555a5731u;
static constexpr uint32_t kBlockCount = 4096;
static constexpr uint32_t kRawBlockBytes = kBlockCount * sizeof(uint16_t);
static constexpr uint32_t kLanes = WARP_SIZE;
static constexpr uint32_t kMaxLanes = 256;

struct alignas(16) Frame {
  uint32_t magic, mode, count, payloadBytes;
  uint32_t probBits, lanes, words, invalid;
  uint16_t freq[256];
  uint32_t states[kLanes];
  uint16_t wordCounts[kLanes];
  uint16_t wordOffsets[kLanes];
};
static_assert(sizeof(Frame) == 800, "P2P warp ANS metadata must stay compact");

// Only the first block of a P2P work carries the local frequency table.
// Subsequent blocks use the table retained by that work's receive warp.
struct alignas(16) CompactFrame {
  uint32_t magic, mode, count, payloadBytes;
  uint32_t probBits, lanes, words, invalid;
  uint32_t states[kLanes];
  uint16_t wordCounts[kLanes];
  uint16_t wordOffsets[kLanes];
};
static_assert(sizeof(CompactFrame) == 288, "P2P cached-table metadata size");

struct FramePrefix {
  uint32_t magic, mode, count, payloadBytes;
  uint32_t probBits, lanes, words, invalid;
};
static_assert(sizeof(FramePrefix) == 32, "P2P frame prefix size");

struct Workspace {
  uint32_t histogram[256];
  uint32_t freq[256];
  uint32_t cdf[256];
  uint32_t reciprocal[256];
  uint32_t result;
  uint32_t error;
  uint32_t cacheValid;
  uint32_t reuseCount;
};
static_assert(sizeof(Workspace) <= ncclShmemScratchWarpSize(800),
              "P2P codec must fit one existing NCCL warp scratch region");

// The receive warp does not need its histogram after constructing the CDF.
// Reuse those bytes for an exact coarse symbol index: each entry gives the
// symbol at the start of an eight-state interval, followed by at most seven
// short CDF advances for an arbitrary rANS slot.
static __device__ __forceinline__ uint8_t* symbolIndex(Workspace* ws) {
  return reinterpret_cast<uint8_t*>(ws->histogram);
}

static __device__ __forceinline__ uint32_t advance(uint32_t state, uint32_t pdf,
                                                    uint32_t cdf, uint32_t recip,
                                                    uint16_t* words,
                                                    uint32_t* written) {
  if (uint64_t(state) >= (uint64_t(pdf) << 20)) {
    if (words) words[*written] = uint16_t(state);
    ++*written;
    state >>= 16;
  }
  uint32_t q, rem;
  if (pdf == 1) {
    q = state;
    rem = 0;
  } else {
    q = __umulhi(state, recip);
    rem = state - q * pdf;
    if (rem >= pdf) { ++q; rem -= pdf; }
  }
  return q * kProbTotal + rem + cdf;
}

static __device__ uint32_t encodeBlock(char* stage, const uint16_t* input,
                                       int tid, int nworkers, int nthreads,
                                       int group, Workspace* ws,
                                       uint32_t lanes) {
  bool reuseTable = ws->cacheValid != 0;
  if (!reuseTable) {
    for (int s = tid; s < 256; s += nworkers) ws->histogram[s] = 0;
    sync(group, nworkers, nthreads);
    for (int i = tid; i < int(kBlockCount); i += nworkers)
      atomicAdd(&ws->histogram[(input[i] >> 7) & 255u], 1u);
    sync(group, nworkers, nthreads);
  }

  Frame* frame = reinterpret_cast<Frame*>(stage + NCCLZ_HEADER_BYTES);
  FramePrefix* prefix = reinterpret_cast<FramePrefix*>(frame);
  char* fields = reinterpret_cast<char*>(frame) + sizeof(FramePrefix) +
                 (reuseTable ? 0 : sizeof(frame->freq));
  uint32_t* states = reinterpret_cast<uint32_t*>(fields);
  uint16_t* wordCounts = reinterpret_cast<uint16_t*>(states + lanes);
  uint16_t* wordOffsets = wordCounts + lanes;
  uint32_t metadataBytes = sizeof(FramePrefix) +
                           (reuseTable ? 0 : sizeof(frame->freq)) + 8*lanes;
  if (tid == 0) {
    if (!reuseTable) {
      uint32_t sum = 0;
      for (int s = 0; s < 256; ++s) {
        ws->freq[s] = 1u +
                      (ws->histogram[s] * (kProbTotal - 256u)) / kBlockCount;
        sum += ws->freq[s];
      }
      ws->freq[0] += kProbTotal - sum;
      uint32_t prefix = 0;
      for (int s = 0; s < 256; ++s) {
        ws->cdf[s] = prefix;
        prefix += ws->freq[s];
      }
    } else {
      ++ws->reuseCount;
    }
    if (!reuseTable)
      for (int s = 0; s < 256; ++s) frame->freq[s] = uint16_t(ws->freq[s]);
    prefix->magic = kMagic;
    // Modes 1/2 preserve the frozen 32-lane line format. Modes 3/4 carry
    // variable-length lane metadata, with/without a frequency table.
    prefix->mode = lanes == kLanes ? (reuseTable ? 2 : 1) :
                   (reuseTable ? 4 : 3);
    prefix->count = kBlockCount;
    prefix->probBits = kProbBits;
    prefix->lanes = lanes;
    prefix->invalid = 0;
  }
  sync(group, nworkers, nthreads);
  if (!reuseTable) {
    for (int s = tid; s < 256; s += nworkers) {
      uint32_t pdf = ws->freq[s];
      ws->reciprocal[s] = pdf == 1 ? 0u : uint32_t((uint64_t(1) << 32) / pdf);
    }
    sync(group, nworkers, nthreads);
  }

  uint8_t* low = reinterpret_cast<uint8_t*>(frame) + metadataBytes;
  if (tid < int(lanes)) {
    uint32_t state = kStateMin, written = 0;
    for (int round = int(kBlockCount / lanes) - 1; round >= 0; --round) {
      uint32_t i = round * lanes + tid;
      uint16_t value = input[i];
      uint32_t symbol = (value >> 7) & 255u;
      low[i] = uint8_t((value & 127u) | ((value >> 8) & 128u));
      state = advance(state, ws->freq[symbol], ws->cdf[symbol],
                      ws->reciprocal[symbol], nullptr, &written);
    }
    states[tid] = state;
    wordCounts[tid] = uint16_t(written);
  }
  sync(group, nworkers, nthreads);
  if (tid == 0) {
    uint32_t prefix = 0;
    for (int lane = 0; lane < int(lanes); ++lane) {
      wordOffsets[lane] = uint16_t(prefix);
      prefix += wordCounts[lane];
    }
    FramePrefix* header = reinterpret_cast<FramePrefix*>(frame);
    header->words = prefix;
    header->payloadBytes = kBlockCount + prefix * sizeof(uint16_t);
    uint32_t innerBytes = metadataBytes + header->payloadBytes;
    ws->result = uint64_t(innerBytes) * 1000u <
                         uint64_t(kRawBlockBytes) * 950u ? innerBytes : 0u;
  }
  sync(group, nworkers, nthreads);
  if (!ws->result) {
    if (tid == 0) ws->cacheValid = 0;
    sync(group, nworkers, nthreads);
    return 0;
  }

  uint16_t* words = reinterpret_cast<uint16_t*>(low + kBlockCount);
  if (tid < int(lanes)) {
    uint32_t state = kStateMin, written = 0;
    uint16_t* laneWords = words + wordOffsets[tid];
    for (int round = int(kBlockCount / lanes) - 1; round >= 0; --round) {
      uint32_t i = round * lanes + tid;
      uint32_t symbol = (input[i] >> 7) & 255u;
      state = advance(state, ws->freq[symbol], ws->cdf[symbol],
                      ws->reciprocal[symbol], laneWords, &written);
    }
    if (written != wordCounts[tid] || state != states[tid])
      atomicOr(&ws->error, 1u);
  }
  sync(group, nworkers, nthreads);
  if (tid == 0) ws->cacheValid = ws->error == 0;
  sync(group, nworkers, nthreads);
  return ws->error ? 0u : ws->result;
}

static __device__ uint32_t encode(char* stage, const uint16_t* input,
                                  uint32_t count, int tid, int nworkers,
                                  int nthreads, int group, Workspace* ws,
                                  uint32_t laneLimit = kLanes) {
  uint32_t blocks = count / kBlockCount;
  if (!blocks) return 0;
  uint32_t lanes = kLanes;
  while (lanes < laneLimit && lanes*2 <= uint32_t(nworkers) &&
         lanes*2 <= kMaxLanes) lanes *= 2;
  uint32_t encoded = 0;
  for (uint32_t block = 0; block < blocks; ++block) {
    if (tid == 0) ws->error = 0;
    sync(group, nworkers, nthreads);
    uint32_t bytes = encodeBlock(stage + encoded, input + block*kBlockCount,
                                 tid, nworkers, nthreads, group, ws, lanes);
    if (!bytes) return 0;
    if (block + 1 != blocks) {
      uint32_t padded = (bytes + 15u) & ~15u;
      for (uint32_t i = bytes + tid; i < padded; i += nworkers)
        stage[NCCLZ_HEADER_BYTES + encoded + i] = 0;
      sync(group, nworkers, nthreads);
      encoded += padded;
    } else {
      encoded += bytes;
    }
  }
  uint32_t tailBytes = (count - blocks*kBlockCount) * sizeof(uint16_t);
  const uint8_t* rawTail = reinterpret_cast<const uint8_t*>(input + blocks*kBlockCount);
  uint8_t* outTail = reinterpret_cast<uint8_t*>(stage + NCCLZ_HEADER_BYTES + encoded);
  for (uint32_t i = tid; i < tailBytes; i += nworkers) outTail[i] = rawTail[i];
  sync(group, nworkers, nthreads);
  encoded += tailBytes;
  bool useful = uint64_t(encoded) * 1000u <
                uint64_t(count) * sizeof(uint16_t) * 950u;
  if (!useful && tid == 0) ws->cacheValid = 0;
  sync(group, nworkers, nthreads);
  return useful ? encoded : 0u;
}

static __device__ bool decodeBlock(const volatile FramePrefix* frame, uint32_t innerBytes,
                                   uint16_t* output, int tid, int nworkers,
                                   int nthreads, int group, Workspace* ws) {
  bool fullTable = frame->mode == 1 || frame->mode == 3;
  uint32_t lanes = frame->lanes;
  bool validLanes = (lanes == 32 || lanes == 64 || lanes == 128 || lanes == 256) &&
                    ((frame->mode <= 2) == (lanes == 32));
  uint32_t safeLanes = validLanes ? lanes : kLanes;
  uint32_t metadataBytes = sizeof(FramePrefix) +
                           (fullTable ? 256*sizeof(uint16_t) : 0) + 8*safeLanes;
  const volatile Frame* full = reinterpret_cast<const volatile Frame*>(frame);
  const volatile uint8_t* fields =
      reinterpret_cast<const volatile uint8_t*>(frame) + sizeof(FramePrefix) +
      (fullTable ? 256*sizeof(uint16_t) : 0);
  const volatile uint32_t* states =
      reinterpret_cast<const volatile uint32_t*>(fields);
  const volatile uint16_t* wordCounts =
      reinterpret_cast<const volatile uint16_t*>(states + safeLanes);
  const volatile uint16_t* wordOffsets = wordCounts + safeLanes;
  if (tid == 0) {
    ws->error = innerBytes < metadataBytes || frame->magic != kMagic ||
                (frame->mode < 1 || frame->mode > 4) || !validLanes ||
                (!fullTable && !ws->cacheValid) || frame->count != kBlockCount ||
                frame->probBits != kProbBits ||
                frame->invalid || frame->payloadBytes != innerBytes-metadataBytes;
    if (fullTable) ws->cacheValid = 0;
  }
  sync(group, nworkers, nthreads);
  if (ws->error) return false;
  if (tid == 0) {
    if (fullTable) {
      uint32_t prefix = 0;
      for (int s = 0; s < 256; ++s) {
        uint32_t pdf = full->freq[s];
        if (!pdf || prefix + pdf > kProbTotal) { ws->error = 1; break; }
        ws->freq[s] = pdf;
        ws->cdf[s] = prefix;
        prefix += pdf;
      }
      if (prefix != kProbTotal) ws->error = 1;
      if (!ws->error) {
        uint8_t* index = symbolIndex(ws);
        uint32_t symbol = 0;
        for (uint32_t bucket = 0; bucket < kProbTotal/8; ++bucket) {
          uint32_t slot = bucket*8;
          while (symbol + 1 < 256 && ws->cdf[symbol + 1] <= slot) ++symbol;
          index[bucket] = uint8_t(symbol);
        }
      }
    }
    uint32_t wordPrefix = 0;
    for (int lane = 0; lane < int(lanes); ++lane) {
      if (wordOffsets[lane] != wordPrefix) ws->error = 1;
      wordPrefix += wordCounts[lane];
    }
    if (wordPrefix != frame->words ||
        frame->payloadBytes != kBlockCount + frame->words*sizeof(uint16_t))
      ws->error = 1;
  }
  sync(group, nworkers, nthreads);
  if (ws->error) return false;

  const volatile uint8_t* low =
      reinterpret_cast<const volatile uint8_t*>(frame) + metadataBytes;
  const volatile uint16_t* words =
      reinterpret_cast<const volatile uint16_t*>(low + kBlockCount);
  for (uint32_t lane = tid; lane < lanes; lane += nworkers) {
    uint32_t offset = wordOffsets[lane];
    uint32_t left = wordCounts[lane];
    uint32_t state = states[lane];
    bool valid = state >= kStateMin;
    for (uint32_t i = lane; valid && i < kBlockCount; i += lanes) {
      uint32_t slot = state & (kProbTotal - 1);
      uint32_t symbol = symbolIndex(ws)[slot >> 3];
      while (symbol + 1 < 256 && ws->cdf[symbol + 1] <= slot) ++symbol;
      uint32_t pdf = ws->freq[symbol];
      if (slot >= ws->cdf[symbol] + pdf) { valid = false; break; }
      state = pdf * (state >> kProbBits) + slot - ws->cdf[symbol];
      if (state < kStateMin) {
        if (!left) { valid = false; break; }
        state = (state << 16) | words[offset + --left];
      }
      uint8_t rest = low[i];
      output[i] = uint16_t((symbol << 7) | (rest & 127u) | ((rest & 128u) << 8));
    }
    if (!valid || left || state != kStateMin) atomicOr(&ws->error, 1u);
  }
  sync(group, nworkers, nthreads);
  if (tid == 0) ws->cacheValid = ws->error == 0;
  sync(group, nworkers, nthreads);
  return ws->error == 0;
}

static __device__ bool decode(const char* stage, uint32_t frameBytes,
                              uint16_t* output, uint32_t expectedCount,
                              int tid, int nworkers, int nthreads, int group,
                              Workspace* ws) {
  const volatile ncclzFrameHeader* outer =
      reinterpret_cast<const volatile ncclzFrameHeader*>(stage);
  if (tid == 0) {
    uint32_t expectedBlocks = expectedCount / kBlockCount;
    uint32_t expectedTail = (expectedCount % kBlockCount)*sizeof(uint16_t);
    ws->error = frameBytes < NCCLZ_HEADER_BYTES+sizeof(Frame) ||
                outer->magic != NCCLZ_FRAME_MAGIC || outer->mode != 4 ||
                outer->invalid || outer->rawBytes != expectedCount*sizeof(uint16_t) ||
                outer->payloadBytes != frameBytes-NCCLZ_HEADER_BYTES ||
                outer->reserved[0] != expectedBlocks ||
                outer->reserved[1] != expectedTail || !expectedBlocks;
  }
  sync(group, nworkers, nthreads);
  if (ws->error) return false;
  uint32_t blocks = outer->reserved[0];
  uint32_t payloadBytes = outer->payloadBytes;
  uint32_t offset = 0;
  const char* payload = stage + NCCLZ_HEADER_BYTES;
  for (uint32_t block = 0; block < blocks; ++block) {
    if (tid == 0)
      ws->error = offset > payloadBytes ||
                  payloadBytes-offset < sizeof(FramePrefix);
    sync(group, nworkers, nthreads);
    if (ws->error) return false;
    const volatile FramePrefix* frame =
        reinterpret_cast<const volatile FramePrefix*>(payload + offset);
    uint32_t lanes = frame->lanes;
    bool validLanes = (lanes == 32 || lanes == 64 || lanes == 128 || lanes == 256) &&
                      ((frame->mode <= 2) == (lanes == 32));
    uint32_t safeLanes = validLanes ? lanes : kLanes;
    uint32_t metadataBytes = sizeof(FramePrefix) +
        ((frame->mode == 1 || frame->mode == 3) ? 256*sizeof(uint16_t) : 0) +
        8*safeLanes;
    if (tid == 0)
      ws->error = !validLanes || frame->mode < 1 || frame->mode > 4 ||
                  offset > payloadBytes || payloadBytes-offset < metadataBytes ||
                  frame->payloadBytes > payloadBytes-offset-metadataBytes;
    sync(group, nworkers, nthreads);
    if (ws->error) return false;
    uint32_t bytes = metadataBytes + frame->payloadBytes;
    if (!decodeBlock(frame, bytes, output + block*kBlockCount,
                     tid, nworkers, nthreads, group, ws)) return false;
    offset += block+1 == blocks ? bytes : ((bytes+15u)&~15u);
  }
  uint32_t tailBytes = (expectedCount-blocks*kBlockCount)*sizeof(uint16_t);
  if (tid == 0) ws->error = offset > payloadBytes || payloadBytes-offset != tailBytes;
  sync(group, nworkers, nthreads);
  if (ws->error) return false;
  const volatile uint8_t* rawTail =
      reinterpret_cast<const volatile uint8_t*>(payload + offset);
  uint8_t* outTail = reinterpret_cast<uint8_t*>(output + blocks*kBlockCount);
  for (uint32_t i = tid; i < tailBytes; i += nworkers) outTail[i] = rawTail[i];
  sync(group, nworkers, nthreads);
  return true;
}
}} // namespace uzip::p2p

#endif
