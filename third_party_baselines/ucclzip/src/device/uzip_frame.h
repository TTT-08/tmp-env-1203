#ifndef UZIP_FRAME_H_
#define UZIP_FRAME_H_

#include <stdint.h>

// Local-table BF16 rANS codec executed by NCCL's persistent channel CTA.
// The existing NCCL Simple per-warp dynamic shared region supplies scratch;
// no additional device allocation or global intermediate stream is used.
namespace uzip {
static constexpr uint32_t kMagic = 0x555a4631u;
static constexpr uint32_t kProbBits = 12;
static constexpr uint32_t kProbTotal = 1u << kProbBits;
static constexpr uint32_t kStateMin = 1u << 16;
static constexpr uint32_t kMaxLanes = 256;
static constexpr uint32_t kMaxCount = 32768;
static constexpr uint32_t kSampleCount = 4096;
static constexpr uint32_t kMaxSegments = 1024;

struct alignas(128) Frame {
  uint32_t magic, mode, count, payloadBytes;
  uint32_t probBits, lanes, words, invalid;
  uint16_t freq[256];
  uint32_t states[kMaxLanes];
  uint16_t wordCounts[kMaxLanes];
  uint32_t wordOffsets[kMaxLanes];
};
static_assert(sizeof(Frame) == 3200, "Uzip frame metadata size");

struct Workspace {
  uint32_t histogram[256];
  uint32_t freq[256];
  uint32_t cdf[256];
  uint32_t reciprocal[256];
  uint32_t wordCounts[kMaxLanes];
  uint8_t lookup[kProbTotal];
  uint16_t scratch[kMaxCount + kMaxLanes];
  uint32_t result;
  uint32_t error;
};
static_assert(sizeof(Workspace) <= ncclShmemDynamicSize(800),
              "Uzip workspace must fit the existing sm80 NCCL shared scratch");

static __device__ __forceinline__ void sync(int group, int nworkers, int nthreads) {
  if (nworkers == WARP_SIZE) __syncwarp();
  else barrier_sync(15 - group - (nworkers != nthreads ? 1 : 0), nworkers);
}

static __device__ void loadEncodeTable(Workspace* ws,
                                       const ncclUzipTableCache* cache,
                                       int tid, int nworkers, int nthreads,
                                       int group) {
  for (int s = tid; s < 256; s += nworkers) {
    ws->freq[s] = cache->sendFreq[s];
    ws->cdf[s] = cache->sendCdf[s];
    ws->reciprocal[s] = cache->sendReciprocal[s];
  }
  sync(group, nworkers, nthreads);
}

static __device__ void saveEncodeTable(const Workspace* ws,
                                       ncclUzipTableCache* cache,
                                       int tid, int nworkers, int nthreads,
                                       int group) {
  for (int s = tid; s < 256; s += nworkers) {
    cache->sendFreq[s] = uint16_t(ws->freq[s]);
    cache->sendCdf[s] = ws->cdf[s];
    cache->sendReciprocal[s] = ws->reciprocal[s];
  }
  sync(group, nworkers, nthreads);
  if (tid == 0) cache->sendValid = 1;
  sync(group, nworkers, nthreads);
}

static __device__ void loadDecodeTable(Workspace* ws,
                                       const ncclUzipTableCache* cache,
                                       int tid, int nworkers, int nthreads,
                                       int group) {
  for (int s = tid; s < 256; s += nworkers) {
    ws->freq[s] = cache->recvFreq[s];
    ws->cdf[s] = cache->recvCdf[s];
  }
  for (int i = tid; i < int(kProbTotal); i += nworkers)
    ws->lookup[i] = cache->recvLookup[i];
  sync(group, nworkers, nthreads);
}

static __device__ void saveDecodeTable(const Workspace* ws,
                                       ncclUzipTableCache* cache,
                                       int tid, int nworkers, int nthreads,
                                       int group) {
  for (int s = tid; s < 256; s += nworkers) {
    cache->recvFreq[s] = uint16_t(ws->freq[s]);
    cache->recvCdf[s] = ws->cdf[s];
  }
  for (int i = tid; i < int(kProbTotal); i += nworkers)
    cache->recvLookup[i] = ws->lookup[i];
  sync(group, nworkers, nthreads);
  if (tid == 0) cache->recvValid = 1;
  sync(group, nworkers, nthreads);
}

static __device__ uint32_t encode(char* stage, const uint16_t* input, uint32_t count,
                                  int tid, int nworkers, int nthreads, int group,
                                  Workspace* ws, bool reuseTable = false) {
  uint32_t lanes = nworkers < int(kMaxLanes) ? nworkers : kMaxLanes;
  uint32_t rounds = (count + lanes - 1) / lanes;
  uint32_t sample = count < kSampleCount ? count : kSampleCount;
  if (!reuseTable) {
    for (uint32_t i = tid; i < 256; i += nworkers) ws->histogram[i] = 0;
    sync(group, nworkers, nthreads);
    for (uint32_t i = tid; i < sample; i += nworkers)
      atomicAdd(&ws->histogram[(input[i] >> 7) & 255u], 1u);
    sync(group, nworkers, nthreads);
  }

  Frame* frame = reinterpret_cast<Frame*>(stage + NCCLZ_HEADER_BYTES);
  if (tid == 0) {
    if (!reuseTable) {
      uint32_t sum = 0;
      for (int s = 0; s < 256; ++s) {
        ws->freq[s] = 1u + (ws->histogram[s] * (kProbTotal - 256u)) / sample;
        sum += ws->freq[s];
      }
      ws->freq[0] += kProbTotal - sum;
      uint32_t prefix = 0;
      for (int s = 0; s < 256; ++s) {
        ws->cdf[s] = prefix;
        prefix += ws->freq[s];
      }
    }
    for (int s = 0; s < 256; ++s)
      frame->freq[s] = uint16_t(ws->freq[s]);
    frame->magic = kMagic;
    frame->mode = 2;  // Materialization in progress.
    frame->count = count;
    frame->probBits = kProbBits;
    frame->lanes = lanes;
    frame->invalid = 0;
  }
  sync(group, nworkers, nthreads);
  if (!reuseTable) {
    for (uint32_t s = tid; s < 256; s += nworkers) {
      uint32_t pdf = ws->freq[s];
      ws->reciprocal[s] = pdf == 1 ? 0u : uint32_t((uint64_t(1) << 32) / pdf);
    }
    sync(group, nworkers, nthreads);
  }

  uint8_t* payload = reinterpret_cast<uint8_t*>(frame + 1);
  uint32_t lowBytes = (count + 15u) & ~15u;
  if (tid < int(lanes)) {
    uint16_t* words = ws->scratch + tid * rounds;
    uint32_t state = kStateMin;
    uint32_t written = 0;
    for (int round = int(rounds) - 1; round >= 0; --round) {
      uint32_t i = uint32_t(round) * lanes + tid;
      if (i >= count) continue;
      uint16_t value = input[i];
      uint32_t symbol = (value >> 7) & 255u;
      payload[i] = uint8_t((value & 127u) | ((value >> 8) & 128u));
      uint32_t pdf = ws->freq[symbol];
      if (uint64_t(state) >= (uint64_t(pdf) << 20)) {
        words[written++] = uint16_t(state);
        state >>= 16;
      }
      // Exact quotient/remainder with one high multiply and at most one
      // correction. The symbol table is fixed for the local block, so avoid
      // a dynamic integer divide for every input BF16 value.
      uint32_t quotient, remainder;
      if (pdf == 1) {
        quotient = state;
        remainder = 0;
      } else {
        quotient = __umulhi(state, ws->reciprocal[symbol]);
        remainder = state - quotient * pdf;
        if (remainder >= pdf) {
          quotient++;
          remainder -= pdf;
        }
      }
      state = quotient * kProbTotal + remainder + ws->cdf[symbol];
    }
    frame->states[tid] = state;
    ws->wordCounts[tid] = written;
    frame->wordCounts[tid] = uint16_t(written);
  }
  sync(group, nworkers, nthreads);

  if (tid == 0) {
    uint32_t prefix = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      frame->wordOffsets[lane] = prefix;
      prefix += ws->wordCounts[lane];
    }
    uint32_t payloadBytes = lowBytes + prefix * sizeof(uint16_t);
    uint32_t innerBytes = sizeof(Frame) + payloadBytes;
    ws->result = uint64_t(innerBytes) * 1000u <
                         uint64_t(count) * sizeof(uint16_t) * 950u ? innerBytes : 0u;
    if (ws->result) {
      frame->words = prefix;
      frame->payloadBytes = payloadBytes;
      frame->mode = 1;
    }
  }
  sync(group, nworkers, nthreads);
  if (ws->result) {
    for (uint32_t i = count + tid; i < lowBytes; i += nworkers) payload[i] = 0;
    if (tid < int(lanes)) {
      uint16_t* encoded = reinterpret_cast<uint16_t*>(payload + lowBytes);
      uint32_t offset = frame->wordOffsets[tid];
      const uint16_t* words = ws->scratch + tid * rounds;
      for (uint32_t i = 0; i < ws->wordCounts[tid]; ++i)
        encoded[offset + i] = words[i];
    }
  }
  sync(group, nworkers, nthreads);
  return ws->result;
}

// A NET slice can be much larger than the existing shared scratch. Process it
// as consecutive local-table blocks inside one FIFO frame, retaining the same
// CTA and registered stage. Each inner frame is aligned for coalesced access.
static __device__ uint32_t encodeLarge(char* stage, const uint16_t* input,
                                       uint32_t count, int tid, int nworkers,
                                       int nthreads, int group, Workspace* ws,
                                       bool reuseFirstTable = false) {
  uint32_t segments = (count + kMaxCount - 1) / kMaxCount;
  if (segments < 2 || segments > kMaxSegments) return 0;
  uint32_t blockCount = (count + segments - 1) / segments;
  uint32_t encoded = 0, consumed = 0;
  for (uint32_t block = 0; block < segments; ++block) {
    uint32_t thisCount = min(blockCount, count - consumed);
    uint32_t bytes = encode(stage + encoded, input + consumed, thisCount,
                            tid, nworkers, nthreads, group, ws,
                            reuseFirstTable || block != 0);
    if (!bytes) return 0;
    consumed += thisCount;
    if (block + 1 != segments) {
      uint32_t padded = (bytes + 127u) & ~127u;
      for (uint32_t i = bytes + tid; i < padded; i += nworkers)
        stage[NCCLZ_HEADER_BYTES + encoded + i] = 0;
      sync(group, nworkers, nthreads);
    }
    encoded += block + 1 == segments ? bytes : ((bytes + 127u) & ~127u);
  }
  return uint64_t(encoded) * 1000u < uint64_t(count) * sizeof(uint16_t) * 950u
             ? encoded : 0u;
}

static __device__ bool decodeInner(const volatile Frame* frame,
                                   uint32_t innerBytes, uint16_t* output,
                                   uint32_t expectedCount, int tid,
                                   int nworkers, int nthreads, int group,
                                   Workspace* ws, bool reuseTable = false) {
  if (tid == 0) {
    ws->error = expectedCount == 0 || expectedCount > kMaxCount ||
                innerBytes < sizeof(Frame) ||
                frame->magic != kMagic || frame->mode != 1 || frame->invalid ||
                frame->count != expectedCount || frame->probBits != kProbBits ||
                frame->lanes < 1 || frame->lanes > kMaxLanes ||
                frame->payloadBytes != innerBytes - sizeof(Frame);
  }
  sync(group, nworkers, nthreads);
  if (ws->error) return false;

  if (tid == 0) {
    uint32_t prefix = kProbTotal;
    if (!reuseTable) {
      prefix = 0;
      for (int s = 0; s < 256; ++s) {
        uint32_t f = frame->freq[s];
        if (!f || f > kProbTotal || prefix + f > kProbTotal) {
          ws->error = 1;
          break;
        }
        ws->freq[s] = f;
        ws->cdf[s] = prefix;
        for (uint32_t j = 0; j < f; ++j) ws->lookup[prefix + j] = uint8_t(s);
        prefix += f;
      }
    }
    uint32_t lowBytes = (expectedCount + 15u) & ~15u;
    if (prefix != kProbTotal || frame->payloadBytes < lowBytes ||
        frame->words > (frame->payloadBytes - lowBytes) / sizeof(uint16_t) ||
        frame->payloadBytes != lowBytes + frame->words * sizeof(uint16_t))
      ws->error = 1;
  }
  sync(group, nworkers, nthreads);
  if (ws->error) return false;

  const volatile uint8_t* payload =
      reinterpret_cast<const volatile uint8_t*>(frame + 1);
  const volatile uint16_t* words = reinterpret_cast<const volatile uint16_t*>(
      payload + ((expectedCount + 15u) & ~15u));
  for (uint32_t lane = tid; lane < frame->lanes; lane += nworkers) {
    uint32_t offset = frame->wordOffsets[lane];
    uint32_t left = frame->wordCounts[lane];
    uint32_t state = frame->states[lane];
    if (offset > frame->words || left > frame->words - offset || state < kStateMin) {
      atomicOr(&ws->error, 1u);
      continue;
    }
    bool valid = true;
    for (uint32_t i = lane; i < expectedCount; i += frame->lanes) {
      uint32_t index = state & (kProbTotal - 1);
      uint32_t symbol = ws->lookup[index];
      state = ws->freq[symbol] * (state >> kProbBits) + index - ws->cdf[symbol];
      if (state < kStateMin) {
        if (!left) { valid = false; break; }
        state = (state << 16) | words[offset + --left];
      }
      uint8_t low = payload[i];
      output[i] = uint16_t((symbol << 7) | (low & 127u) | ((low & 128u) << 8));
    }
    if (!valid || left || state != kStateMin) atomicOr(&ws->error, 1u);
  }
  sync(group, nworkers, nthreads);
  return ws->error == 0;
}

static __device__ bool decode(const char* stage, uint32_t frameBytes,
                              uint16_t* output, uint32_t expectedCount,
                              int tid, int nworkers, int nthreads, int group,
                              Workspace* ws, bool reuseTable = false) {
  const volatile ncclzFrameHeader* outer =
      reinterpret_cast<const volatile ncclzFrameHeader*>(stage);
  if (tid == 0)
    ws->error = frameBytes < NCCLZ_HEADER_BYTES + sizeof(Frame) ||
                outer->magic != NCCLZ_FRAME_MAGIC || outer->mode != 2 ||
                outer->invalid || outer->rawBytes != expectedCount*sizeof(uint16_t) ||
                outer->payloadBytes != frameBytes - NCCLZ_HEADER_BYTES;
  sync(group, nworkers, nthreads);
  if (ws->error) return false;
  const volatile Frame* frame =
      reinterpret_cast<const volatile Frame*>(stage + NCCLZ_HEADER_BYTES);
  return decodeInner(frame, outer->payloadBytes, output, expectedCount,
                     tid, nworkers, nthreads, group, ws, reuseTable);
}

static __device__ bool decodeLarge(const char* stage, uint32_t frameBytes,
                                   uint16_t* output, uint32_t expectedCount,
                                   int tid, int nworkers, int nthreads, int group,
                                   Workspace* ws, bool reuseFirstTable = false) {
  const volatile ncclzFrameHeader* outer =
      reinterpret_cast<const volatile ncclzFrameHeader*>(stage);
  if (tid == 0)
    ws->error = frameBytes < NCCLZ_HEADER_BYTES + 2*sizeof(Frame) ||
                outer->magic != NCCLZ_FRAME_MAGIC || outer->mode != 3 ||
                outer->invalid || outer->rawBytes != expectedCount*sizeof(uint16_t) ||
                outer->payloadBytes != frameBytes - NCCLZ_HEADER_BYTES ||
                outer->reserved[0] < 2 || outer->reserved[0] > kMaxSegments;
  sync(group, nworkers, nthreads);
  if (ws->error) return false;

  uint32_t offset = 0, decoded = 0;
  uint32_t segments = outer->reserved[0];
  uint32_t payloadBytes = outer->payloadBytes;
  const char* payload = stage + NCCLZ_HEADER_BYTES;
  for (uint32_t block = 0; block < segments; ++block) {
    const volatile Frame* frame =
        reinterpret_cast<const volatile Frame*>(payload + offset);
    if (tid == 0)
      ws->error = offset > payloadBytes ||
                  payloadBytes - offset < sizeof(Frame) ||
                  frame->count == 0 || frame->count > kMaxCount ||
                  frame->count > expectedCount - decoded ||
                  frame->payloadBytes > payloadBytes - offset - sizeof(Frame);
    sync(group, nworkers, nthreads);
    if (ws->error) return false;
    uint32_t thisCount = frame->count;
    uint32_t innerBytes = sizeof(Frame) + frame->payloadBytes;
    if (!decodeInner(frame, innerBytes, output + decoded, thisCount,
                     tid, nworkers, nthreads, group, ws,
                     reuseFirstTable || block != 0)) return false;
    decoded += thisCount;
    offset += block + 1 == segments ? innerBytes : ((innerBytes + 127u) & ~127u);
  }
  if (tid == 0) ws->error = decoded != expectedCount || offset != payloadBytes;
  sync(group, nworkers, nthreads);
  return ws->error == 0;
}
}  // namespace uzip
#endif
