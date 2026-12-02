// Per-CTA BF16 ANS frame prototype for Uzip-NCCL development.
// A single kernel samples a local exponent histogram, builds an rANS table,
// and writes the final frame directly into the caller's FIFO destination.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

namespace {
constexpr uint32_t kMagic = 0x555a4631u;
constexpr uint32_t kProbBits = 12;
constexpr uint32_t kProbTotal = 1u << kProbBits;
constexpr uint32_t kStateMin = 1u << 16;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kMaxCount = 32768;
constexpr uint32_t kSampleCount = 4096;

struct alignas(128) Frame {
  uint32_t magic, mode, count, payloadBytes;
  uint32_t probBits, threads, words, invalid;
  uint16_t freq[256];
  uint32_t states[kThreads];
  uint16_t wordCounts[kThreads];
  uint32_t wordOffsets[kThreads];
};
static_assert(sizeof(Frame) % 128 == 0, "frame header alignment");

__global__ void encode(const uint16_t* input, Frame* frame, uint32_t count) {
  __shared__ uint32_t histogram[256];
  __shared__ uint32_t freq[256];
  __shared__ uint32_t cdf[256];
  __shared__ uint32_t wordCounts[kThreads];
  extern __shared__ uint16_t scratch[];
  uint32_t tid = threadIdx.x;
  uint32_t rounds = (count + kThreads - 1) / kThreads;
  histogram[tid] = 0;
  __syncthreads();

  uint32_t sample = count < kSampleCount ? count : kSampleCount;
  for (uint32_t i = tid; i < sample; i += kThreads)
    atomicAdd(&histogram[(input[i] >> 7) & 255u], 1u);
  __syncthreads();

  if (tid == 0) {
    uint32_t sum = 0;
    for (int s = 0; s < 256; ++s) {
      freq[s] = 1u + (histogram[s] * (kProbTotal - 256u)) / sample;
      sum += freq[s];
    }
    freq[0] += kProbTotal - sum;
    uint32_t prefix = 0;
    for (int s = 0; s < 256; ++s) {
      cdf[s] = prefix;
      prefix += freq[s];
      frame->freq[s] = uint16_t(freq[s]);
    }
    frame->magic = kMagic;
    frame->mode = 2;  // Incomplete until all workers publish the payload.
    frame->count = count;
    frame->probBits = kProbBits;
    frame->threads = kThreads;
    frame->invalid = 0;
  }
  __syncthreads();

  uint8_t* payload = reinterpret_cast<uint8_t*>(frame + 1);
  uint32_t lowBytes = (count + 15u) & ~15u;
  uint16_t* words = scratch + tid * rounds;
  uint32_t state = kStateMin;
  uint32_t written = 0;
  for (int round = int(rounds) - 1; round >= 0; --round) {
    uint32_t i = uint32_t(round) * kThreads + tid;
    if (i >= count) continue;
    uint16_t value = input[i];
    uint32_t symbol = (value >> 7) & 255u;
    payload[i] = uint8_t((value & 127u) | ((value >> 8) & 128u));
    uint32_t pdf = freq[symbol];
    if (uint64_t(state) >= (uint64_t(pdf) << 20)) {
      words[written++] = uint16_t(state);
      state >>= 16;
    }
    state = (state / pdf) * kProbTotal + state % pdf + cdf[symbol];
  }
  frame->states[tid] = state;
  wordCounts[tid] = written;
  frame->wordCounts[tid] = uint16_t(written);
  __syncthreads();

  if (tid == 0) {
    uint32_t prefix = 0;
    for (uint32_t lane = 0; lane < kThreads; ++lane) {
      frame->wordOffsets[lane] = prefix;
      prefix += wordCounts[lane];
    }
    frame->words = prefix;
    frame->payloadBytes = lowBytes + prefix * sizeof(uint16_t);
    frame->mode = uint64_t(frame->payloadBytes) * 1000u <
                          uint64_t(count) * sizeof(uint16_t) * 950u ? 1u : 0u;
    if (frame->mode == 0) frame->payloadBytes = count * sizeof(uint16_t);
  }
  __syncthreads();

  if (frame->mode == 1) {
    for (uint32_t i = count + tid; i < lowBytes; i += kThreads) payload[i] = 0;
    uint16_t* encoded = reinterpret_cast<uint16_t*>(payload + lowBytes);
    uint32_t offset = frame->wordOffsets[tid];
    for (uint32_t i = 0; i < written; ++i) encoded[offset + i] = words[i];
  } else {
    for (uint32_t i = tid; i < count; i += kThreads)
      reinterpret_cast<uint16_t*>(payload)[i] = input[i];
  }
}

__global__ void decode(const Frame* frame, uint32_t capacityBytes,
                       uint16_t* output, uint32_t expectedCount, uint32_t* error) {
  __shared__ uint32_t freq[256];
  __shared__ uint32_t cdf[256];
  __shared__ uint8_t lookup[kProbTotal];
  __shared__ uint32_t valid;
  uint32_t tid = threadIdx.x;
  if (tid == 0) {
    valid = frame->magic == kMagic && frame->invalid == 0 &&
            frame->count == expectedCount && frame->probBits == kProbBits &&
            frame->threads == kThreads && (frame->mode == 0 || frame->mode == 1) &&
            capacityBytes >= sizeof(Frame) &&
            frame->payloadBytes <= capacityBytes - sizeof(Frame);
    if (valid && frame->mode == 0)
      valid = frame->payloadBytes == expectedCount * sizeof(uint16_t);
    if (!valid) atomicOr(error, 1u);
  }
  __syncthreads();
  if (!valid) return;

  const uint8_t* payload = reinterpret_cast<const uint8_t*>(frame + 1);
  if (frame->mode == 0) {
    for (uint32_t i = tid; i < expectedCount; i += kThreads)
      output[i] = reinterpret_cast<const uint16_t*>(payload)[i];
    return;
  }

  if (tid == 0) {
    uint32_t lowBytes = (expectedCount + 15u) & ~15u;
    uint32_t prefix = 0;
    for (int s = 0; s < 256; ++s) {
      uint32_t f = frame->freq[s];
      if (!f || f > kProbTotal || prefix + f > kProbTotal) {
        valid = 0;
        break;
      }
      freq[s] = f;
      cdf[s] = prefix;
      for (uint32_t j = 0; j < f; ++j) lookup[prefix + j] = uint8_t(s);
      prefix += f;
    }
    if (prefix != kProbTotal || frame->payloadBytes < lowBytes ||
        frame->words > (frame->payloadBytes - lowBytes) / sizeof(uint16_t) ||
        frame->payloadBytes != lowBytes + frame->words * sizeof(uint16_t))
      valid = 0;
    if (!valid) atomicOr(error, 2u);
  }
  __syncthreads();
  if (!valid) return;

  uint32_t offset = frame->wordOffsets[tid];
  uint32_t left = frame->wordCounts[tid];
  if (offset > frame->words || left > frame->words - offset ||
      frame->states[tid] < kStateMin) {
    atomicOr(error, 4u);
    return;
  }
  const uint16_t* words = reinterpret_cast<const uint16_t*>(
      payload + ((expectedCount + 15u) & ~15u));
  uint32_t state = frame->states[tid];
  for (uint32_t i = tid; i < expectedCount; i += kThreads) {
    uint32_t index = state & (kProbTotal - 1);
    uint32_t symbol = lookup[index];
    state = freq[symbol] * (state >> kProbBits) + index - cdf[symbol];
    if (state < kStateMin) {
      if (!left) { atomicOr(error, 8u); return; }
      state = (state << 16) | words[offset + --left];
    }
    uint8_t low = payload[i];
    output[i] = uint16_t((symbol << 7) | (low & 127u) | ((low & 128u) << 8));
  }
  if (left || state != kStateMin) atomicOr(error, 16u);
}
}  // namespace

extern "C" size_t uzipFusedFrameCapacity(uint32_t count) {
  return count && count <= kMaxCount ? sizeof(Frame) + size_t(count) * sizeof(uint16_t) : 0;
}

extern "C" cudaError_t uzipFusedEncodeBf16(const uint16_t* input, void* frame,
                                             uint32_t count, size_t capacity,
                                             cudaStream_t stream) {
  if (!input || !frame || !count || count > kMaxCount ||
      capacity < uzipFusedFrameCapacity(count)) return cudaErrorInvalidValue;
  cudaError_t result = cudaFuncSetAttribute(encode, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kMaxCount * sizeof(uint16_t));
  if (result != cudaSuccess) return result;
  uint32_t rounds = (count + kThreads - 1) / kThreads;
  encode<<<1, kThreads, kThreads * rounds * sizeof(uint16_t), stream>>>(
      input, static_cast<Frame*>(frame), count);
  return cudaGetLastError();
}

extern "C" cudaError_t uzipFusedDecodeBf16(const void* frame, uint32_t frameBytes,
                                             uint16_t* output, uint32_t count,
                                             uint32_t* error, cudaStream_t stream) {
  if (!frame || !output || !error || !count || count > kMaxCount ||
      frameBytes < sizeof(Frame)) return cudaErrorInvalidValue;
  cudaError_t result = cudaMemsetAsync(error, 0, sizeof(uint32_t), stream);
  if (result != cudaSuccess) return result;
  decode<<<1, kThreads, 0, stream>>>(static_cast<const Frame*>(frame), frameBytes,
                                     output, count, error);
  return cudaGetLastError();
}
