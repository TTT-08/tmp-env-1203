#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define NCCLZ_HEADER_BYTES 128
__device__ void* ncclScratchForWarp(int warp) {
  extern __shared__ uint32_t scratch[];
  return scratch + warp * 1024;
}
#include "nccl-2.28.3/src/device/ncclz_frame.h"

__global__ void roundtripSuper(const char* raw, char* frame, char* output,
    uint32_t rawBytes, uint32_t* result, uint64_t* phaseCycles) {
  int tid = threadIdx.x, nworkers = blockDim.x;
  __shared__ uint32_t overflow;
  __shared__ int bookValid;
  __shared__ uint64_t ticks[7];
  uint32_t* tileTotals = reinterpret_cast<uint32_t*>(ncclScratchForWarp(0));
  if (tid == 0) { overflow = 0; ticks[0] = clock64(); }
  for (int i = tid; i < 256; i += nworkers) tileTotals[i] = 0;
  __syncthreads();
  uint32_t sampleBytes = min(rawBytes, uint32_t(65536));
  for (uint32_t i = tid; i < 4096; i += nworkers)
    atomicAdd(tileTotals + uint8_t(raw[(i * 8191u) % sampleBytes]), 1u);
  __syncthreads();
  if (tid == 0) {
    ticks[1] = clock64();
    uint32_t sampleBits = 0;
    bookValid = ncclzCanonicalBuildBook(frame, tileTotals, &sampleBits);
    ticks[2] = clock64();
  }
  __syncthreads();
  if (bookValid) {
    ncclzSuperBlockSizes(frame, raw, rawBytes, &overflow, tid, nworkers);
    __syncthreads();
    if (tid == 0) ticks[3] = clock64();
    ncclzSuperLocalPrefix(frame, rawBytes, tileTotals, tid, nworkers);
    __syncthreads();
    if (tid == 0)
      ncclzSuperTilePrefixAndHeader(frame, rawBytes, tileTotals, overflow);
    __syncthreads();
    ncclzSuperAddTileBases(frame, rawBytes, tileTotals, tid, nworkers);
    __syncthreads();
    if (tid == 0) ticks[4] = clock64();
    if (reinterpret_cast<ncclzFrameHeader*>(frame)->mode == 4)
      ncclzSuperPack(frame, raw, rawBytes, tid, nworkers);
    else
      ncclzEncodeRawFrame(frame, raw, rawBytes, tid, nworkers);
  } else {
    ncclzEncodeRawFrame(frame, raw, rawBytes, tid, nworkers);
  }
  __syncthreads();
  if (tid == 0) ticks[5] = clock64();
  const ncclzFrameHeader* h = reinterpret_cast<const ncclzFrameHeader*>(frame);
  if (!ncclzDecodeFrame(frame, NCCLZ_HEADER_BYTES + h->payloadBytes,
                        output, rawBytes, tid, nworkers))
    atomicExch(result, 0u);
  __syncthreads();
  if (tid == 0) {
    ticks[6] = clock64();
    for (int i = 0; i < 6; ++i) phaseCycles[i] = ticks[i + 1] - ticks[i];
    result[1] = h->mode;
    result[2] = h->payloadBytes;
    result[3] = overflow;
  }
}

__global__ void rejectCorruption(const char* frame, char* output,
    uint32_t rawBytes, uint32_t frameBytes, uint32_t* valid) {
  if (!ncclzDecodeFrame(frame, frameBytes, output, rawBytes,
                        threadIdx.x, blockDim.x))
    atomicExch(valid, 0u);
}

static void check(cudaError_t err, const char* where) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(err));
    std::exit(1);
  }
}

int main() {
  constexpr uint32_t maxBytes = 1048576;
  char *raw, *frame, *output;
  uint32_t* result;
  uint64_t* phaseCycles;
  check(cudaMalloc(&raw, maxBytes), "raw allocation");
  check(cudaMalloc(&frame, maxBytes + NCCLZ_HEADER_BYTES), "frame allocation");
  check(cudaMalloc(&output, maxBytes), "output allocation");
  check(cudaMalloc(&result, 4*sizeof(uint32_t)), "result allocation");
  check(cudaMalloc(&phaseCycles, 6*sizeof(uint64_t)), "phase allocation");
  const uint32_t sizes[] = {65536, 65537, 1048576};
  for (int pattern = 0; pattern < 5; ++pattern) {
    for (uint32_t n : sizes) {
      std::vector<uint8_t> input(n), decoded(n);
      uint32_t state = 0x9e3779b9u;
      for (uint32_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        uint8_t random = uint8_t(state >> 24);
        input[i] = pattern == 0 ? 0 :
                   pattern == 1 ? uint8_t((8 * (1 + (i / 4) % 7)) >>
                                                  ((i % 4) * 8)) :
                   pattern == 2 ? (i % 4 ? 0 : random) :
                   pattern == 4 ? (i % NCCLZ_SUPER_BLOCK_BYTES <
                                        NCCLZ_SUPER_STREAM_BYTES ? random : 0) : random;
      }
      uint32_t init[4] = {1, 0, 0, 0}, got[4];
      check(cudaMemcpy(raw, input.data(), n, cudaMemcpyHostToDevice), "copy raw");
      check(cudaMemcpy(result, init, sizeof(init), cudaMemcpyHostToDevice), "init result");
      roundtripSuper<<<1, 256, 8*4096>>>(raw, frame, output, n, result, phaseCycles);
      check(cudaGetLastError(), "roundtrip launch");
      check(cudaDeviceSynchronize(), "roundtrip sync");
      check(cudaMemcpy(decoded.data(), output, n, cudaMemcpyDeviceToHost), "copy decoded");
      check(cudaMemcpy(got, result, sizeof(got), cudaMemcpyDeviceToHost), "copy result");
      if (!got[0] || !std::equal(input.begin(), input.end(), decoded.begin())) {
        std::fprintf(stderr, "roundtrip mismatch pattern=%d bytes=%u mode=%u\n",
                     pattern, n, got[1]);
        return 2;
      }
      if ((pattern < 3 || pattern == 4) && got[1] != 4) {
        std::fprintf(stderr, "superblock mode missing pattern=%d bytes=%u mode=%u overflow=%u\n",
                     pattern, n, got[1], got[3]);
        return 3;
      }
      if (pattern == 3 && got[1] != 0) {
        std::fprintf(stderr, "random should fall back Raw bytes=%u mode=%u\n", n, got[1]);
        return 4;
      }
      std::printf("pattern=%d bytes=%u mode=%u payload=%u overflow=%u correct=1\n",
                  pattern, n, got[1], got[2], got[3]);
      if (pattern == 4 && n == 65536) {
        uint32_t blocks = (n + NCCLZ_SUPER_BLOCK_BYTES - 1) /
                          NCCLZ_SUPER_BLOCK_BYTES;
        uint32_t payloadBase = NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook) +
                               (blocks + 1) * sizeof(uint32_t);
        uint8_t firstStreamBytes = 0;
        check(cudaMemcpy(&firstStreamBytes, frame + payloadBase + 1,
                         sizeof(firstStreamBytes), cudaMemcpyDeviceToHost),
              "copy long stream start");
        if (firstStreamBytes <= 16) {
          std::fprintf(stderr, "long-stream fallback was not exercised: %u B\n",
                       firstStreamBytes);
          return 12;
        }
        std::printf("long_stream_first_lane_bytes=%u fallback_exercised=1\n",
                    firstStreamBytes);
      }
      if (n == maxBytes && pattern == 1) {
        uint64_t cycles[6];
        check(cudaMemcpy(cycles, phaseCycles, sizeof(cycles), cudaMemcpyDeviceToHost),
              "copy phase cycles");
        std::printf("phase_cycles sample=%llu book=%llu sizes=%llu prefix=%llu pack=%llu decode=%llu\n",
                    (unsigned long long)cycles[0], (unsigned long long)cycles[1],
                    (unsigned long long)cycles[2], (unsigned long long)cycles[3],
                    (unsigned long long)cycles[4], (unsigned long long)cycles[5]);
      }
      if (pattern == 0 && n == 65536) {
        uint32_t zero = 0, valid = 1;
        check(cudaMemcpy(result, &valid, sizeof(valid), cudaMemcpyHostToDevice), "init truncated valid");
        rejectCorruption<<<1, 256, 8*4096>>>(frame, output, n,
            NCCLZ_HEADER_BYTES + got[2] - 1, result);
        check(cudaGetLastError(), "truncated launch");
        check(cudaDeviceSynchronize(), "truncated sync");
        check(cudaMemcpy(&valid, result, sizeof(valid), cudaMemcpyDeviceToHost), "copy truncated valid");
        if (valid) return 5;
        uint32_t badOffset = 4;
        valid = 1;
        check(cudaMemcpy(frame + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook),
                         &badOffset, sizeof(badOffset), cudaMemcpyHostToDevice), "corrupt offset");
        check(cudaMemcpy(result, &valid, sizeof(valid), cudaMemcpyHostToDevice), "init offset valid");
        rejectCorruption<<<1, 256, 8*4096>>>(frame, output, n,
            NCCLZ_HEADER_BYTES + got[2], result);
        check(cudaGetLastError(), "offset launch");
        check(cudaDeviceSynchronize(), "offset sync");
        check(cudaMemcpy(&valid, result, sizeof(valid), cudaMemcpyDeviceToHost), "copy offset valid");
        if (valid) return 6;
        check(cudaMemcpy(frame + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook),
                         &zero, sizeof(zero), cudaMemcpyHostToDevice), "restore offset");
        uint32_t blocks = (n + NCCLZ_SUPER_BLOCK_BYTES - 1) / NCCLZ_SUPER_BLOCK_BYTES;
        char* offsetTable = frame + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook);
        uint32_t savedEnd = 0, savedSecond = 0;
        check(cudaMemcpy(&savedEnd, offsetTable + blocks * sizeof(uint32_t),
                         sizeof(savedEnd), cudaMemcpyDeviceToHost), "save end offset");
        check(cudaMemcpy(offsetTable + blocks * sizeof(uint32_t), &zero,
                         sizeof(zero), cudaMemcpyHostToDevice), "corrupt end offset");
        valid = 1;
        check(cudaMemcpy(result, &valid, sizeof(valid), cudaMemcpyHostToDevice), "init end valid");
        rejectCorruption<<<1, 256, 8*4096>>>(frame, output, n,
            NCCLZ_HEADER_BYTES + got[2], result);
        check(cudaGetLastError(), "end launch");
        check(cudaDeviceSynchronize(), "end sync");
        check(cudaMemcpy(&valid, result, sizeof(valid), cudaMemcpyDeviceToHost), "copy end valid");
        if (valid) return 9;
        check(cudaMemcpy(offsetTable + blocks * sizeof(uint32_t), &savedEnd,
                         sizeof(savedEnd), cudaMemcpyHostToDevice), "restore end offset");
        check(cudaMemcpy(&savedSecond, offsetTable + 2 * sizeof(uint32_t),
                         sizeof(savedSecond), cudaMemcpyDeviceToHost), "save second offset");
        check(cudaMemcpy(offsetTable + 2 * sizeof(uint32_t), &zero,
                         sizeof(zero), cudaMemcpyHostToDevice), "corrupt second offset");
        valid = 1;
        check(cudaMemcpy(result, &valid, sizeof(valid), cudaMemcpyHostToDevice), "init second valid");
        rejectCorruption<<<1, 256, 8*4096>>>(frame, output, n,
            NCCLZ_HEADER_BYTES + got[2], result);
        check(cudaGetLastError(), "second launch");
        check(cudaDeviceSynchronize(), "second sync");
        check(cudaMemcpy(&valid, result, sizeof(valid), cudaMemcpyDeviceToHost), "copy second valid");
        if (valid) return 10;
        check(cudaMemcpy(offsetTable + 2 * sizeof(uint32_t), &savedSecond,
                         sizeof(savedSecond), cudaMemcpyHostToDevice), "restore second offset");
        uint8_t badStart = 1;
        valid = 1;
        uint32_t payloadBase = NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook) +
                               (blocks + 1) * sizeof(uint32_t);
        check(cudaMemcpy(frame + payloadBase, &badStart, sizeof(badStart),
                         cudaMemcpyHostToDevice), "corrupt stream start");
        check(cudaMemcpy(result, &valid, sizeof(valid), cudaMemcpyHostToDevice), "init start valid");
        rejectCorruption<<<1, 256, 8*4096>>>(frame, output, n,
            NCCLZ_HEADER_BYTES + got[2], result);
        check(cudaGetLastError(), "start launch");
        check(cudaDeviceSynchronize(), "start sync");
        check(cudaMemcpy(&valid, result, sizeof(valid), cudaMemcpyDeviceToHost), "copy start valid");
        if (valid) return 7;
        uint8_t goodStart = 0, badLength = 255;
        check(cudaMemcpy(frame + payloadBase, &goodStart, sizeof(goodStart),
                         cudaMemcpyHostToDevice), "restore stream start");
        check(cudaMemcpy(frame + payloadBase + 1, &badLength, sizeof(badLength),
                         cudaMemcpyHostToDevice), "corrupt stream length");
        valid = 1;
        check(cudaMemcpy(result, &valid, sizeof(valid), cudaMemcpyHostToDevice), "init length valid");
        rejectCorruption<<<1, 256, 8*4096>>>(frame, output, n,
            NCCLZ_HEADER_BYTES + got[2], result);
        check(cudaGetLastError(), "length launch");
        check(cudaDeviceSynchronize(), "length sync");
        check(cudaMemcpy(&valid, result, sizeof(valid), cudaMemcpyDeviceToHost), "copy length valid");
        if (valid) return 11;
        check(cudaMemcpy(frame, &zero, sizeof(zero), cudaMemcpyHostToDevice), "corrupt magic");
        valid = 1;
        check(cudaMemcpy(result, &valid, sizeof(valid), cudaMemcpyHostToDevice), "init valid");
        rejectCorruption<<<1, 256, 8*4096>>>(frame, output, n,
            NCCLZ_HEADER_BYTES + got[2], result);
        check(cudaGetLastError(), "corruption launch");
        check(cudaDeviceSynchronize(), "corruption sync");
        check(cudaMemcpy(&valid, result, sizeof(valid), cudaMemcpyDeviceToHost), "copy valid");
        if (valid) return 8;
        std::printf("corruption_checks truncated/bad_first_offset/bad_end_offset/"
                    "nonmonotonic_offset/bad_stream_start/bad_stream_length/bad_magic rejected=1\n");
      }
    }
  }
  check(cudaFree(phaseCycles), "free phases");
  check(cudaFree(result), "free result");
  check(cudaFree(output), "free output");
  check(cudaFree(frame), "free frame");
  check(cudaFree(raw), "free raw");
  return 0;
}
