#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define NCCLZ_HEADER_BYTES 128
__device__ void* ncclScratchForWarp(int warp) {
  extern __shared__ uint32_t area[];
  return area + warp * 1024; // 4096 bytes per warp, as on sm80 NCCL Simple.
}
#include "nccl-2.28.3/src/device/ncclz_frame.h"

__global__ void roundtrip(const char* raw, char* frame, char* output,
                          uint32_t rawBytes, uint32_t* result, uint64_t* phaseCycles) {
  const int tid = threadIdx.x, nworkers = blockDim.x;
  __shared__ uint64_t ticks[7];
  uint32_t* scratch = reinterpret_cast<uint32_t*>(ncclScratchForWarp(0));
  for (int i = tid; i < 256; i += nworkers) scratch[i] = 0;
  __syncthreads();
  if (tid == 0) ticks[0] = clock64();
  for (int i = tid; i < 4096; i += nworkers)
    atomicAdd(scratch + uint8_t(raw[(uint32_t(i) * 8191u) % 65536u]), 1u);
  __syncthreads();
  if (tid == 0) ticks[1] = clock64();
  __shared__ int bookValid;
  if (tid == 0) {
    uint32_t sampleBits = 0;
    bookValid = ncclzCanonicalBuildBook(frame, scratch, &sampleBits);
  }
  __syncthreads();
  if (tid == 0) ticks[2] = clock64();
  if (bookValid) {
    ncclzCanonicalBlockSizes(frame, raw, rawBytes, tid, nworkers);
    __syncthreads();
    if (tid == 0) ticks[3] = clock64();
    ncclzCanonicalLocalPrefix(frame, rawBytes, scratch, tid, nworkers);
    __syncthreads();
    if (tid == 0) ncclzCanonicalTilePrefixAndHeader(frame, rawBytes, scratch);
    __syncthreads();
    ncclzCanonicalAddTileBases(frame, rawBytes, scratch, tid, nworkers);
    __syncthreads();
    if (tid == 0) ticks[4] = clock64();
    if (reinterpret_cast<ncclzFrameHeader*>(frame)->mode == 3)
      ncclzCanonicalPack(frame, raw, rawBytes, tid, tid, nworkers);
    else
      ncclzEncodeRawFrame(frame, raw, rawBytes, tid, nworkers);
  } else {
    ncclzEncodeRawFrame(frame, raw, rawBytes, tid, nworkers);
  }
  __syncthreads();
  if (tid == 0) ticks[5] = clock64();
  ncclzFrameHeader* h = reinterpret_cast<ncclzFrameHeader*>(frame);
  if (!ncclzDecodeFrame(frame, NCCLZ_HEADER_BYTES + h->payloadBytes,
                        output, rawBytes, tid, nworkers))
    atomicExch(result, 0u);
  __syncthreads();
  if (tid == 0) {
    ticks[6] = clock64();
    for (int i = 0; i < 6; ++i) phaseCycles[i] = ticks[i + 1] - ticks[i];
    result[1] = h->mode;
    result[2] = h->payloadBytes;
    result[3] = h->reserved[3];
  }
}

__global__ void rejectCorruption(const char* frame, char* output,
                                 uint32_t rawBytes, uint32_t frameBytes,
                                 uint32_t* valid) {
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
  for (int pattern = 0; pattern < 4; ++pattern) {
    for (uint32_t n : sizes) {
      std::vector<uint8_t> input(n), decoded(n);
      uint32_t state = 0x9e3779b9u;
      for (uint32_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        uint8_t random = uint8_t(state >> 24);
        input[i] = pattern == 0 ? 0 :
                   pattern == 1 ? 0x7fu :
                   pattern == 2 ? (i % 4 ? 0 : random) : random;
      }
      uint32_t init[4] = {1, 0, 0, 0}, got[4];
      check(cudaMemcpy(raw, input.data(), n, cudaMemcpyHostToDevice), "copy raw");
      check(cudaMemcpy(result, init, sizeof(init), cudaMemcpyHostToDevice), "init result");
      roundtrip<<<1, 256, 8*4096>>>(raw, frame, output, n, result, phaseCycles);
      check(cudaGetLastError(), "roundtrip launch");
      check(cudaDeviceSynchronize(), "roundtrip sync");
      check(cudaMemcpy(decoded.data(), output, n,
                       cudaMemcpyDeviceToHost), "copy decoded");
      check(cudaMemcpy(got, result, sizeof(got), cudaMemcpyDeviceToHost), "copy result");
      if (!got[0] || !std::equal(input.begin(), input.end(), decoded.begin())) {
        std::fprintf(stderr, "roundtrip mismatch pattern=%d bytes=%u mode=%u\n",
                     pattern, n, got[1]);
        return 2;
      }
      // The 8-way byte offsets cost 8 bytes/block; small mixed samples may
      // correctly fall back to Raw at the realized 10% gain threshold.
      if ((pattern < 2 || (pattern == 2 && n == 1048576)) && got[1] != 3) {
        std::fprintf(stderr, "canonical mode missing pattern=%d bytes=%u mode=%u\n",
                     pattern, n, got[1]);
        return 3;
      }
      std::printf("pattern=%d bytes=%u mode=%u payload=%u maxLen=%u correct=1\n",
                  pattern, n, got[1], got[2], got[3]);
      if (pattern == 2) {
        uint64_t cycles[6];
        check(cudaMemcpy(cycles, phaseCycles, sizeof(cycles), cudaMemcpyDeviceToHost),
              "copy phase cycles");
        std::printf("phase_cycles bytes=%u sample=%llu book=%llu sizes=%llu prefix=%llu pack=%llu decode=%llu\n", n,
                    (unsigned long long)cycles[0], (unsigned long long)cycles[1],
                    (unsigned long long)cycles[2], (unsigned long long)cycles[3],
                    (unsigned long long)cycles[4], (unsigned long long)cycles[5]);
      }
      if (pattern == 2 && n == 65536) {
        uint32_t zero = 0, valid = 1;
        check(cudaMemcpy(frame, &zero, sizeof(zero), cudaMemcpyHostToDevice), "corrupt magic");
        check(cudaMemcpy(result, &valid, sizeof(valid), cudaMemcpyHostToDevice), "init valid");
        rejectCorruption<<<1, 256>>>(frame, output, n,
            NCCLZ_HEADER_BYTES + got[2], result);
        check(cudaGetLastError(), "corruption launch");
        check(cudaDeviceSynchronize(), "corruption sync");
        check(cudaMemcpy(&valid, result, sizeof(valid), cudaMemcpyDeviceToHost), "copy valid");
        if (valid) return 4;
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
