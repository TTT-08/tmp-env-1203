#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "joint_workload.h"

#include "uzip_twoshot_preencoded.cuh"

static void check(cudaError_t code, const char* where) {
  if (code != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(code));
    std::exit(1);
  }
}
static void check(ncclResult_t code, const char* where) {
  if (code != ncclSuccess) {
    fprintf(stderr, "%s: %s\n", where, ncclGetErrorString(code));
    std::exit(1);
  }
}
static uint16_t bf16(int value) {
  float input = float(value);
  uint32_t bits;
  __builtin_memcpy(&bits, &input, sizeof(bits));
  return uint16_t(bits >> 16);
}
static float bf16ToFloat(uint16_t value) {
  uint32_t bits = uint32_t(value) << 16;
  float result;
  __builtin_memcpy(&result, &bits, sizeof(bits));
  return result;
}
static uint16_t floatToBf16(float value) {
  uint32_t bits;
  __builtin_memcpy(&bits, &value, sizeof(bits));
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
static uint16_t uniformBf16(int rank, size_t index) {
  uint32_t x = uint32_t(index) ^ (uint32_t(rank + 1) * 0x9e3779b9u);
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  x ^= x >> 16;
  return floatToBf16(float(x >> 8) * (1.0f / 8388608.0f) - 1.0f);
}

// Paper two-shot AR: after the first grouped isend/irecv, each rank owns one
// shard's worth of contributions in the caller's output buffer. Reduce those
// contributions before the second grouped exchange. The output buffer is the
// receive workspace; this adds no global allocation beyond the native API.
__global__ void reduceTwoShotShard(const __nv_bfloat16* input,
                                   __nv_bfloat16* output, size_t shardCount,
                                   int rank, int world) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= shardCount) return;
  float sum = __bfloat162float(input[size_t(rank) * shardCount + i]);
  for (int peer = 0; peer < world; ++peer)
    if (peer != rank)
      sum += __bfloat162float(output[size_t(peer) * shardCount + i]);
  output[size_t(rank) * shardCount + i] = __float2bfloat16_rn(sum);
}

int main(int argc, char** argv) {
  if (argc != 10) return 2;
  int rank = std::atoi(argv[1]);
  size_t count = std::strtoull(argv[2], nullptr, 10);
  std::string idPath = argv[3], outputPath = argv[4];
  int world = std::atoi(argv[5]), device = std::atoi(argv[6]);
  std::string op = argv[7], pattern = argv[8];
  const char* twoShotEnv = std::getenv("UZIP_NCCL_TWO_SHOT_AR");
  bool twoShot = twoShotEnv && std::string(twoShotEnv) == "1";
  const char* twoShotAgEnv = std::getenv("UZIP_NCCL_TWO_SHOT_AG");
  bool twoShotRingAg = twoShot && twoShotAgEnv &&
                       std::string(twoShotAgEnv) == "ring";
  const char* preencodedEnv = std::getenv("UZIP_NCCL_TWO_SHOT_PREENCODED");
  bool preencodedRequested = twoShot && preencodedEnv &&
                             std::string(preencodedEnv) == "1";
  size_t twoShotCoreCount = count / size_t(world) * size_t(world);
  size_t twoShotTailCount = count - twoShotCoreCount;
  bool useTwoShot = twoShot && count / size_t(world) >= 4096;
  size_t ownerShardBytes = twoShotCoreCount / size_t(world) * sizeof(uint16_t);
  uint32_t preencodedSliceBytes = world == 2 && ownerShardBytes == (128u << 10)
                                   ? (64u << 10) : (128u << 10);
  auto positiveEnv = [](const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (!value) return fallback;
    char* end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    return end != value && *end == '\0' && parsed > 0 && parsed <= 1000
               ? int(parsed) : fallback;
  };
  int warmupCount = positiveEnv("UZIP_BENCH_WARMUP", 10);
  int sampleCount = positiveEnv("UZIP_BENCH_ITERS", 30);
  if (world < 2 || world > 16 || rank < 0 || rank >= world || !count ||
      count > ((std::getenv("JOINT_CORUN_LIB") && op == "allgather") ?
                   (1ull << 26) : (1ull << 25)) ||
      std::string(argv[9]) != "bfloat16" ||
      (op != "allreduce" && op != "allgather" && op != "reducescatter" && op != "alltoall") ||
      (pattern != "constant" && pattern != "varying" &&
       pattern != "allbits" && pattern != "uniform") ||
      (pattern == "uniform" && op != "alltoall" && op != "allgather") ||
      (twoShot && op != "allreduce")) return 2;
  if (preencodedRequested) {
    const char* enabled = std::getenv("UZIP_NCCL_ENABLE");
    const char* codec = std::getenv("UZIP_NCCL_CODEC_ENABLE");
    const char* chunk = std::getenv("NCCL_P2P_NET_CHUNKSIZE");
    const char* otherChunk = std::getenv("NCCL_CHUNK_SIZE");
    const char* batch8 = std::getenv("UZIP_NCCL_P2P_CODEC_BATCH8");
    bool validatedLayout = (world == 2 &&
        (ownerShardBytes == (128u << 10) || ownerShardBytes == (256u << 10))) ||
        (world == 16 && ownerShardBytes == (1u << 20));
    if (!enabled || std::string(enabled) != "1" ||
        !codec || std::string(codec) != "1" || twoShotRingAg ||
        !validatedLayout ||
        (chunk && std::string(chunk) != "131072") || otherChunk ||
        (batch8 && std::string(batch8) == "1")) {
      fprintf(stderr, "preencoded prototype requires validated 128 KiB one-step P2P layout\n");
      return 2;
    }
    // These bits are selected separately for the remote Phase-2 group only.
    unsetenv("UZIP_NCCL_P2P_PREENCODED");
    unsetenv("UZIP_NCCL_P2P_FORCE_RAW");
  }
  check(cudaSetDevice(device), "cudaSetDevice");
  size_t freeBeforeComm = 0, freeAfterComm = 0;
  size_t freeAfterWarmup = 0, totalDeviceBytes = 0;
  check(cudaMemGetInfo(&freeBeforeComm, &totalDeviceBytes), "memory before communicator");
  if (preencodedRequested) {
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, device), "preencoded device properties");
    if (prop.sharedMemPerBlockOptin < uzip_twoshot::kSharedBytes) {
      fprintf(stderr, "preencoded needs %u B on-chip shared; device offers %zu B\n",
              uzip_twoshot::kSharedBytes, prop.sharedMemPerBlockOptin);
      return 2;
    }
    check(cudaFuncSetAttribute(uzip_twoshot::preflight,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          uzip_twoshot::kSharedBytes), "preflight shared attribute");
    check(cudaFuncSetAttribute(uzip_twoshot::commit,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          uzip_twoshot::kSharedBytes), "commit shared attribute");
    check(cudaFuncSetAttribute(uzip_twoshot::restore,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          uzip_twoshot::kSharedBytes), "restore shared attribute");
  }

  ncclUniqueId id;
  if (rank == 0) {
    check(ncclGetUniqueId(&id), "ncclGetUniqueId");
    std::string temp = idPath + ".tmp";
    std::ofstream file(temp, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(&id), sizeof(id));
    file.close();
    if (!file || std::rename(temp.c_str(), idPath.c_str())) return 3;
  } else {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (true) {
      std::ifstream file(idPath, std::ios::binary);
      if (file.read(reinterpret_cast<char*>(&id), sizeof(id))) break;
      if (std::chrono::steady_clock::now() > deadline) return 4;
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
  }
  ncclComm_t comm;
  check(ncclCommInitRank(&comm, world, id, rank), "ncclCommInitRank");
  check(cudaMemGetInfo(&freeAfterComm, &totalDeviceBytes), "memory after communicator");
  size_t inputCount = (op == "reducescatter" || op == "alltoall") ? count * world : count;
  size_t outputCount = (op == "allgather" || op == "alltoall") ? count * world : count;
  std::vector<uint16_t> input(inputCount);
  for (size_t i = 0; i < inputCount; ++i) {
    int base = op == "alltoall" ? (rank * world + int(i / count)) % 64 : rank + 1;
    input[i] = pattern == "allbits" ? uint16_t((i + 101u * rank) & 0xffffu) :
        pattern == "uniform" ? uniformBf16(rank, i) :
        bf16(base + (pattern == "varying" ?
             int((op == "alltoall" ? i % count : i) % 7) : 0));
  }
  uint16_t *deviceInput, *deviceOutput;
  check(cudaMalloc(&deviceInput, inputCount * sizeof(uint16_t)), "cudaMalloc input");
  check(cudaMalloc(&deviceOutput, outputCount * sizeof(uint16_t)), "cudaMalloc output");
  cudaStream_t stream;
  check(cudaStreamCreate(&stream), "cudaStreamCreate");
  check(cudaMemcpyAsync(deviceInput, input.data(), input.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, stream), "copy input");
  check(cudaStreamSynchronize(stream), "input ready");
  int phase2WireMode = 0;  // 0=existing, 1=preencoded, 2=explicit Raw.
  auto run = [&]() {
    if (op == "allreduce" && useTwoShot) {
      size_t shardCount = twoShotCoreCount / size_t(world);
      // Phase 1: each owner receives one contiguous shard from every rank.
      check(ncclGroupStart(), "two-shot RS group start");
      for (int peer = 0; peer < world; ++peer) {
        if (peer == rank) continue;
        check(ncclSend(deviceInput + size_t(peer) * shardCount, shardCount,
                       ncclBfloat16, peer, comm, stream), "two-shot RS send");
        check(ncclRecv(deviceOutput + size_t(peer) * shardCount, shardCount,
                       ncclBfloat16, peer, comm, stream), "two-shot RS recv");
      }
      check(ncclGroupEnd(), "two-shot RS group end");
      int blocks = int((shardCount + 255) / 256);
      reduceTwoShotShard<<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(deviceInput),
          reinterpret_cast<__nv_bfloat16*>(deviceOutput), shardCount, rank, world);
      check(cudaGetLastError(), "two-shot local reduce launch");
      // The paper's two-shot uses grouped isend/irecv here. Ring AG is an
      // explicitly separate diagnostic: one owner shard crosses each remote
      // ring edge once, avoiding eight repeated peer encodes on this topology.
      if (twoShotRingAg) {
        check(ncclAllGather(deviceOutput + size_t(rank) * shardCount,
                            deviceOutput, shardCount, ncclBfloat16,
                            comm, stream), "two-shot ring AG diagnostic");
      } else if (preencodedRequested &&
                 ownerShardBytes >= preencodedSliceBytes &&
                 ownerShardBytes % preencodedSliceBytes == 0) {
        // Local readers must consume the owner shard before any in-place edit.
        int localRanks = world == 16 ? 8 : 1;
        if (localRanks > 1) {
          check(ncclGroupStart(), "two-shot local AG group start");
          for (int peer = 0; peer < world; ++peer) {
            if (peer == rank || peer / localRanks != rank / localRanks) continue;
            check(ncclSend(deviceOutput + size_t(rank) * shardCount, shardCount,
                           ncclBfloat16, peer, comm, stream), "local AG send");
            check(ncclRecv(deviceOutput + size_t(peer) * shardCount, shardCount,
                           ncclBfloat16, peer, comm, stream), "local AG recv");
          }
          check(ncclGroupEnd(), "two-shot local AG group end");
        }
        uint32_t slices = uint32_t(ownerShardBytes / preencodedSliceBytes);
        uint32_t* status = reinterpret_cast<uint32_t*>(
            deviceInput + size_t(rank) * shardCount);
        uint32_t wireStatus = 0;
        check(cudaMemsetAsync(status, 0, sizeof(wireStatus), stream), "preflight status reset");
        uzip_twoshot::preflight<<<slices, 32, uzip_twoshot::kSharedBytes, stream>>>(
            deviceOutput + size_t(rank) * shardCount, slices,
            preencodedSliceBytes, status);
        check(cudaGetLastError(), "preflight launch");
        check(cudaMemcpyAsync(&wireStatus, status, sizeof(wireStatus),
                              cudaMemcpyDeviceToHost, stream), "preflight status copy");
        check(cudaStreamSynchronize(stream), "preflight complete");
        bool usePreencoded = wireStatus == 0;
        if (usePreencoded) {
          uzip_twoshot::commit<<<slices, 32, uzip_twoshot::kSharedBytes, stream>>>(
              deviceOutput + size_t(rank) * shardCount, slices,
              preencodedSliceBytes, status);
          check(cudaGetLastError(), "preencoded commit launch");
          check(cudaMemcpyAsync(&wireStatus, status, sizeof(wireStatus),
                                cudaMemcpyDeviceToHost, stream), "commit status copy");
          check(cudaStreamSynchronize(stream), "preencoded commit complete");
          if (wireStatus) {
            fprintf(stderr, "preencoded commit failed, status=0x%x\n", wireStatus);
            std::exit(1);
          }
        }
        phase2WireMode = usePreencoded ? 1 : 2;
        setenv("UZIP_NCCL_P2P_PREENCODED", usePreencoded ? "1" : "0", 1);
        setenv("UZIP_NCCL_P2P_FORCE_RAW", usePreencoded ? "0" : "1", 1);
        check(ncclGroupStart(), "two-shot remote AG group start");
        for (int peer = 0; peer < world; ++peer) {
          if (peer / localRanks == rank / localRanks) continue;
          check(ncclSend(deviceOutput + size_t(rank) * shardCount, shardCount,
                         ncclBfloat16, peer, comm, stream), "remote AG send");
          check(ncclRecv(deviceOutput + size_t(peer) * shardCount, shardCount,
                         ncclBfloat16, peer, comm, stream), "remote AG recv");
        }
        check(ncclGroupEnd(), "two-shot remote AG group end");
        unsetenv("UZIP_NCCL_P2P_PREENCODED");
        unsetenv("UZIP_NCCL_P2P_FORCE_RAW");
        if (usePreencoded) {
          uzip_twoshot::restore<<<slices, 32, uzip_twoshot::kSharedBytes, stream>>>(
              deviceOutput + size_t(rank) * shardCount, slices,
              preencodedSliceBytes, status);
          check(cudaGetLastError(), "owner restore launch");
        }
        // Phase 1 consumed the input owner shard; restore the 4 B borrowed
        // for status so repeated benchmark calls see byte-identical input.
        check(cudaMemcpyAsync(status, input.data() + size_t(rank) * shardCount,
                              sizeof(wireStatus), cudaMemcpyHostToDevice, stream),
              "restore input status bytes");
      } else {
        check(ncclGroupStart(), "two-shot AG group start");
        for (int peer = 0; peer < world; ++peer) {
          if (peer == rank) continue;
          check(ncclSend(deviceOutput + size_t(rank) * shardCount, shardCount,
                         ncclBfloat16, peer, comm, stream), "two-shot AG send");
          check(ncclRecv(deviceOutput + size_t(peer) * shardCount, shardCount,
                         ncclBfloat16, peer, comm, stream), "two-shot AG recv");
        }
        check(ncclGroupEnd(), "two-shot AG group end");
      }
      // The paper leaves unaligned tails uncompressed. Keep the complete
      // output contract without another buffer by using native NCCL here.
      if (twoShotTailCount)
        check(ncclAllReduce(deviceInput + twoShotCoreCount,
                            deviceOutput + twoShotCoreCount,
                            twoShotTailCount, ncclBfloat16, ncclSum,
                            comm, stream), "two-shot raw tail");
    } else if (op == "allreduce")
      check(ncclAllReduce(deviceInput, deviceOutput, count, ncclBfloat16, ncclSum, comm, stream), "allreduce");
    else if (op == "allgather")
      check(ncclAllGather(deviceInput, deviceOutput, count, ncclBfloat16, comm, stream), "allgather");
    else if (op == "reducescatter")
      check(ncclReduceScatter(deviceInput, deviceOutput, count, ncclBfloat16, ncclSum, comm, stream), "reducescatter");
    else {
      check(ncclGroupStart(), "group start");
      for (int peer = 0; peer < world; ++peer) {
        check(ncclSend(deviceInput + size_t(peer) * count, count, ncclBfloat16, peer, comm, stream), "send");
        check(ncclRecv(deviceOutput + size_t(peer) * count, count, ncclBfloat16, peer, comm, stream), "recv");
      }
      check(ncclGroupEnd(), "group end");
    }
  };
  const char* jointLibrary = std::getenv("JOINT_CORUN_LIB");
  std::unique_ptr<JointWorkload> joint;
  if (jointLibrary && *jointLibrary) joint.reset(new JointWorkload(jointLibrary));
  for (int i = 0; i < warmupCount; ++i) {
    run();
    check(cudaStreamSynchronize(stream), "warmup sync");
  }
  check(cudaMemGetInfo(&freeAfterWarmup, &totalDeviceBytes), "memory after warmup");
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event start");
  check(cudaEventCreate(&stop), "event stop");
  std::vector<float> gpuMs, hostMs;
  for (int i = 0; i < sampleCount; ++i) {
    auto hostStart = std::chrono::steady_clock::now();
    check(cudaEventRecord(start, stream), "record start");
    run();
    check(cudaEventRecord(stop, stream), "record stop");
    check(cudaEventSynchronize(stop), "sync stop");
    auto hostStop = std::chrono::steady_clock::now();
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    gpuMs.push_back(ms);
    hostMs.push_back(std::chrono::duration<double, std::milli>(hostStop-hostStart).count());
  }
  std::vector<float> jointCompute, jointComm, jointSerial, jointJoint;
  if (joint) {
    const int jointWarmup = std::getenv("JOINT_WARMUP") ? std::atoi(std::getenv("JOINT_WARMUP")) : 3;
    const int jointIters = std::getenv("JOINT_ITERS") ? std::atoi(std::getenv("JOINT_ITERS")) : 10;
    if (jointWarmup < 0 || jointIters < 1) return 2;
    int* barrierToken = nullptr;
    check(cudaMalloc(&barrierToken, sizeof(int)), "joint barrier allocation");
    auto sample = [&](const char* mode) -> float {
      check(cudaMemsetAsync(barrierToken, 0, sizeof(int), stream), "joint barrier clear");
      check(ncclAllReduce(barrierToken, barrierToken, 1, ncclInt32, ncclSum,
                          comm, stream), "joint barrier");
      check(cudaDeviceSynchronize(), "joint pre-sync");
      auto begin = std::chrono::steady_clock::now();
      if (!std::strcmp(mode, "compute") || !std::strcmp(mode, "serial")) {
        joint->launch();
        if (!std::strcmp(mode, "serial")) joint->sync();
      }
      if (std::strcmp(mode, "compute")) run();
      if (!std::strcmp(mode, "joint")) joint->launch();
      check(cudaDeviceSynchronize(), "joint completion");
      return std::chrono::duration<float, std::milli>(
          std::chrono::steady_clock::now() - begin).count();
    };
    for (int i = 0; i < jointWarmup; ++i) {
      sample("compute"); sample("comm"); sample("serial"); sample("joint");
    }
    for (int i = 0; i < jointIters; ++i) {
      jointCompute.push_back(sample("compute"));
      jointComm.push_back(sample("comm"));
      jointSerial.push_back(sample("serial"));
      jointJoint.push_back(sample("joint"));
    }
    check(cudaFree(barrierToken), "joint barrier free");
  }
  std::vector<uint16_t> output(outputCount);
  check(cudaMemcpy(output.data(), deviceOutput, output.size() * sizeof(uint16_t),
                   cudaMemcpyDeviceToHost), "copy output");
  bool correct = true;
  size_t checkedCount = 0;
  int rankSum = world * (world + 1) / 2;
  for (size_t i = 0; i < outputCount; ++i) {
    if (pattern == "allbits" && op == "allreduce") {
      float sum = bf16ToFloat(uint16_t((i + 101u * rank) & 0xffffu));
      for (int peer = 0; peer < world; ++peer)
        if (peer != rank)
          sum += bf16ToFloat(uint16_t((i + 101u * peer) & 0xffffu));
      // CUDA and host may canonicalize NaN payloads differently. Validate
      // every non-NaN value here and compare the full hash to same-fork Raw.
      if (!std::isnan(sum)) {
        ++checkedCount;
        if (output[i] != floatToBf16(sum)) { correct = false; break; }
      }
      continue;
    }
    if (pattern == "allbits" && (op == "allgather" || op == "alltoall")) {
      size_t sourceRank = i / count;
      size_t sourceIndex = op == "allgather" ? i % count :
                           size_t(rank) * count + i % count;
      uint16_t wantBits = uint16_t((sourceIndex + 101u * sourceRank) & 0xffffu);
      ++checkedCount;
      if (output[i] != wantBits) { correct = false; break; }
      continue;
    }
    if (pattern == "uniform") {
      size_t sourceRank = i / count;
      size_t sourceIndex = op == "allgather" ? i % count :
                           size_t(rank) * count + i % count;
      ++checkedCount;
      if (output[i] != uniformBf16(int(sourceRank), sourceIndex)) {
        correct = false;
        break;
      }
      continue;
    }
    int want;
    if (op == "allgather")
      want = int(i / count) + 1 + (pattern == "varying" ? int((i % count) % 7) : 0);
    else if (op == "alltoall")
      want = (int(i / count) * world + rank) % 64 +
             (pattern == "varying" ? int((i % count) % 7) : 0);
    else if (op == "reducescatter")
      want = rankSum + (pattern == "varying" ? world * int(((size_t(rank) * count + i) % 7)) : 0);
    else
      want = rankSum + (pattern == "varying" ? world * int(i % 7) : 0);
    ++checkedCount;
    if (output[i] != bf16(want)) { correct = false; break; }
  }
  uint64_t hash = 14695981039346656037ull;
  const unsigned char* bytes = reinterpret_cast<const unsigned char*>(output.data());
  for (size_t i = 0; i < output.size() * sizeof(uint16_t); ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ull;
  }
  std::vector<float> sortedGpuMs = gpuMs;
  std::vector<float> sortedHostMs = hostMs;
  std::sort(sortedGpuMs.begin(), sortedGpuMs.end());
  std::sort(sortedHostMs.begin(), sortedHostMs.end());
  std::ofstream file(outputPath, std::ios::trunc);
  file << "{\"rank\":" << rank << ",\"operation\":\"" << op
       << "\",\"pattern\":\"" << pattern << "\",\"count\":" << count
       << ",\"two_shot_requested\":" << (twoShot ? "true" : "false")
       << ",\"two_shot_used\":" << (useTwoShot ? "true" : "false")
       << ",\"two_shot_ag\":\"" << (twoShotRingAg ? "ring" : "p2p") << "\""
       << ",\"two_shot_tail_count\":" << (useTwoShot ? twoShotTailCount : 0)
       << ",\"two_shot_preencoded_requested\":" << (preencodedRequested ? "true" : "false")
       << ",\"two_shot_phase2_wire_mode\":\""
       << (phase2WireMode == 1 ? "preencoded" : phase2WireMode == 2 ? "raw" : "existing")
       << "\""
       << ",\"correct\":" << (correct ? "true" : "false")
       << ",\"checked_count\":" << checkedCount
       << ",\"output_hash\":" << hash
       << ",\"gpu_total_bytes\":" << totalDeviceBytes
       << ",\"gpu_free_before_comm_bytes\":" << freeBeforeComm
       << ",\"gpu_free_after_comm_bytes\":" << freeAfterComm
       << ",\"gpu_free_after_warmup_bytes\":" << freeAfterWarmup
       << ",\"gpu_median_ms\":" << sortedGpuMs[sortedGpuMs.size()/2]
       << ",\"host_median_ms\":" << sortedHostMs[sortedHostMs.size()/2]
       << ",\"gpu_samples_ms\":[";
  for (size_t i = 0; i < gpuMs.size(); ++i) file << (i ? "," : "") << gpuMs[i];
  file << "],\"host_samples_ms\":[";
  for (size_t i = 0; i < hostMs.size(); ++i) file << (i ? "," : "") << hostMs[i];
  file << "]";
  if (joint) {
    file << ",\"joint_samples_ms\":{";
    auto writeSamples = [&](const char* mode, const std::vector<float>& values, bool first) {
      file << (first ? "" : ",") << "\"" << mode << "\":[";
      for (size_t i = 0; i < values.size(); ++i) file << (i ? "," : "") << values[i];
      file << "]";
    };
    writeSamples("compute", jointCompute, true);
    writeSamples("comm", jointComm, false);
    writeSamples("serial", jointSerial, false);
    writeSamples("joint", jointJoint, false);
    file << "}";
  }
  file << "}\n";
  file.close();
  printf("rank=%d operation=%s count=%zu correct=%d gpu_median_ms=%f\n",
         rank, op.c_str(), count, correct, sortedGpuMs[sortedGpuMs.size()/2]);
  check(cudaEventDestroy(start), "destroy start");
  check(cudaEventDestroy(stop), "destroy stop");
  check(cudaStreamDestroy(stream), "destroy stream");
  check(cudaFree(deviceOutput), "free output");
  check(cudaFree(deviceInput), "free input");
  check(ncclCommDestroy(comm), "destroy comm");
  return correct ? 0 : 1;
}
