#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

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
  size_t twoShotCoreCount = count / size_t(world) * size_t(world);
  size_t twoShotTailCount = count - twoShotCoreCount;
  bool useTwoShot = twoShot && count / size_t(world) >= 4096;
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
      count > (1ull << 25) || std::string(argv[9]) != "bfloat16" ||
      (op != "allreduce" && op != "allgather" && op != "reducescatter" && op != "alltoall") ||
      (pattern != "constant" && pattern != "varying") ||
      (twoShot && op != "allreduce")) return 2;
  check(cudaSetDevice(device), "cudaSetDevice");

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
  size_t inputCount = (op == "reducescatter" || op == "alltoall") ? count * world : count;
  size_t outputCount = (op == "allgather" || op == "alltoall") ? count * world : count;
  std::vector<uint16_t> input(inputCount);
  for (size_t i = 0; i < inputCount; ++i) {
    int base = op == "alltoall" ? (rank * world + int(i / count)) % 64 : rank + 1;
    input[i] = bf16(base + (pattern == "varying" ? int((op == "alltoall" ? i % count : i) % 7) : 0));
  }
  uint16_t *deviceInput, *deviceOutput;
  check(cudaMalloc(&deviceInput, inputCount * sizeof(uint16_t)), "cudaMalloc input");
  check(cudaMalloc(&deviceOutput, outputCount * sizeof(uint16_t)), "cudaMalloc output");
  cudaStream_t stream;
  check(cudaStreamCreate(&stream), "cudaStreamCreate");
  check(cudaMemcpyAsync(deviceInput, input.data(), input.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, stream), "copy input");
  check(cudaStreamSynchronize(stream), "input ready");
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
  for (int i = 0; i < warmupCount; ++i) {
    run();
    check(cudaStreamSynchronize(stream), "warmup sync");
  }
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
  std::vector<uint16_t> output(outputCount);
  check(cudaMemcpy(output.data(), deviceOutput, output.size() * sizeof(uint16_t),
                   cudaMemcpyDeviceToHost), "copy output");
  bool correct = true;
  int rankSum = world * (world + 1) / 2;
  for (size_t i = 0; i < outputCount; ++i) {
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
       << ",\"correct\":" << (correct ? "true" : "false")
       << ",\"output_hash\":" << hash
       << ",\"gpu_median_ms\":" << sortedGpuMs[sortedGpuMs.size()/2]
       << ",\"host_median_ms\":" << sortedHostMs[sortedHostMs.size()/2]
       << ",\"gpu_samples_ms\":[";
  for (size_t i = 0; i < gpuMs.size(); ++i) file << (i ? "," : "") << gpuMs[i];
  file << "],\"host_samples_ms\":[";
  for (size_t i = 0; i < hostMs.size(); ++i) file << (i ? "," : "") << hostMs[i];
  file << "]}\n";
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
