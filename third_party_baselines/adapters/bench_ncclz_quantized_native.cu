#include "ncclz_quantized.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "joint_workload.h"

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

// Deterministic 24-bit integer symbols remain exactly representable through
// the benchmark's binary step (0.125), while their three low bytes have high
// entropy. AllGather can verify every received symbol without a reference run.
static uint32_t entropySymbol(int sourceRank, size_t index) {
  uint32_t x = uint32_t(index) ^ (uint32_t(sourceRank + 1) * 0x9e3779b9u);
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x & 0x00ffffffu;
}

int main(int argc, char** argv) {
  if (argc != 10) {
    fprintf(stderr, "usage: bench_ncclz_quantized_native RANK ELEMENTS ID_FILE OUT_FILE WORLD DEVICE OP PATTERN float32\n");
    return 2;
  }
  int rank = std::atoi(argv[1]);
  size_t count = std::strtoull(argv[2], nullptr, 10);
  std::string idPath = argv[3], outputPath = argv[4];
  int world = std::atoi(argv[5]), device = std::atoi(argv[6]);
  std::string op = argv[7], pattern = argv[8];
  if (world < 2 || world > 16 || rank < 0 || rank >= world || !count ||
      count > (op == "allreduce" ? (1ull << 27) : (1ull << 25)) ||
      std::string(argv[9]) != "float32" ||
      (op != "allreduce" && op != "allgather" && op != "reducescatter" && op != "alltoall") ||
      (pattern != "constant" && pattern != "varying" && pattern != "nearby" &&
       pattern != "entropy" &&
       pattern != "overflow" && pattern != "nan" && pattern != "mixed") ||
      (pattern == "entropy" && op != "allgather") ||
      ((pattern == "overflow" || pattern == "mixed") &&
       op != "allreduce" && op != "reducescatter")) return 2;
  float step = 0.125f;
  if (const char* value = std::getenv("NCCLZ_QUANT_STEP")) step = std::strtof(value, nullptr);
  if (!std::isfinite(step) || step <= 0) return 2;
  if (pattern == "entropy" && step != 0.125f) return 2;
  check(cudaSetDevice(device), "cudaSetDevice");

  ncclUniqueId id;
  if (rank == 0) {
    check(ncclGetUniqueId(&id), "ncclGetUniqueId");
    std::string temporary = idPath + ".tmp";
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(&id), sizeof(id));
    file.close();
    if (!file || std::rename(temporary.c_str(), idPath.c_str())) return 3;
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
  ncclzQuantizedOp operation = op == "allreduce" ? NCCLZ_QUANT_ALLREDUCE :
                               op == "allgather" ? NCCLZ_QUANT_ALLGATHER :
                               op == "reducescatter" ? NCCLZ_QUANT_REDUCESCATTER :
                               NCCLZ_QUANT_ALLTOALL;
  size_t inputCount = (op == "reducescatter" || op == "alltoall") ? count * world : count;
  size_t outputCount = (op == "allgather" || op == "alltoall") ? count * world : count;
  std::vector<float> input(inputCount, float(rank + 1));
  if (op == "alltoall")
    for (int peer = 0; peer < world; ++peer)
      std::fill(input.begin() + size_t(peer) * count,
                input.begin() + size_t(peer + 1) * count,
                float(rank * world + peer));
  for (size_t i = 0; i < inputCount; ++i) {
    if (pattern == "varying") input[i] += float((op == "alltoall" ? i % count : i) % 7);
    if (pattern == "nearby") input[i] += float((op == "alltoall" ? i % count : i) % 7) * 0.0001f;
    if (pattern == "entropy") input[i] = float(entropySymbol(rank, i)) * step;
  }
  if (pattern == "overflow" && rank == 0)
    input[0] = float(std::numeric_limits<int32_t>::max() / world + 1024) * step;
  if (pattern == "nan" && rank == 0) input[0] = std::numeric_limits<float>::quiet_NaN();
  if (pattern == "mixed" && rank == 0) input[0] = std::numeric_limits<float>::quiet_NaN();
  if (pattern == "mixed" && rank == 1)
    input[0] = float(std::numeric_limits<int32_t>::max() / world + 1024) * step;

  float *deviceInput, *deviceOutput;
  ncclzQuantizedWorkspace workspace;
  check(cudaMalloc(&deviceInput, inputCount * sizeof(float)), "cudaMalloc input");
  check(cudaMalloc(&deviceOutput, outputCount * sizeof(float)), "cudaMalloc output");
  check(cudaMalloc(&workspace.input, inputCount * sizeof(int32_t)), "cudaMalloc q input");
  check(cudaMalloc(&workspace.output, outputCount * sizeof(int32_t)), "cudaMalloc q output");
  check(cudaMalloc(&workspace.status, 2 * sizeof(int32_t)), "cudaMalloc status");
  cudaStream_t stream;
  check(cudaStreamCreate(&stream), "cudaStreamCreate");
  check(cudaMemcpyAsync(deviceInput, input.data(), inputCount * sizeof(float),
                        cudaMemcpyHostToDevice, stream), "copy input");
  check(cudaStreamSynchronize(stream), "input ready");
  auto run = [&]() {
    check(ncclzQuantizedRun(operation, deviceInput, deviceOutput, count,
                            step, workspace, comm, stream), "ncclzQuantizedRun");
  };
  const char* jointLibrary = std::getenv("JOINT_CORUN_LIB");
  std::unique_ptr<JointWorkload> joint;
  if (jointLibrary && *jointLibrary) joint.reset(new JointWorkload(jointLibrary));
  for (int i = 0; i < 10; ++i) {
    run();
    check(cudaStreamSynchronize(stream), "warmup sync");
  }
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event start");
  check(cudaEventCreate(&stop), "event stop");
  std::vector<float> gpuMs, hostMs;
  for (int i = 0; i < 30; ++i) {
    auto hostStart = std::chrono::steady_clock::now();
    check(cudaEventRecord(start, stream), "event start record");
    run();
    check(cudaEventRecord(stop, stream), "event stop record");
    check(cudaEventSynchronize(stop), "event stop sync");
    auto hostStop = std::chrono::steady_clock::now();
    float elapsed;
    check(cudaEventElapsedTime(&elapsed, start, stop), "event elapsed");
    gpuMs.push_back(elapsed);
    hostMs.push_back(std::chrono::duration<double, std::milli>(hostStop - hostStart).count());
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
  int32_t status;
  std::vector<float> result(outputCount);
  check(cudaMemcpy(&status, workspace.status, sizeof(status), cudaMemcpyDeviceToHost), "copy status");
  check(cudaMemcpy(result.data(), deviceOutput, outputCount * sizeof(float),
                   cudaMemcpyDeviceToHost), "copy output");
  int expectedStatus = pattern == "overflow" ? 2 : pattern == "nan" ? 1 :
                       pattern == "mixed" ? 3 : 0;
  bool correct = status == expectedStatus;
  for (size_t i = 0; expectedStatus == 0 && i < outputCount; ++i) {
    float want = op == "allgather" ? float(i / count + 1) :
                 op == "alltoall" ? float((i / count) * world + rank) :
                 float(world * (world + 1) / 2);
    if (pattern == "varying")
      want += op == "allreduce" ? float(world * (i % 7)) :
              op == "reducescatter" ? float(world * ((rank * count + i) % 7)) :
              float((i % count) % 7);
    if (pattern == "entropy")
      want = float(entropySymbol(int(i / count), i % count)) * step;
    if (result[i] != want) { correct = false; break; }
  }
  uint64_t hash = 14695981039346656037ull;
  const unsigned char* bytes = reinterpret_cast<const unsigned char*>(result.data());
  for (size_t i = 0; i < outputCount * sizeof(float); ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ull;
  }
  auto median = [](std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
  };
  std::ofstream output(outputPath, std::ios::trunc);
  output << "{\"rank\":" << rank << ",\"operation\":\"" << op
         << "\",\"pattern\":\"" << pattern << "\",\"count\":" << count
         << ",\"step\":" << step << ",\"status\":" << status
         << ",\"output_valid\":" << (expectedStatus == 0 ? "true" : "false")
         << ",\"correct\":" << (correct ? "true" : "false")
         << ",\"output_hash\":" << hash
         << ",\"gpu_median_ms\":" << median(gpuMs)
         << ",\"host_median_ms\":" << median(hostMs)
         << ",\"gpu_samples_ms\":[";
  for (size_t i = 0; i < gpuMs.size(); ++i) output << (i ? "," : "") << gpuMs[i];
  output << "],\"host_samples_ms\":[";
  for (size_t i = 0; i < hostMs.size(); ++i) output << (i ? "," : "") << hostMs[i];
  output << "]";
  if (joint) {
    output << ",\"joint_samples_ms\":{";
    auto writeSamples = [&](const char* mode, const std::vector<float>& values, bool first) {
      output << (first ? "" : ",") << "\"" << mode << "\":[";
      for (size_t i = 0; i < values.size(); ++i) output << (i ? "," : "") << values[i];
      output << "]";
    };
    writeSamples("compute", jointCompute, true);
    writeSamples("comm", jointComm, false);
    writeSamples("serial", jointSerial, false);
    writeSamples("joint", jointJoint, false);
    output << "}";
  }
  output << "}\n";
  output.close();
  printf("rank=%d operation=%s count=%zu status=%d correct=%d gpu_median_ms=%f host_median_ms=%f\n",
         rank, op.c_str(), count, status, correct, median(gpuMs), median(hostMs));
  check(cudaEventDestroy(start), "event destroy start");
  check(cudaEventDestroy(stop), "event destroy stop");
  check(cudaStreamDestroy(stream), "stream destroy");
  check(cudaFree(workspace.status), "free status");
  check(cudaFree(workspace.output), "free q output");
  check(cudaFree(workspace.input), "free q input");
  check(cudaFree(deviceOutput), "free output");
  check(cudaFree(deviceInput), "free input");
  check(ncclCommDestroy(comm), "ncclCommDestroy");
  return correct ? 0 : 1;
}
