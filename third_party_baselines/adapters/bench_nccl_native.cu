#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static void check(cudaError_t result, const char* where) {
  if (result != cudaSuccess) { fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(result)); exit(1); }
}
static void check(ncclResult_t result, const char* where) {
  if (result != ncclSuccess) { fprintf(stderr, "%s: %s\n", where, ncclGetErrorString(result)); exit(1); }
}

int main(int argc, char** argv) {
  if (argc < 5 || argc > 10) {
    fprintf(stderr, "usage: bench_nccl_native RANK ELEMENTS UNIQUE_ID_FILE OUTPUT_FILE [WORLD] [DEVICE] [allreduce|allgather|reducescatter|alltoall] [constant|varying|nearby] [float32|int32]\n");
    return 2;
  }
  int rank = atoi(argv[1]);
  int world = argc >= 6 ? atoi(argv[5]) : 2;
  int device = argc >= 7 ? atoi(argv[6]) : 0;
  std::string operation = argc >= 8 ? argv[7] : "allreduce";
  std::string pattern = argc >= 9 ? argv[8] : "constant";
  std::string dtype = argc == 10 ? argv[9] : "float32";
  size_t n = strtoull(argv[2], nullptr, 10);
  if (world < 1 || world > 16 || rank < 0 || rank >= world || !n || n > (1ull << 28) ||
      (operation != "allreduce" && operation != "allgather" && operation != "reducescatter" && operation != "alltoall") ||
      (pattern != "constant" && pattern != "varying" && pattern != "nearby") ||
      (dtype != "float32" && dtype != "int32")) return 2;
  std::string id_path = argv[3];
  std::string output_path = argv[4];
  check(cudaSetDevice(device), "cudaSetDevice");
  ncclUniqueId id;
  if (rank == 0) {
    check(ncclGetUniqueId(&id), "ncclGetUniqueId");
    std::string temporary = id_path + ".tmp";
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(&id), sizeof(id));
    file.close();
    if (!file || std::rename(temporary.c_str(), id_path.c_str())) return 3;
  } else {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (true) {
      std::ifstream file(id_path, std::ios::binary);
      if (file.read(reinterpret_cast<char*>(&id), sizeof(id))) break;
      if (std::chrono::steady_clock::now() > deadline) return 4;
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
  }
  ncclComm_t comm;
  check(ncclCommInitRank(&comm, world, id, rank), "ncclCommInitRank");
  size_t input_count = (operation == "reducescatter" || operation == "alltoall") ? n * world : n;
  size_t output_count = (operation == "allgather" || operation == "alltoall") ? n * world : n;
  std::vector<float> input(input_count, float(rank + 1));
  if (operation == "alltoall")
    for (int peer = 0; peer < world; ++peer)
      std::fill(input.begin() + peer*n, input.begin() + (peer+1)*n, float(rank*world + peer));
  float pattern_step = pattern == "nearby" ? 0.0001f : 1.0f;
  if (pattern != "constant")
    for (size_t i = 0; i < input_count; ++i)
      input[i] += float((operation == "alltoall" ? i % n : i) % 7) * pattern_step;
  std::vector<int32_t> integer_input;
  if (dtype == "int32") {
    integer_input.reserve(input_count);
    for (float value : input) integer_input.push_back(int32_t(value));
  }
  ncclDataType_t nccl_dtype = dtype == "int32" ? ncclInt32 : ncclFloat;
  float *device_input, *device_output;
  check(cudaMalloc(&device_input, input_count * sizeof(float)), "cudaMalloc input");
  check(cudaMalloc(&device_output, output_count * sizeof(float)), "cudaMalloc output");
  cudaStream_t stream;
  check(cudaStreamCreate(&stream), "cudaStreamCreate");
  check(cudaMemcpyAsync(device_input,
                        dtype == "int32" ? static_cast<const void*>(integer_input.data()) :
                                           static_cast<const void*>(input.data()),
                        input_count * sizeof(float),
                        cudaMemcpyHostToDevice, stream), "copy input");
  check(cudaStreamSynchronize(stream), "input ready");
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event start");
  check(cudaEventCreate(&stop), "event stop");
  auto run = [&]() {
    if (operation == "alltoall") {
      check(ncclGroupStart(), "alltoall group start");
      for (int peer = 0; peer < world; ++peer) {
        check(ncclSend(device_input + peer*n, n, nccl_dtype, peer, comm, stream), "alltoall send");
        check(ncclRecv(device_output + peer*n, n, nccl_dtype, peer, comm, stream), "alltoall recv");
      }
      check(ncclGroupEnd(), "alltoall group end");
    } else if (operation == "allgather")
      check(ncclAllGather(device_input, device_output, n, nccl_dtype, comm, stream), "allgather");
    else if (operation == "reducescatter")
      check(ncclReduceScatter(device_input, device_output, n, nccl_dtype, ncclSum, comm, stream), "reducescatter");
    else
      check(ncclAllReduce(device_input, device_output, n, nccl_dtype, ncclSum, comm, stream), "allreduce");
  };
  for (int i = 0; i < 10; ++i) {
    run();
    check(cudaStreamSynchronize(stream), "warmup sync");
  }
  std::vector<float> gpu_ms, host_ms;
  for (int i = 0; i < 30; ++i) {
    auto host_start = std::chrono::steady_clock::now();
    check(cudaEventRecord(start, stream), "record start");
    run();
    check(cudaEventRecord(stop, stream), "record stop");
    check(cudaEventSynchronize(stop), "sync stop");
    auto host_stop = std::chrono::steady_clock::now();
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    gpu_ms.push_back(ms);
    host_ms.push_back(std::chrono::duration<double, std::milli>(host_stop - host_start).count());
  }
  std::vector<float> result(output_count);
  std::vector<int32_t> integer_result(dtype == "int32" ? output_count : 0);
  check(cudaMemcpy(dtype == "int32" ? static_cast<void*>(integer_result.data()) :
                                     static_cast<void*>(result.data()),
                   device_output, output_count * sizeof(float), cudaMemcpyDeviceToHost), "copy output");
  bool correct = true;
  float expected = float(world * (world + 1) / 2);
  for (size_t i = 0; i < output_count; ++i) {
    float want = operation == "allgather" ? float(i / n + 1) :
                 operation == "alltoall" ? float((i / n)*world + rank) : expected;
    if (pattern != "constant")
      want += pattern_step * (operation == "allreduce" ? float(world * (i % 7)) :
              operation == "reducescatter" ? float(world * ((rank*n+i) % 7)) :
              float((i % n) % 7));
    float tolerance = pattern == "nearby" &&
                      (operation == "allreduce" || operation == "reducescatter")
                          ? 5e-4f : (pattern == "nearby" ? 4e-5f : 1e-6f);
    bool match = dtype == "int32" ? integer_result[i] == int32_t(want) :
                                   std::fabs(result[i] - want) <= tolerance;
    if (!match) {
      correct = false;
      break;
    }
  }
  // Compare this byte-exact fingerprint against pristine NCCL for lossless
  // frame modes; the numerical check above is only a sanity bound.
  uint64_t output_hash = 14695981039346656037ull;
  const unsigned char* result_bytes = reinterpret_cast<const unsigned char*>(
      dtype == "int32" ? static_cast<const void*>(integer_result.data()) :
                         static_cast<const void*>(result.data()));
  for (size_t i = 0; i < output_count * sizeof(float); ++i) {
    output_hash ^= result_bytes[i];
    output_hash *= 1099511628211ull;
  }
  auto median = [](std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
  };
  std::ofstream output(output_path, std::ios::trunc);
  output << "{\"rank\":" << rank << ",\"elements\":" << n
         << ",\"operation\":\"" << operation << "\",\"pattern\":\"" << pattern << "\""
         << ",\"dtype\":\"" << dtype << "\""
         << ",\"correct\":" << (correct ? "true" : "false")
         << ",\"output_hash\":" << output_hash
         << ",\"gpu_median_ms\":" << median(gpu_ms)
         << ",\"host_median_ms\":" << median(host_ms)
         << ",\"gpu_samples_ms\":[";
  for (size_t i = 0; i < gpu_ms.size(); ++i) output << (i ? "," : "") << gpu_ms[i];
  output << "],\"host_samples_ms\":[";
  for (size_t i = 0; i < host_ms.size(); ++i) output << (i ? "," : "") << host_ms[i];
  output << "]}\n";
  output.close();
  printf("rank=%d operation=%s elements=%zu correct=%d gpu_median_ms=%f host_median_ms=%f\n",
         rank, operation.c_str(), n, correct, median(gpu_ms), median(host_ms));
  check(cudaEventDestroy(start), "destroy start");
  check(cudaEventDestroy(stop), "destroy stop");
  check(cudaStreamDestroy(stream), "destroy stream");
  check(cudaFree(device_input), "free input");
  check(cudaFree(device_output), "free output");
  check(ncclCommDestroy(comm), "destroy comm");
  return correct ? 0 : 1;
}
