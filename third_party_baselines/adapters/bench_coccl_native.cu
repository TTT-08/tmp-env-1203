// Complete-call COCCL comparison on the reserved two-node A800 pair.
// Links the read-only newer COCCL build; all outputs stay in this workspace.
#define main coccl_reference_main
#include "coccl_collective_correctness.cu"
#undef main

#include <chrono>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <memory>
#include <openssl/evp.h>
#include "joint_workload.h"

// Optional validation outside the timed region. Copy in small slabs so large
// inputs do not require a second host-sized allocation on every MPI rank.
template <typename T> std::string inputSha256(const T* deviceData, size_t count) {
  EVP_MD_CTX* context = EVP_MD_CTX_new();
  if (!context || EVP_DigestInit_ex(context, EVP_sha256(), nullptr) != 1)
    throw std::runtime_error("SHA256 initialization failed");
  std::vector<unsigned char> slab(1 << 20);
  const unsigned char* bytes = reinterpret_cast<const unsigned char*>(deviceData);
  const size_t totalBytes = count * sizeof(T);
  for (size_t offset = 0; offset < totalBytes; offset += slab.size()) {
    const size_t length = std::min(slab.size(), totalBytes - offset);
    CUDACHECK(cudaMemcpy(slab.data(), bytes + offset, length, cudaMemcpyDeviceToHost));
    if (EVP_DigestUpdate(context, slab.data(), length) != 1)
      throw std::runtime_error("SHA256 update failed");
  }
  std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
  unsigned digestBytes = 0;
  if (EVP_DigestFinal_ex(context, digest.data(), &digestBytes) != 1 ||
      digestBytes != 32)
    throw std::runtime_error("SHA256 finalization failed");
  EVP_MD_CTX_free(context);
  char result[65];
  for (unsigned i = 0; i < digestBytes; ++i)
    snprintf(result + 2 * i, 3, "%02x", digest[i]);
  return std::string(result, 64);
}

template <typename T> __device__ T deviceCast(float value);
template <> __device__ float deviceCast<float>(float value) { return value; }
template <> __device__ __nv_bfloat16 deviceCast<__nv_bfloat16>(float value) {
  return __float2bfloat16(value);
}
template <typename T> __device__ float deviceFloat(T value);
template <> __device__ float deviceFloat<float>(float value) { return value; }
template <> __device__ float deviceFloat<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename T>
__global__ void fillInput(T* data, size_t count, int rank, int pattern,
                          size_t peerCount, int world) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(gridDim.x) * blockDim.x) {
    float value = pattern == 4 ?
                      float(rank * world + int(i / peerCount)) +
                          float((i % peerCount) % 7) :
                  pattern == 3 ?
                      float((rank * world + int(i / peerCount)) % 64) +
                          float((i % peerCount) % 7) :
                  pattern == 2 ? float(rank + 1) + float(i % 7) :
                                 cocclPaperValue(i, rank, 20260930u, pattern);
    data[i] = deviceCast<T>(value);
  }
}

template <typename T>
__global__ void compareOutput(const T* native, const T* compressed,
                              size_t count, double* sums,
                              unsigned long long* mismatch) {
  __shared__ double error[256], reference[256];
  __shared__ unsigned long long different[256];
  const int lane = threadIdx.x;
  double e = 0, r = 0;
  unsigned long long d = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + lane;
       i < count; i += size_t(gridDim.x) * blockDim.x) {
    const float a = deviceFloat<T>(native[i]);
    const float b = deviceFloat<T>(compressed[i]);
    if (!isfinite(b)) { ++d; continue; }
    const double diff = double(a) - double(b);
    e += diff * diff;
    r += double(a) * double(a);
    d += a != b;
  }
  error[lane] = e;
  reference[lane] = r;
  different[lane] = d;
  __syncthreads();
  for (int step = blockDim.x / 2; step; step >>= 1) {
    if (lane < step) {
      error[lane] += error[lane + step];
      reference[lane] += reference[lane + step];
      different[lane] += different[lane + step];
    }
    __syncthreads();
  }
  if (lane == 0) {
    atomicAdd(&sums[0], error[0]);
    atomicAdd(&sums[1], reference[0]);
    atomicAdd(mismatch, different[0]);
  }
}

template <typename T>
int runTyped(Operation operation, ncclDataType_t datatype, const char* opName,
             const char* codec, const char* dtype, size_t count, int pattern,
             int warmup, int iterations, bool measureNative,
             int rank, int world, ncclComm_t comm) {
  const size_t inputCount = (operation == Operation::AllToAll ||
                             operation == Operation::ReduceScatterTwoShot)
                                ? count * size_t(world) : count;
  const size_t outputCount = (operation == Operation::AllToAll ||
                              operation == Operation::AllGather)
                                 ? count * size_t(world) : count;
  T *input = nullptr, *native = nullptr, *compressed = nullptr;
  CUDACHECK(cudaMalloc(&input, inputCount * sizeof(T)));
  CUDACHECK(cudaMalloc(&native, outputCount * sizeof(T)));
  CUDACHECK(cudaMalloc(&compressed, outputCount * sizeof(T)));
  cudaStream_t stream;
  CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  fillInput<<<std::min<size_t>(1024, (inputCount + 255) / 256), 256, 0, stream>>>
      (input, inputCount, rank, pattern, count, world);
  CUDACHECK(cudaStreamSynchronize(stream));
  const char* jointLibrary = std::getenv("JOINT_CORUN_LIB");
  std::unique_ptr<JointWorkload> joint;
  if (jointLibrary && *jointLibrary) joint.reset(new JointWorkload(jointLibrary));
  if (const char* verifyInput = std::getenv("COCCL_INPUT_SHA256")) {
    if (!strcmp(verifyInput, "1")) {
      const std::string digest = inputSha256(input, inputCount);
      printf("COCCL_INPUT_SHA256 rank=%d bytes=%zu sha256=%s\n", rank,
             inputCount * sizeof(T), digest.c_str());
      fflush(stdout);
    }
  }

  for (int i = 0; i < warmup; ++i) {
    runNative(operation, input, native, datatype, comm, stream, rank, world,
              inputCount);
    runCompressed(operation, input, compressed, datatype, comm, stream, rank,
                  world, inputCount, false);
    CUDACHECK(cudaStreamSynchronize(stream));
  }

  runNative(operation, input, native, datatype, comm, stream, rank, world,
            inputCount);
  runCompressed(operation, input, compressed, datatype, comm, stream, rank,
                world, inputCount, false);
  CUDACHECK(cudaStreamSynchronize(stream));
  double* deviceSums = nullptr;
  unsigned long long* deviceMismatch = nullptr;
  CUDACHECK(cudaMalloc(&deviceSums, 2 * sizeof(double)));
  CUDACHECK(cudaMalloc(&deviceMismatch, sizeof(unsigned long long)));
  CUDACHECK(cudaMemset(deviceSums, 0, 2 * sizeof(double)));
  CUDACHECK(cudaMemset(deviceMismatch, 0, sizeof(unsigned long long)));
  compareOutput<<<std::min<size_t>(1024, (outputCount + 255) / 256), 256>>>
      (native, compressed, outputCount, deviceSums, deviceMismatch);
  CUDACHECK(cudaDeviceSynchronize());
  double sums[2];
  unsigned long long mismatch;
  CUDACHECK(cudaMemcpy(sums, deviceSums, sizeof(sums), cudaMemcpyDeviceToHost));
  CUDACHECK(cudaMemcpy(&mismatch, deviceMismatch, sizeof(mismatch),
                       cudaMemcpyDeviceToHost));
  const double relative = sqrt(sums[0] / std::max(sums[1], 1e-30));
  const bool exact = (!strcmp(codec, "dietgpu") &&
                      (operation == Operation::AllToAll ||
                       operation == Operation::AllGather));
  const bool valid = std::isfinite(relative) &&
                     (exact ? mismatch == 0 : relative <
                         (!strcmp(codec, "sdp4bit") ? 0.20 : 0.01));
  int allValid = valid ? 1 : 0;
  MPICHECK(MPI_Allreduce(MPI_IN_PLACE, &allValid, 1, MPI_INT, MPI_MIN,
                         MPI_COMM_WORLD));
  if (!rank) {
    printf("COCCL_VALIDATION op=%s codec=%s dtype=%s exact=%d all_valid=%d relative_l2=%.9g mismatches=%llu\n",
           opName, codec, dtype, int(exact), allValid, relative, mismatch);
    fflush(stdout);
  }
  if (!allValid) return 5;

  auto measure = [&](int iteration, bool nativePath) {
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    const auto start = std::chrono::steady_clock::now();
    if (nativePath)
      runNative(operation, input, native, datatype, comm, stream, rank, world,
                inputCount);
    else
      runCompressed(operation, input, compressed, datatype, comm, stream, rank,
                    world, inputCount, false);
    CUDACHECK(cudaStreamSynchronize(stream));
    const auto stop = std::chrono::steady_clock::now();
    const double local = std::chrono::duration<double, std::milli>(stop-start).count();
    double maximum = 0;
    MPICHECK(MPI_Allreduce(&local, &maximum, 1, MPI_DOUBLE, MPI_MAX,
                           MPI_COMM_WORLD));
    if (!rank) {
      printf("%s op=%s codec=%s dtype=%s count=%zu input_bytes=%zu output_bytes=%zu pattern=%d iteration=%d slowest_rank_ms=%.6f\n",
             nativePath ? "COCCL_NATIVE_SAMPLE" : "COCCL_SAMPLE",
             opName, codec, dtype, count, inputCount*sizeof(T),
             outputCount*sizeof(T), pattern, iteration, maximum);
      fflush(stdout);
    }
  };
  for (int iteration = 0; iteration < iterations; ++iteration) {
    if (measureNative && iteration % 2 == 0) measure(iteration, true);
    measure(iteration, false);
    if (measureNative && iteration % 2 != 0) measure(iteration, true);
  }
  if (joint) {
    const int jointWarmup = std::getenv("JOINT_WARMUP") ? std::atoi(std::getenv("JOINT_WARMUP")) : 3;
    const int jointIters = std::getenv("JOINT_ITERS") ? std::atoi(std::getenv("JOINT_ITERS")) : 10;
    if (jointWarmup < 0 || jointIters < 1) return 2;
    auto jointSample = [&](const char* mode, int iteration, bool emit) {
      MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
      CUDACHECK(cudaDeviceSynchronize());
      const auto begin = std::chrono::steady_clock::now();
      if (!strcmp(mode, "compute") || !strcmp(mode, "serial")) {
        joint->launch();
        if (!strcmp(mode, "serial")) joint->sync();
      }
      if (strcmp(mode, "compute")) {
        runCompressed(operation, input, compressed, datatype, comm, stream,
                      rank, world, inputCount, false);
      }
      if (!strcmp(mode, "joint")) joint->launch();
      CUDACHECK(cudaDeviceSynchronize());
      const double local = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - begin).count();
      double slowest = 0;
      MPICHECK(MPI_Allreduce(&local, &slowest, 1, MPI_DOUBLE, MPI_MAX,
                            MPI_COMM_WORLD));
      if (emit && !rank) {
        printf("COCCL_JOINT_SAMPLE mode=%s iteration=%d slowest_rank_ms=%.6f\n",
               mode, iteration, slowest);
        fflush(stdout);
      }
    };
    const char* modes[] = {"compute", "comm", "serial", "joint"};
    for (int iteration = 0; iteration < jointWarmup; ++iteration)
      for (const char* mode : modes) jointSample(mode, iteration, false);
    for (int iteration = 0; iteration < jointIters; ++iteration)
      for (const char* mode : modes) jointSample(mode, iteration, true);
  }
  CUDACHECK(cudaFree(deviceMismatch));
  CUDACHECK(cudaFree(deviceSums));
  CUDACHECK(cudaFree(compressed));
  CUDACHECK(cudaFree(native));
  CUDACHECK(cudaFree(input));
  CUDACHECK(cudaStreamDestroy(stream));
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 8 && argc != 9) {
    fprintf(stderr, "usage: bench_coccl_native OP CODEC DTYPE COUNT PATTERN WARMUP ITERATIONS [native]\n");
    return 2;
  }
  const std::string opName = argv[1], codec = argv[2], dtype = argv[3],
                    patternName = argv[5];
  const size_t count = std::strtoull(argv[4], nullptr, 10);
  const int warmup = std::atoi(argv[6]), iterations = std::atoi(argv[7]);
  const bool measureNative = argc == 9 && !strcmp(argv[8], "native");
  const int pattern = patternName == "gaussian" ? 1 :
                      patternName == "uniform" ? 0 :
                      patternName == "varying" ? 2 :
                      patternName == "uzip_a2a" ? 3 :
                      patternName == "ncclz_a2a" ? 4 : -1;
  if (count == 0 || count > (1ull << 28) || warmup < 0 || iterations < 1 ||
      pattern < 0 || (codec != "dietgpu" && codec != "sdp4bit") ||
      (dtype != "bfloat16" && dtype != "float32") ||
      (pattern == 3 && (opName != "alltoall" || dtype != "bfloat16")) ||
      (pattern == 4 && (opName != "alltoall" || dtype != "float32")) ||
      (argc == 9 && !measureNative)) return 2;
  Operation operation;
  if (opName == "alltoall") operation = Operation::AllToAll;
  else if (opName == "allreduce") operation = Operation::AllReduceTwoShot;
  else if (opName == "reducescatter") operation = Operation::ReduceScatterTwoShot;
  else if (opName == "allgather") operation = Operation::AllGather;
  else return 2;
  MPICHECK(MPI_Init(&argc, &argv));
  int rank = 0, world = 0;
  MPICHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  MPICHECK(MPI_Comm_size(MPI_COMM_WORLD, &world));
  gWorldRank = rank;
  if (world != 16) return 2;
  MPI_Comm localComm;
  MPICHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                               MPI_INFO_NULL, &localComm));
  int localRank = 0;
  MPICHECK(MPI_Comm_rank(localComm, &localRank));
  CUDACHECK(cudaSetDevice(localRank));
  ncclUniqueId id;
  if (!rank) NCCLCHECK(ncclGetUniqueId(&id));
  MPICHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
  ncclComm_t comm;
  NCCLCHECK(ncclCommInitRank(&comm, world, id, rank));
  int result = dtype == "bfloat16" ?
      runTyped<__nv_bfloat16>(operation, ncclBfloat16, opName.c_str(),
                             codec.c_str(), dtype.c_str(), count, pattern,
                             warmup, iterations, measureNative, rank, world, comm) :
      runTyped<float>(operation, ncclFloat32, opName.c_str(), codec.c_str(),
                      dtype.c_str(), count, pattern, warmup, iterations,
                      measureNative, rank, world, comm);
  NCCLCHECK(ncclCommDestroy(comm));
  MPICHECK(MPI_Comm_free(&localComm));
  MPICHECK(MPI_Finalize());
  return result;
}
