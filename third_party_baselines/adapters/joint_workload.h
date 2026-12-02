#pragma once

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

// The original joint benchmark's 256 MiB FP32 vector update, repeated 64 times.
// Load the exact original kernel from a library built in this workspace.
struct JointWorkload {
  using Launch = int (*)(int, float*, const float*, const float*, size_t,
                         int, int, cudaStream_t);
  using Fill = int (*)(float*, size_t, int, int, cudaStream_t);
  static constexpr size_t kElements = (256ull << 20) / sizeof(float);
  void* library = nullptr;
  Launch launch_fn = nullptr;
  Fill fill_fn = nullptr;
  float *a = nullptr, *b = nullptr, *out = nullptr;
  cudaStream_t stream = nullptr;

  explicit JointWorkload(const char* path) {
    library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) { std::fprintf(stderr, "joint dlopen: %s\n", dlerror()); std::exit(1); }
    launch_fn = reinterpret_cast<Launch>(dlsym(library, "corunLaunchWorkload"));
    if (!launch_fn) { std::fprintf(stderr, "joint dlsym: %s\n", dlerror()); std::exit(1); }
    fill_fn = reinterpret_cast<Fill>(dlsym(library, "corunFillInput"));
    if (!fill_fn) { std::fprintf(stderr, "joint fill dlsym: %s\n", dlerror()); std::exit(1); }
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&a, kElements * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&b, kElements * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&out, kElements * sizeof(float)) != cudaSuccess ||
        fill_fn(a, kElements, 17, 0, stream) != int(cudaSuccess) ||
        fill_fn(b, kElements, 19, 0, stream) != int(cudaSuccess) ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      std::fprintf(stderr, "joint workload allocation/initialization failed\n");
      std::exit(1);
    }
  }

  void launch() const {
    const int result = launch_fn(1, out, a, b, kElements, 256, 64, stream);
    if (result != int(cudaSuccess)) {
      std::fprintf(stderr, "joint workload launch failed: %s\n",
                   cudaGetErrorString(cudaError_t(result)));
      std::exit(1);
    }
  }

  void sync() const {
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      std::fprintf(stderr, "joint workload synchronization failed\n");
      std::exit(1);
    }
  }

  ~JointWorkload() {
    if (out) cudaFree(out);
    if (b) cudaFree(b);
    if (a) cudaFree(a);
    if (stream) cudaStreamDestroy(stream);
    if (library) dlclose(library);
  }
};
