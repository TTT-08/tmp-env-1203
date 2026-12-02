#include <cuda_runtime.h>

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <random>
#include <cstring>

#include "dietgpu/float/GpuFloatCodec.h"

namespace {

void cuda_check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::cerr << what << ": " << cudaGetErrorString(status) << "\n";
    std::exit(2);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const size_t input_bytes = argc > 2 ? std::strtoull(argv[2], nullptr, 10)
                                      : 32ULL * 1024 * 1024;
  if (input_bytes == 0 || input_bytes % sizeof(uint16_t) != 0 ||
      input_bytes > static_cast<size_t>(UINT32_MAX) * sizeof(uint16_t)) {
    std::cerr << "invalid BF16 input size: " << input_bytes << "\n";
    return 2;
  }

  cuda_check(cudaSetDevice(device), "cudaSetDevice");
  cudaStream_t stream{};
  cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");

  const uint32_t elements = static_cast<uint32_t>(input_bytes / 2);
  std::vector<uint16_t> input(elements);
  std::mt19937 generator(22);
  std::normal_distribution<float> normal;
  for (uint32_t i = 0; i < elements; ++i) {
    // A deterministic BF16-like distribution with repeated exponent bytes.
    input[i] = static_cast<uint16_t>(0x3f00u | ((i * 17u) & 0x007fu));
    if (argc > 4) { float f=normal(generator); uint32_t u;std::memcpy(&u,&f,4);input[i]=uint16_t(u>>16); }
  }
  std::vector<uint16_t> output(elements, 0);

  void* input_dev{};
  void* compressed_dev{};
  void* output_dev{};
  uint32_t* compressed_size_dev{};
  const uint32_t compressed_capacity = dietgpu::getMaxFloatCompressedSize(
      dietgpu::FloatType::kBFloat16, elements);
  cuda_check(cudaMalloc(&input_dev, input_bytes), "cudaMalloc input");
  cuda_check(cudaMalloc(&compressed_dev, compressed_capacity),
             "cudaMalloc compressed");
  cuda_check(cudaMalloc(&output_dev, input_bytes), "cudaMalloc output");
  cuda_check(cudaMalloc(&compressed_size_dev, sizeof(uint32_t)),
             "cudaMalloc compressed size");
  cuda_check(cudaMemcpyAsync(input_dev, input.data(), input_bytes,
                             cudaMemcpyHostToDevice, stream),
             "copy input");

  // This scratch reservation is intentionally explicit so the test also
  // exercises the allocation-free hot path used by UCCL-Zip.
  dietgpu::StackDeviceMemory scratch(device, 512ULL * 1024 * 1024);
  dietgpu::FloatCompressConfig config;
  config.floatType = dietgpu::FloatType::kBFloat16;
  const void* compression_inputs[] = {input_dev};
  const uint32_t input_sizes[] = {elements};
  void* compression_outputs[] = {compressed_dev};
  if (argc > 3) {
    dietgpu::FloatCompressSplitContext ctx(config.floatType);
    ctx.params_dev=scratch.alloc<uintptr_t>(stream,3);
    uintptr_t params[3]={reinterpret_cast<uintptr_t>(input_dev),elements,reinterpret_cast<uintptr_t>(compressed_dev)};
    cuda_check(cudaMemcpyAsync(ctx.params_dev.data(),params,sizeof(params),cudaMemcpyHostToDevice,stream),"split params");
    ctx.maxSize=input_bytes;
    dietgpu::floatCompressSplitOneBatch(scratch,config,stream,ctx);
    dietgpu::floatCompressEncodeOneBatch(scratch,config,ctx,compressed_size_dev,stream);
    ctx.histogram_dev.release();ctx.toComp_dev.release();ctx.params_dev.release();
  } else {
    dietgpu::floatCompress(scratch, config, 1, compression_inputs, input_sizes,
                           compression_outputs, compressed_size_dev, stream);
  }

  uint32_t compressed_size = 0;
  cuda_check(cudaMemcpyAsync(&compressed_size, compressed_size_dev,
                             sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
             "copy compressed size");
  cuda_check(cudaStreamSynchronize(stream), "compression synchronize");

  const void* decompression_inputs[] = {compressed_dev};
  void* decompression_outputs[] = {output_dev};
  const uint32_t output_capacities[] = {elements};
  const auto status = dietgpu::floatDecompress(
      scratch, config, 1, decompression_inputs, decompression_outputs,
      output_capacities, nullptr, nullptr, stream);
  cuda_check(cudaStreamSynchronize(stream), "decompression synchronize");
  if (status.error != dietgpu::FloatDecompressError::None) {
    std::cerr << "decompression status error\n";
    return 1;
  }
  cuda_check(cudaMemcpy(output.data(), output_dev, input_bytes,
                        cudaMemcpyDeviceToHost),
             "copy output");

  size_t mismatch = elements;
  for (size_t i = 0; i < elements; ++i) {
    if (input[i] != output[i]) {
      mismatch = i;
      break;
    }
  }
  const bool pass = mismatch == elements;
  std::cout << "{\"test\":\"dietgpu_bf16_roundtrip\",\"device\":"
            << device << ",\"input_bytes\":" << input_bytes
            << ",\"compressed_bytes\":" << compressed_size
            << ",\"ratio\":"
            << static_cast<double>(compressed_size) / input_bytes
            << ",\"pass\":" << (pass ? "true" : "false") << "}\n";

  cudaFree(compressed_size_dev);
  cudaFree(output_dev);
  cudaFree(compressed_dev);
  cudaFree(input_dev);
  cudaStreamDestroy(stream);
  return pass ? 0 : 1;
}
