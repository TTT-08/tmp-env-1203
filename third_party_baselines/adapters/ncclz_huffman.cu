// Device-side, sampled canonical Huffman frames for NCCLZ development.
// This codec is a standalone component. NCCL primitive integration is separate.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

struct Header {
  uint32_t magic, mode, raw_bytes, payload_bytes, blocks, offset_bytes;
  uint32_t book_bytes, max_len, invalid, reserved[23];
};
static_assert(sizeof(Header) == 128, "frame header must be 128 bytes");

struct Book {
  uint8_t lengths[256];
  uint32_t codes[256];
  uint16_t sorted[256];
  uint16_t counts[32];
  uint32_t first_codes[32];
  uint16_t first_indices[32];
};
static_assert(sizeof(Book) == 2048, "book layout must be stable");

__device__ __forceinline__ Book* book(Header* h) { return reinterpret_cast<Book*>(h + 1); }
__device__ __forceinline__ const Book* book(const Header* h) { return reinterpret_cast<const Book*>(h + 1); }
__device__ __forceinline__ uint32_t* offsets(Header* h) {
  return reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(book(h)) + sizeof(Book));
}
__device__ __forceinline__ const uint32_t* offsets(const Header* h) {
  return reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(book(h)) + sizeof(Book));
}
__device__ __forceinline__ uint16_t* warp_offsets(Header* h) {
  return reinterpret_cast<uint16_t*>(offsets(h) + h->blocks + 1);
}
__device__ __forceinline__ const uint16_t* warp_offsets(const Header* h) {
  return reinterpret_cast<const uint16_t*>(offsets(h) + h->blocks + 1);
}

__global__ void init(Header* h, uint32_t n, uint32_t blocks) {
  if (threadIdx.x) return;
  h->magic = 0x4e435a48;
  h->mode = 0;
  h->raw_bytes = n;
  h->payload_bytes = n;
  h->blocks = blocks;
  h->offset_bytes = 0;
  h->book_bytes = 0;
  h->max_len = 0;
  h->invalid = 0;
  h->reserved[0] = 0; // Per-block warp bit-offset table size.
}

__global__ void init_freq(uint32_t* freq) {
  freq[threadIdx.x] = 1; // Every byte remains encodable if absent from the sample.
}

__global__ void profile(const uint8_t* input, uint32_t sample, uint32_t* freq) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < sample) atomicAdd(freq + input[i], 1u);
}

__global__ void build_book(Header* h, const uint32_t* freq) {
  if (threadIdx.x) return;
  uint32_t weight[511];
  int16_t parent[511];
  for (int i = 0; i < 256; ++i) { weight[i] = freq[i]; parent[i] = -1; }
  for (int node = 256; node < 511; ++node) {
    int first = -1, second = -1;
    for (int i = 0; i < node; ++i) {
      if (parent[i] != -1) continue;
      if (first == -1 || weight[i] < weight[first] ||
          (weight[i] == weight[first] && i < first)) {
        second = first; first = i;
      } else if (second == -1 || weight[i] < weight[second] ||
                 (weight[i] == weight[second] && i < second)) {
        second = i;
      }
    }
    parent[first] = node;
    parent[second] = node;
    parent[node] = -1;
    weight[node] = weight[first] + weight[second];
  }
  Book* b = book(h);
  for (int len = 0; len < 32; ++len) {
    b->counts[len] = 0;
    b->first_codes[len] = 0;
    b->first_indices[len] = 0;
  }
  uint32_t max_len = 0;
  for (int sym = 0; sym < 256; ++sym) {
    uint32_t len = 0;
    for (int node = sym; parent[node] != -1; node = parent[node]) ++len;
    if (len == 0 || len > 24) { h->invalid = 1; return; }
    b->lengths[sym] = static_cast<uint8_t>(len);
    ++b->counts[len];
    if (len > max_len) max_len = len;
  }
  uint32_t next_code[32] = {};
  uint16_t next_index[32] = {};
  uint32_t code = 0;
  uint32_t index = 0;
  for (uint32_t len = 1; len <= max_len; ++len) {
    code = (code + b->counts[len - 1]) << 1;
    b->first_codes[len] = code;
    b->first_indices[len] = index;
    next_code[len] = code;
    next_index[len] = index;
    index += b->counts[len];
  }
  for (int sym = 0; sym < 256; ++sym) {
    uint32_t len = b->lengths[sym];
    b->codes[sym] = next_code[len]++;
    b->sorted[next_index[len]++] = static_cast<uint16_t>(sym);
  }
  h->max_len = max_len;
}

__global__ void copy_context_header(Header* target, const Header* context) {
  if (threadIdx.x) return;
  target->max_len = context->max_len;
  target->invalid = context->invalid;
}

__global__ void block_sizes(const uint8_t* input, uint32_t n, const Header* h, uint32_t* sizes) {
  uint32_t block = blockIdx.x;
  if (threadIdx.x || h->invalid) return;
  const Book* b = book(h);
  uint32_t bits = 0;
  uint32_t begin = block * 256;
  uint32_t end = min(begin + 256, n);
  for (uint32_t i = begin; i < end; ++i) bits += b->lengths[input[i]];
  sizes[block] = (bits + 7) / 8;
}

__global__ void select_frame(Header* h, const uint32_t* sizes, uint32_t n,
                             uint32_t cap, uint32_t min_gain_permille) {
  uint32_t tid = threadIdx.x;
  if (h->invalid) {
    if (tid == 0) {
      h->mode = 0;
      h->payload_bytes = n;
      h->book_bytes = 0;
      h->offset_bytes = 0;
      h->max_len = 0;
      h->invalid = (uint64_t(n) + sizeof(Header) > cap);
      h->reserved[0] = 0;
    }
    return;
  }
  uint32_t blocks = h->blocks;
  uint32_t* off = offsets(h);
  uint32_t per_thread = (blocks + 255) / 256;
  uint32_t begin = tid * per_thread;
  uint32_t end = min(begin + per_thread, blocks);
  uint32_t local = 0;
  for (uint32_t i = begin; i < end; ++i) local += sizes[i];
  __shared__ uint32_t prefix[256];
  prefix[tid] = local;
  __syncthreads();
  for (uint32_t stride = 1; stride < 256; stride <<= 1) {
    uint32_t add = tid >= stride ? prefix[tid - stride] : 0;
    __syncthreads();
    prefix[tid] += add;
    __syncthreads();
  }
  uint32_t position = tid ? prefix[tid - 1] : 0;
  for (uint32_t i = begin; i < end; ++i) {
    off[i] = position;
    position += sizes[i];
  }
  if (tid) return;
  uint64_t encoded = prefix[255];
  off[blocks] = static_cast<uint32_t>(encoded);
  uint64_t offset_bytes = (uint64_t(blocks) + 1) * sizeof(uint32_t);
  uint64_t warp_bytes = uint64_t(blocks) * 8 * sizeof(uint16_t);
  uint64_t payload = sizeof(Book) + offset_bytes + warp_bytes + encoded;
  if (payload + sizeof(Header) <= cap &&
      payload * 1000 < uint64_t(n) * (1000 - min_gain_permille)) {
    h->mode = 2;
    h->payload_bytes = static_cast<uint32_t>(payload);
    h->book_bytes = sizeof(Book);
    h->offset_bytes = static_cast<uint32_t>(offset_bytes);
    h->reserved[0] = static_cast<uint32_t>(warp_bytes);
    return;
  }
  h->mode = 0;
  h->payload_bytes = n;
  h->book_bytes = 0;
  h->offset_bytes = 0;
  h->max_len = 0;
  h->invalid = (uint64_t(n) + sizeof(Header) > cap);
  h->reserved[0] = 0;
}

__global__ void pack(const uint8_t* input, uint32_t n, Header* h) {
  uint32_t block = blockIdx.x;
  if (h->mode != 2 || h->invalid) return;
  const Book* b = book(h);
  const uint32_t* off = offsets(h);
  uint16_t* warp_off = warp_offsets(h);
  uint8_t* output = reinterpret_cast<uint8_t*>(h) + sizeof(Header) +
                    h->book_bytes + h->offset_bytes + h->reserved[0];
  uint32_t tid = threadIdx.x;
  uint32_t index = block * 256 + tid;
  uint8_t sym = index < n ? input[index] : 0;
  uint32_t len = index < n ? b->lengths[sym] : 0;
  uint32_t code = b->codes[sym];
  uint32_t lane = tid & 31;
  uint32_t warp = tid >> 5;
  uint32_t inclusive = len;
  for (uint32_t stride = 1; stride < 32; stride <<= 1) {
    uint32_t value = __shfl_up_sync(0xffffffffu, inclusive, stride);
    if (lane >= stride) inclusive += value;
  }
  __shared__ uint32_t warp_sums[8];
  __shared__ uint32_t warp_prefix[8];
  __shared__ uint32_t words[192];
  if (lane == 31) warp_sums[warp] = inclusive;
  if (tid < 192) words[tid] = 0;
  __syncthreads();
  if (tid == 0) {
    uint32_t total = 0;
    for (int w = 0; w < 8; ++w) {
      warp_prefix[w] = total;
      total += warp_sums[w];
    }
  }
  __syncthreads();
  if (lane == 0) warp_off[block * 8 + warp] = static_cast<uint16_t>(warp_prefix[warp]);
  uint32_t bit = warp_prefix[warp] + inclusive - len;
  if (len) {
    uint32_t first_word = bit >> 5;
    uint32_t first_mask = 0, second_mask = 0;
    for (uint32_t j = 0; j < len; ++j) {
      if ((code >> (len - 1 - j)) & 1u) {
        uint32_t position = bit + j;
        uint32_t mask = 1u << (8 * ((position >> 3) & 3) + 7 - (position & 7));
        if ((position >> 5) == first_word) first_mask |= mask;
        else second_mask |= mask;
      }
    }
    if (first_mask) atomicOr(words + first_word, first_mask);
    if (second_mask) atomicOr(words + first_word + 1, second_mask);
  }
  __syncthreads();
  uint32_t bytes = off[block + 1] - off[block];
  const uint8_t* packed = reinterpret_cast<const uint8_t*>(words);
  for (uint32_t i = tid; i < bytes; i += 256) {
    output[off[block] + i] = packed[i];
  }
}

__global__ void copy_raw(const uint8_t* input, uint32_t n, Header* h) {
  if (h->mode != 0 || h->invalid) return;
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) reinterpret_cast<uint8_t*>(h + 1)[i] = input[i];
}

__device__ bool valid_compressed(const Header* h, uint32_t n, uint32_t frame_bytes) {
  uint64_t warp_bytes = uint64_t(h->blocks) * 8 * sizeof(uint16_t);
  uint64_t overhead = uint64_t(sizeof(Book)) + (uint64_t(h->blocks) + 1) * 4 + warp_bytes;
  return h->magic == 0x4e435a48 && !h->invalid && h->mode == 2 &&
         h->raw_bytes == n && h->blocks == (n + 255) / 256 &&
         h->book_bytes == sizeof(Book) && h->offset_bytes == (h->blocks + 1) * 4 &&
         h->reserved[0] == warp_bytes &&
         h->max_len >= 1 && h->max_len <= 24 && h->payload_bytes >= overhead &&
         uint64_t(h->payload_bytes) + sizeof(Header) <= frame_bytes;
}

__global__ void decode_huff(const Header* h, uint8_t* output, uint32_t n,
                            uint32_t frame_bytes, uint32_t* error) {
  uint32_t block = blockIdx.x;
  uint32_t warp = threadIdx.x;
  if (h->mode == 0) return;
  if (!valid_compressed(h, n, frame_bytes)) { atomicExch(error, 1u); return; }
  const Book* b = book(h);
  const uint32_t* off = offsets(h);
  const uint16_t* warp_off = warp_offsets(h);
  uint32_t encoded_bytes = h->payload_bytes - h->book_bytes - h->offset_bytes - h->reserved[0];
  if (off[0] != 0 || off[block] > off[block + 1] || off[block + 1] > encoded_bytes ||
      off[h->blocks] != encoded_bytes) { atomicExch(error, 1u); return; }
  uint32_t relative_begin = warp_off[block * 8 + warp];
  uint32_t relative_end = warp == 7 ? (off[block + 1] - off[block]) * 8 :
                          warp_off[block * 8 + warp + 1];
  if (relative_begin > relative_end || relative_end > (off[block + 1] - off[block]) * 8 ||
      (warp == 0 && relative_begin != 0)) { atomicExch(error, 1u); return; }
  const uint8_t* input = reinterpret_cast<const uint8_t*>(h) + sizeof(Header) +
                         h->book_bytes + h->offset_bytes + h->reserved[0];
  uint32_t bit = off[block] * 8 + relative_begin;
  uint32_t bit_end = off[block] * 8 + relative_end;
  uint32_t begin = block * 256 + warp * 32;
  uint32_t end = min(begin + 32, n);
  for (uint32_t i = begin; i < end; ++i) {
    uint32_t code = 0;
    bool found = false;
    for (uint32_t len = 1; len <= h->max_len; ++len) {
      if (bit >= bit_end) { atomicExch(error, 1u); return; }
      code = (code << 1) | ((input[bit >> 3] >> (7 - (bit & 7))) & 1u);
      ++bit;
      uint32_t first = b->first_codes[len];
      uint32_t count = b->counts[len];
      if (code >= first && code - first < count) {
        uint32_t index = b->first_indices[len] + code - first;
        if (index >= 256 || b->sorted[index] >= 256) { atomicExch(error, 1u); return; }
        output[i] = static_cast<uint8_t>(b->sorted[index]);
        found = true;
        break;
      }
    }
    if (!found) { atomicExch(error, 1u); return; }
  }
}

__global__ void decode_raw(const Header* h, uint8_t* output, uint32_t n,
                           uint32_t frame_bytes, uint32_t* error) {
  if (h->mode != 0) return;
  if (h->magic != 0x4e435a48 || h->invalid || h->raw_bytes != n ||
      h->payload_bytes != n || uint64_t(n) + sizeof(Header) > frame_bytes) {
    if (threadIdx.x == 0) atomicExch(error, 1u);
    return;
  }
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) output[i] = reinterpret_cast<const uint8_t*>(h + 1)[i];
}

extern "C" int nh_encode(const void* input, void* frame, void* sizes_buf,
                         size_t n, size_t cap, unsigned min_gain_permille, void* stream) {
  if (!input || !frame || !sizes_buf || !n || n > 4u * 1024 * 1024 ||
      cap < sizeof(Header) || cap > UINT32_MAX || min_gain_permille > 999) return cudaErrorInvalidValue;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  uint32_t count = static_cast<uint32_t>(n);
  uint32_t blocks = (count + 255) / 256;
  uint64_t book_required = sizeof(Header) + sizeof(Book) + (uint64_t(blocks) + 1) * 4 +
                           uint64_t(blocks) * 8 * sizeof(uint16_t);
  if (cap < book_required) {
    if (cap < sizeof(Header) + n) return cudaErrorInvalidValue;
    cudaMemsetAsync(frame, 0, sizeof(Header), s);
    init<<<1, 1, 0, s>>>(reinterpret_cast<Header*>(frame), count, blocks);
    copy_raw<<<(count + 255) / 256, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(input), count,
                                                reinterpret_cast<Header*>(frame));
    return cudaGetLastError();
  }
  uint32_t* freq = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(frame) +
                                                sizeof(Header) + offsetof(Book, codes));
  uint32_t* sizes = reinterpret_cast<uint32_t*>(sizes_buf);
  cudaMemsetAsync(frame, 0, cap, s);
  init<<<1, 1, 0, s>>>(reinterpret_cast<Header*>(frame), count, blocks);
  init_freq<<<1, 256, 0, s>>>(freq);
  uint32_t sample = min(count, 65536u);
  profile<<<(sample + 255) / 256, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(input), sample, freq);
  build_book<<<1, 1, 0, s>>>(reinterpret_cast<Header*>(frame), freq);
  block_sizes<<<blocks, 1, 0, s>>>(reinterpret_cast<const uint8_t*>(input), count,
                                  reinterpret_cast<const Header*>(frame), sizes);
  select_frame<<<1, 256, 0, s>>>(reinterpret_cast<Header*>(frame), sizes, count,
                              static_cast<uint32_t>(cap), min_gain_permille);
  pack<<<blocks, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(input), count,
                           reinterpret_cast<Header*>(frame));
  copy_raw<<<(count + 255) / 256, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(input), count,
                                              reinterpret_cast<Header*>(frame));
  return cudaGetLastError();
}

// Allocate sizeof(Header)+sizeof(Book) bytes for context and build it once.
// The frame remains self-describing: the cached book is copied into each frame.
extern "C" int nh_prepare_context(const void* sample, size_t sample_bytes,
                                   void* context, void* stream) {
  if (!sample || !context || !sample_bytes || sample_bytes > 4u * 1024 * 1024)
    return cudaErrorInvalidValue;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  uint32_t n = static_cast<uint32_t>(sample_bytes);
  uint32_t count = min(n, 65536u);
  uint32_t* freq = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(context) +
                                                sizeof(Header) + offsetof(Book, codes));
  cudaMemsetAsync(context, 0, sizeof(Header) + sizeof(Book), s);
  init<<<1, 1, 0, s>>>(reinterpret_cast<Header*>(context), n, 0);
  init_freq<<<1, 256, 0, s>>>(freq);
  profile<<<(count + 255) / 256, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(sample), count, freq);
  build_book<<<1, 1, 0, s>>>(reinterpret_cast<Header*>(context), freq);
  return cudaGetLastError();
}

extern "C" int nh_encode_cached(const void* input, void* frame, void* sizes_buf,
                                size_t n, size_t cap, unsigned min_gain_permille,
                                const void* context, void* stream) {
  if (!input || !frame || !sizes_buf || !context || !n || n > 4u * 1024 * 1024 ||
      cap < sizeof(Header) || cap > UINT32_MAX || min_gain_permille > 999)
    return cudaErrorInvalidValue;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  uint32_t count = static_cast<uint32_t>(n);
  uint32_t blocks = (count + 255) / 256;
  uint64_t book_required = sizeof(Header) + sizeof(Book) + (uint64_t(blocks) + 1) * 4 +
                           uint64_t(blocks) * 8 * sizeof(uint16_t);
  if (cap < book_required) {
    if (cap < sizeof(Header) + n) return cudaErrorInvalidValue;
    cudaMemsetAsync(frame, 0, sizeof(Header), s);
    init<<<1, 1, 0, s>>>(reinterpret_cast<Header*>(frame), count, blocks);
    copy_raw<<<(count + 255) / 256, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(input), count,
                                                reinterpret_cast<Header*>(frame));
    return cudaGetLastError();
  }
  Header* target = reinterpret_cast<Header*>(frame);
  const Header* cached = reinterpret_cast<const Header*>(context);
  cudaMemsetAsync(frame, 0, cap, s);
  init<<<1, 1, 0, s>>>(target, count, blocks);
  cudaMemcpyAsync(reinterpret_cast<uint8_t*>(frame) + sizeof(Header),
                  reinterpret_cast<const uint8_t*>(context) + sizeof(Header),
                  sizeof(Book), cudaMemcpyDeviceToDevice, s);
  copy_context_header<<<1, 1, 0, s>>>(target, cached);
  uint32_t* sizes = reinterpret_cast<uint32_t*>(sizes_buf);
  block_sizes<<<blocks, 1, 0, s>>>(reinterpret_cast<const uint8_t*>(input), count, target, sizes);
  select_frame<<<1, 256, 0, s>>>(target, sizes, count, static_cast<uint32_t>(cap), min_gain_permille);
  pack<<<blocks, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(input), count, target);
  copy_raw<<<(count + 255) / 256, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(input), count, target);
  return cudaGetLastError();
}

extern "C" int nh_decode(const void* frame, size_t frame_bytes, void* output,
                         size_t n, void* error, void* stream) {
  if (!frame || !output || !error || !n || n > 4u * 1024 * 1024 ||
      frame_bytes < sizeof(Header) || frame_bytes > UINT32_MAX) return cudaErrorInvalidValue;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  cudaMemsetAsync(error, 0, sizeof(uint32_t), s);
  uint32_t blocks = (static_cast<uint32_t>(n) + 255) / 256;
  decode_huff<<<blocks, 8, 0, s>>>(reinterpret_cast<const Header*>(frame),
                                   reinterpret_cast<uint8_t*>(output), static_cast<uint32_t>(n),
                                   static_cast<uint32_t>(frame_bytes), reinterpret_cast<uint32_t*>(error));
  decode_raw<<<blocks, 256, 0, s>>>(reinterpret_cast<const Header*>(frame),
                                    reinterpret_cast<uint8_t*>(output), static_cast<uint32_t>(n),
                                    static_cast<uint32_t>(frame_bytes), reinterpret_cast<uint32_t*>(error));
  return cudaGetLastError();
}
