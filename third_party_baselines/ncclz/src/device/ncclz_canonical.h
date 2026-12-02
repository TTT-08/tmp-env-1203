#ifndef NCCLZ_CANONICAL_H_
#define NCCLZ_CANONICAL_H_

#include <stdint.h>

// Full 256-symbol canonical Huffman context carried by every mode-3 frame.
// The sample histogram is built in existing NCCL warp scratch; this book and
// the block offsets live inside the already registered NET frame staging.
struct alignas(16) ncclzCanonicalBook {
  uint8_t lengths[256];
  uint32_t codes[256];
  uint16_t sorted[256];
  uint16_t counts[32];
  uint32_t firstCodes[32];
  uint16_t firstIndices[32];
  uint16_t quick[256]; // 8-bit canonical prefix -> (symbol << 8) | length.
};
static_assert(sizeof(ncclzCanonicalBook) == 2560, "NCCLZ canonical book size");

static __device__ __forceinline__ bool ncclzCanonicalLess(
    uint16_t a, uint16_t b, const uint32_t* weight) {
  return weight[a] < weight[b] || (weight[a] == weight[b] && a < b);
}

static __device__ __forceinline__ uint16_t ncclzCanonicalPop(
    uint16_t* heap, int& size, const uint32_t* weight) {
  uint16_t answer = heap[0];
  uint16_t last = heap[--size];
  int i = 0;
  while (2*i + 1 < size) {
    int child = 2*i + 1;
    if (child + 1 < size && ncclzCanonicalLess(heap[child + 1], heap[child], weight))
      ++child;
    if (!ncclzCanonicalLess(heap[child], last, weight)) break;
    heap[i] = heap[child];
    i = child;
  }
  if (size) heap[i] = last;
  return answer;
}

static __device__ __forceinline__ void ncclzCanonicalPush(
    uint16_t* heap, int& size, uint16_t node, const uint32_t* weight) {
  int i = size++;
  while (i > 0) {
    int p = (i - 1) / 2;
    if (!ncclzCanonicalLess(node, heap[p], weight)) break;
    heap[i] = heap[p];
    i = p;
  }
  heap[i] = node;
}

// Called by one worker after the 256-bin sampled histogram is complete.
// scratch has at least 3584 bytes on sm80 (the normal NCCL per-warp area).
static __device__ __forceinline__ bool ncclzCanonicalBuildBook(
    char* stage, uint32_t* scratch, uint32_t* sampleBits) {
  uint32_t* weight = scratch; // The first 256 words initially contain freq.
  int16_t* parent = reinterpret_cast<int16_t*>(reinterpret_cast<char*>(scratch) + 2048);
  uint16_t* heap = reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(scratch) + 3072);
  int heapSize = 0;
  for (int i = 0; i < 256; ++i) {
    weight[i] += 1; // Every symbol remains encodable if absent from sample.
    parent[i] = -1;
    ncclzCanonicalPush(heap, heapSize, uint16_t(i), weight);
  }
  for (int node = 256; node < 511; ++node) {
    uint16_t a = ncclzCanonicalPop(heap, heapSize, weight);
    uint16_t b = ncclzCanonicalPop(heap, heapSize, weight);
    parent[a] = int16_t(node);
    parent[b] = int16_t(node);
    parent[node] = -1;
    weight[node] = weight[a] + weight[b];
    ncclzCanonicalPush(heap, heapSize, uint16_t(node), weight);
  }
  ncclzCanonicalBook* book = reinterpret_cast<ncclzCanonicalBook*>(
      stage + NCCLZ_HEADER_BYTES);
  for (int len = 0; len < 32; ++len) {
    book->counts[len] = 0;
    book->firstCodes[len] = 0;
    book->firstIndices[len] = 0;
  }
  uint32_t maxLen = 0;
  uint32_t bits = 0;
  for (int sym = 0; sym < 256; ++sym) {
    uint32_t len = 0;
    for (int node = sym; parent[node] != -1; node = parent[node]) ++len;
    if (len == 0 || len > 24) return false;
    book->lengths[sym] = uint8_t(len);
    ++book->counts[len];
    if (len > maxLen) maxLen = len;
    bits += (weight[sym] - 1) * len;
  }
  uint32_t nextCode[32] = {};
  uint16_t nextIndex[32] = {};
  uint32_t code = 0, index = 0;
  for (uint32_t len = 1; len <= maxLen; ++len) {
    code = (code + book->counts[len - 1]) << 1;
    book->firstCodes[len] = code;
    book->firstIndices[len] = uint16_t(index);
    nextCode[len] = code;
    nextIndex[len] = uint16_t(index);
    index += book->counts[len];
  }
  if (index != 256) return false;
  for (int sym = 0; sym < 256; ++sym) {
    uint32_t len = book->lengths[sym];
    book->codes[sym] = nextCode[len]++;
    book->sorted[nextIndex[len]++] = uint16_t(sym);
  }
  for (int prefix = 0; prefix < 256; ++prefix) book->quick[prefix] = 0;
  for (int sym = 0; sym < 256; ++sym) {
    uint32_t len = book->lengths[sym];
    if (len <= 8) {
      uint32_t base = book->codes[sym] << (8 - len);
      uint32_t span = 1u << (8 - len);
      for (uint32_t i = 0; i < span; ++i)
        book->quick[base + i] = uint16_t((sym << 8) | len);
    }
  }
  ncclzFrameHeader* h = reinterpret_cast<ncclzFrameHeader*>(stage);
  h->reserved[3] = maxLen;
  *sampleBits = bits;
  return true;
}

static __device__ __forceinline__ void ncclzCanonicalBlockSizes(
    char* stage, const char* raw, uint32_t rawBytes, int tid, int nworkers) {
  const uint32_t blocks = (rawBytes + 31) / 32;
  const ncclzCanonicalBook* book = reinterpret_cast<const ncclzCanonicalBook*>(
      stage + NCCLZ_HEADER_BYTES);
  uint32_t* offsets = reinterpret_cast<uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook));
  int lane = tid & 31;
  for (uint32_t block = tid / 32; block < blocks; block += nworkers / 32) {
    uint32_t index = block * 32 + lane;
    uint32_t length = index < rawBytes ? book->lengths[uint8_t(raw[index])] : 0;
    uint32_t subgroup = lane / 4;
    uint32_t bits = __reduce_add_sync(0xfu << (subgroup * 4), length);
    uint32_t groupBytes = (bits + 7) / 8;
    uint32_t total = (lane & 3) == 0 ? groupBytes : 0;
    uint32_t totalBytes = __reduce_add_sync(0xffffffffu, total);
    if (lane == 0) offsets[block] =
        ((2 * sizeof(uint32_t) + totalBytes + 3) / 4) * sizeof(uint32_t);
  }
}

static __device__ __forceinline__ void ncclzCanonicalLocalPrefix(
    char* stage, uint32_t rawBytes, uint32_t* tileTotals,
    int tid, int nworkers) {
  const uint32_t blocks = (rawBytes + 31) / 32;
  const uint32_t tiles = (blocks + 255) / 256;
  uint32_t* offsets = reinterpret_cast<uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook));
  for (uint32_t tile = tid; tile < tiles; tile += nworkers) {
    uint32_t position = 0;
    uint32_t begin = tile * 256;
    uint32_t end = min(begin + 256, blocks);
    for (uint32_t block = begin; block < end; ++block) {
      uint32_t bytes = offsets[block];
      offsets[block] = position;
      position += bytes;
    }
    tileTotals[tile] = position;
  }
}

static __device__ __forceinline__ void ncclzCanonicalTilePrefixAndHeader(
    char* stage, uint32_t rawBytes, uint32_t* tileTotals) {
  const uint32_t blocks = (rawBytes + 31) / 32;
  const uint32_t tiles = (blocks + 255) / 256;
  uint32_t position = 0;
  for (uint32_t tile = 0; tile < tiles; ++tile) {
    uint32_t bytes = tileTotals[tile];
    tileTotals[tile] = position;
    position += bytes;
  }
  tileTotals[tiles] = position;
  uint32_t* offsets = reinterpret_cast<uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook));
  offsets[blocks] = position;
  uint32_t tableBytes = (blocks + 1) * sizeof(uint32_t);
  uint32_t payloadBytes = sizeof(ncclzCanonicalBook) + tableBytes + position;
  ncclzFrameHeader* h = reinterpret_cast<ncclzFrameHeader*>(stage);
  uint32_t maxLen = h->reserved[3];
  h->magic = NCCLZ_FRAME_MAGIC;
  h->rawBytes = rawBytes;
  h->invalid = 0;
  h->reserved[0] = blocks;
  h->reserved[1] = sizeof(ncclzCanonicalBook);
  h->reserved[2] = tableBytes;
  h->reserved[3] = maxLen;
  h->reserved[4] = 3; // Eight independently decodable 4-symbol substreams/block.
  h->mode = uint64_t(payloadBytes) * 10 <= uint64_t(rawBytes) * 9 ? 3 : 0;
  h->payloadBytes = payloadBytes;
}

static __device__ __forceinline__ void ncclzCanonicalAddTileBases(
    char* stage, uint32_t rawBytes, const uint32_t* tileTotals,
    int tid, int nworkers) {
  const uint32_t blocks = (rawBytes + 31) / 32;
  const uint32_t tiles = (blocks + 255) / 256;
  uint32_t* offsets = reinterpret_cast<uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook));
  for (uint32_t tile = tid; tile < tiles; tile += nworkers) {
    uint32_t base = tileTotals[tile];
    uint32_t begin = tile * 256;
    uint32_t end = min(begin + 256, blocks);
    for (uint32_t block = begin; block < end; ++block)
      offsets[block] += base;
  }
}

static __device__ __forceinline__ void ncclzCanonicalPack(
    char* stage, const char* raw, uint32_t rawBytes,
    int tid, int tidInBlock, int nworkers) {
  const ncclzFrameHeader* h = reinterpret_cast<const ncclzFrameHeader*>(stage);
  if (h->mode != 3) return;
  const uint32_t blocks = h->reserved[0];
  const ncclzCanonicalBook* book = reinterpret_cast<const ncclzCanonicalBook*>(
      stage + NCCLZ_HEADER_BYTES);
  const uint32_t* offsets = reinterpret_cast<const uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook));
  uint32_t* payload = reinterpret_cast<uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook) + h->reserved[2]);
  const int lane = tid & 31;
  uint32_t* scratch = reinterpret_cast<uint32_t*>(ncclScratchForWarp(tidInBlock / 32));
  for (uint32_t block = tid / 32; block < blocks; block += nworkers / 32) {
    uint32_t index = block * 32 + lane;
    uint8_t symbol = index < rawBytes ? uint8_t(raw[index]) : 0;
    uint32_t length = index < rawBytes ? book->lengths[symbol] : 0;
    uint32_t code = book->codes[symbol];
    uint32_t subgroup = lane / 4;
    uint32_t subgroupMask = 0xfu << (subgroup * 4);
    uint32_t groupBits = __reduce_add_sync(subgroupMask, length);
    uint32_t groupBytes = (groupBits + 7) / 8;
    uint32_t groupPrefix = 0;
    if ((lane & 3) == 0) {
      groupPrefix = groupBytes;
      for (int shift = 4; shift < 32; shift <<= 1) {
        uint32_t prev = __shfl_up_sync(0x11111111u, groupPrefix, shift);
        if (lane >= shift) groupPrefix += prev;
      }
    }
    uint32_t groupStart = __shfl_sync(0xffffffffu, groupPrefix - groupBytes,
                                      subgroup * 4);
    uint32_t inclusive = length;
    for (int shift = 1; shift < 4; shift <<= 1) {
      uint32_t prev = __shfl_up_sync(subgroupMask, inclusive, shift);
      if ((lane & 3) >= shift) inclusive += prev;
    }
    uint32_t bit = (2 * sizeof(uint32_t) + groupStart) * 8 + inclusive - length;
    scratch[lane] = 0;
    __syncwarp();
    if (length) {
      uint32_t reversed = __brev(code) >> (32 - length);
      uint32_t word = bit >> 5;
      uint32_t bitShift = bit & 31;
      uint64_t shifted = uint64_t(reversed) << bitShift;
      if (uint32_t(shifted)) atomicOr(scratch + word, uint32_t(shifted));
      if (bitShift + length > 32 && uint32_t(shifted >> 32))
        atomicOr(scratch + word + 1, uint32_t(shifted >> 32));
    }
    __syncwarp();
    uint32_t metadata0 = __shfl_sync(0xffffffffu, groupStart, 0) |
        (__shfl_sync(0xffffffffu, groupStart, 4) << 8) |
        (__shfl_sync(0xffffffffu, groupStart, 8) << 16) |
        (__shfl_sync(0xffffffffu, groupStart, 12) << 24);
    uint32_t metadata1 = __shfl_sync(0xffffffffu, groupStart, 16) |
        (__shfl_sync(0xffffffffu, groupStart, 20) << 8) |
        (__shfl_sync(0xffffffffu, groupStart, 24) << 16) |
        (__shfl_sync(0xffffffffu, groupStart, 28) << 24);
    if (lane == 0) {
      scratch[0] = metadata0;
      scratch[1] = metadata1;
    }
    __syncwarp();
    uint32_t beginWord = offsets[block] / sizeof(uint32_t);
    uint32_t words = (offsets[block + 1] - offsets[block]) / sizeof(uint32_t);
    if (uint32_t(lane) < words) payload[beginWord + lane] = scratch[lane];
    __syncwarp();
  }
}

static __device__ __forceinline__ uint32_t ncclzCanonicalRegWord(
    uint32_t slot, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return slot == 0 ? a : slot == 1 ? b : slot == 2 ? c : slot == 3 ? d : 0;
}

static __device__ __forceinline__ bool ncclzCanonicalDecode(
    const char* stage, uint32_t frameBytes, char* raw, uint32_t rawBytes,
    int tid, int nworkers) {
  const volatile ncclzFrameHeader* h = reinterpret_cast<const volatile ncclzFrameHeader*>(stage);
  uint32_t blocks = (rawBytes + 31) / 32;
  uint32_t tableBytes = (blocks + 1) * sizeof(uint32_t);
  if (h->magic != NCCLZ_FRAME_MAGIC || h->mode != 3 || h->invalid ||
      h->rawBytes != rawBytes || rawBytes == 0 ||
      h->reserved[0] != blocks || h->reserved[1] != sizeof(ncclzCanonicalBook) ||
      h->reserved[2] != tableBytes || h->reserved[3] == 0 || h->reserved[3] > 24 ||
      h->reserved[4] != 3 ||
      h->payloadBytes < sizeof(ncclzCanonicalBook) + tableBytes ||
      h->payloadBytes > rawBytes || frameBytes != NCCLZ_HEADER_BYTES + h->payloadBytes)
    return false;
  // The NCCL Simple kernel already reserves per-warp shared scratch. Cache
  // this frame's book there before decoding; a canonical bit probe must not
  // fetch the same NET frame metadata from global memory for every symbol.
  #if __CUDA_ARCH__ >= 800
  const volatile uint32_t* bookWords = reinterpret_cast<const volatile uint32_t*>(
      stage + NCCLZ_HEADER_BYTES);
  uint32_t* localWords = reinterpret_cast<uint32_t*>(
      ncclScratchForWarp(threadIdx.x / 32));
  for (uint32_t i = tid & 31; i < sizeof(ncclzCanonicalBook) / sizeof(uint32_t); i += 32)
    localWords[i] = bookWords[i];
  __syncwarp();
  const ncclzCanonicalBook* book = reinterpret_cast<const ncclzCanonicalBook*>(localWords);
  #else
  const volatile ncclzCanonicalBook* book = reinterpret_cast<const volatile ncclzCanonicalBook*>(
      stage + NCCLZ_HEADER_BYTES);
  #endif
  const volatile uint32_t* offsets = reinterpret_cast<const volatile uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook));
  const volatile uint32_t* payloadWords = reinterpret_cast<const volatile uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook) + tableBytes);
  uint32_t encodedBytes = h->payloadBytes - sizeof(ncclzCanonicalBook) - tableBytes;
  bool okay = offsets[0] == 0 && offsets[blocks] == encodedBytes;
  // Decode four 32-byte blocks per warp. Each lane owns one of the eight
  // independent 4-symbol substreams in its block, so all 32 lanes decode
  // useful symbols without changing the wire format or adding staging.
  uint32_t lane = tid & 31;
  for (uint32_t block = (tid / 32) * 4 + lane / 8;
       block < blocks; block += (nworkers / 32) * 4) {
    uint32_t begin = offsets[block], end = offsets[block + 1];
    if (begin > end || end > encodedBytes || ((begin | end) & 3) ||
        end - begin < 2 * sizeof(uint32_t)) {
      okay = false;
      continue;
    }
    uint32_t metadata0 = payloadWords[begin / sizeof(uint32_t)];
    uint32_t metadata1 = payloadWords[begin / sizeof(uint32_t) + 1];
    uint32_t dataBytes = end - begin - 2 * sizeof(uint32_t);
    uint32_t subgroup = lane & 7;
    uint32_t subBegin = subgroup < 4 ? (metadata0 >> (subgroup * 8)) & 0xffu :
                        (metadata1 >> ((subgroup - 4) * 8)) & 0xffu;
    uint32_t next = subgroup + 1;
    uint32_t subEnd = next == 8 ? dataBytes :
                      next < 4 ? (metadata0 >> (next * 8)) & 0xffu :
                      (metadata1 >> ((next - 4) * 8)) & 0xffu;
    if ((subgroup == 0 && subBegin != 0) || subBegin > subEnd ||
        subEnd > dataBytes) {
      okay = false;
      continue;
    }
    uint32_t dataBegin = begin + 2 * sizeof(uint32_t) + subBegin;
    uint32_t bit = 0, bitEnd = (subEnd - subBegin) * 8;
    uint32_t rawBegin = block * 32 + subgroup * 4;
    uint32_t count = rawBegin < rawBytes ? min(uint32_t(4), rawBytes - rawBegin) : 0;
    // Four 24-bit canonical codes require at most 12 bytes. Load the aligned
    // 16-byte span once; both the quick table and the long-code fallback can
    // then read this independent substream from registers.
    uint32_t wordBase = dataBegin / sizeof(uint32_t);
    uint32_t wordLimit = encodedBytes / sizeof(uint32_t);
    uint32_t packed0 = wordBase < wordLimit ? payloadWords[wordBase] : 0;
    uint32_t packed1 = wordBase + 1 < wordLimit ? payloadWords[wordBase + 1] : 0;
    uint32_t packed2 = wordBase + 2 < wordLimit ? payloadWords[wordBase + 2] : 0;
    uint32_t packed3 = wordBase + 3 < wordLimit ? payloadWords[wordBase + 3] : 0;
    uint32_t baseBit = (dataBegin & 3) * 8;
    for (uint32_t i = 0; i < count; ++i) {
      if (bit < bitEnd) {
        uint32_t available = min(uint32_t(8), bitEnd - bit);
        uint32_t localBit = baseBit + bit;
        uint32_t word = localBit >> 5, shift = localBit & 31;
        uint32_t look = ncclzCanonicalRegWord(word, packed0, packed1,
                                               packed2, packed3) >> shift;
        if (shift > 24)
          look |= ncclzCanonicalRegWord(word + 1, packed0, packed1,
                                        packed2, packed3) << (32 - shift);
        look &= (1u << available) - 1;
        uint32_t prefix = __brev(look & 0xffu) >> 24;
        uint16_t quick = book->quick[prefix];
        uint32_t quickLen = quick & 0xffu;
        if (quickLen >= 1 && quickLen <= available) {
          raw[rawBegin + i] = char(quick >> 8);
          bit += quickLen;
          continue;
        }
      }
      uint32_t code = 0;
      bool found = false;
      for (uint32_t len = 1; len <= h->reserved[3]; ++len) {
        if (bit >= bitEnd) { okay = false; break; }
        uint32_t localBit = baseBit + bit;
        code = (code << 1) |
            ((ncclzCanonicalRegWord(localBit >> 5, packed0, packed1,
                                     packed2, packed3) >> (localBit & 31)) & 1u);
        ++bit;
        uint32_t first = book->firstCodes[len], countAtLen = book->counts[len];
        if (code >= first && code - first < countAtLen) {
          uint32_t index = uint32_t(book->firstIndices[len]) + code - first;
          if (index >= 256 || book->sorted[index] >= 256) { okay = false; break; }
          raw[rawBegin + i] = char(book->sorted[index]);
          found = true;
          break;
        }
      }
      if (!found) { okay = false; break; }
    }
  }
  return okay;
}

#endif
