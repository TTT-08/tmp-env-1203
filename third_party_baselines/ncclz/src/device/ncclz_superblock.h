#ifndef NCCLZ_SUPERBLOCK_H_
#define NCCLZ_SUPERBLOCK_H_

#include <stdint.h>

// Wire format 4: one sampled 256-symbol canonical book per 8-slot NET frame;
// 512 raw bytes per block; 32 independent 16-byte streams per block. A warp
// owns one block and each lane owns one stream. The 32 stream starts are u8
// byte offsets into the block's encoded data, so a block whose starts exceed
// 255 bytes makes the entire frame safely fall back to Raw. The frame carries
// one u32 offset per block and uses the existing registered staging capacity.
static constexpr uint32_t NCCLZ_SUPER_BLOCK_BYTES = 512;
static constexpr uint32_t NCCLZ_SUPER_STREAM_BYTES = 16;
static constexpr uint32_t NCCLZ_SUPER_STREAMS = 32;

static __device__ __forceinline__ void ncclzSuperBlockSizes(
    char* stage, const char* raw, uint32_t rawBytes, uint32_t* overflow,
    int tid, int nworkers) {
  const uint32_t blocks = (rawBytes + NCCLZ_SUPER_BLOCK_BYTES - 1) /
                          NCCLZ_SUPER_BLOCK_BYTES;
  const ncclzCanonicalBook* book = reinterpret_cast<const ncclzCanonicalBook*>(
      stage + NCCLZ_HEADER_BYTES);
  uint32_t* offsets = reinterpret_cast<uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook));
  uint32_t lane = tid & 31;
  for (uint32_t block = tid / 32; block < blocks; block += nworkers / 32) {
    uint32_t rawBegin = block * NCCLZ_SUPER_BLOCK_BYTES +
                        lane * NCCLZ_SUPER_STREAM_BYTES;
    uint32_t bits = 0;
    for (uint32_t i = 0; i < NCCLZ_SUPER_STREAM_BYTES; ++i)
      if (rawBegin + i < rawBytes)
        bits += book->lengths[uint8_t(raw[rawBegin + i])];
    uint32_t bytes = (bits + 7) / 8;
    uint32_t prefix = bytes;
    for (int shift = 1; shift < 32; shift <<= 1) {
      uint32_t prev = __shfl_up_sync(0xffffffffu, prefix, shift);
      if (lane >= shift) prefix += prev;
    }
    uint32_t start = prefix - bytes;
    if (start > 255) atomicOr(overflow, 1u);
    uint32_t total = __shfl_sync(0xffffffffu, prefix, 31);
    if (lane == 0)
      offsets[block] = (NCCLZ_SUPER_STREAMS + total + 3) & ~3u;
  }
}

static __device__ __forceinline__ void ncclzSuperLocalPrefix(
    char* stage, uint32_t rawBytes, uint32_t* tileTotals,
    int tid, int nworkers) {
  const uint32_t blocks = (rawBytes + NCCLZ_SUPER_BLOCK_BYTES - 1) /
                          NCCLZ_SUPER_BLOCK_BYTES;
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

static __device__ __forceinline__ void ncclzSuperTilePrefixAndHeader(
    char* stage, uint32_t rawBytes, uint32_t* tileTotals,
    uint32_t overflow) {
  const uint32_t blocks = (rawBytes + NCCLZ_SUPER_BLOCK_BYTES - 1) /
                          NCCLZ_SUPER_BLOCK_BYTES;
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
  h->reserved[4] = 4;
  h->mode = !overflow && uint64_t(payloadBytes) * 10 <=
                         uint64_t(rawBytes) * 9 ? 4 : 0;
  h->payloadBytes = payloadBytes;
}

static __device__ __forceinline__ void ncclzSuperAddTileBases(
    char* stage, uint32_t rawBytes, const uint32_t* tileTotals,
    int tid, int nworkers) {
  const uint32_t blocks = (rawBytes + NCCLZ_SUPER_BLOCK_BYTES - 1) /
                          NCCLZ_SUPER_BLOCK_BYTES;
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

static __device__ __forceinline__ void ncclzSuperPack(
    char* stage, const char* raw, uint32_t rawBytes, int tid, int nworkers) {
  const ncclzFrameHeader* h = reinterpret_cast<const ncclzFrameHeader*>(stage);
  if (h->mode != 4) return;
  const ncclzCanonicalBook* book = reinterpret_cast<const ncclzCanonicalBook*>(
      stage + NCCLZ_HEADER_BYTES);
  const uint32_t* offsets = reinterpret_cast<const uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook));
  uint8_t* payload = reinterpret_cast<uint8_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook) + h->reserved[2]);
  uint32_t lane = tid & 31;
  for (uint32_t block = tid / 32; block < h->reserved[0];
       block += nworkers / 32) {
    uint32_t rawBegin = block * NCCLZ_SUPER_BLOCK_BYTES +
                        lane * NCCLZ_SUPER_STREAM_BYTES;
    uint32_t bits = 0;
    for (uint32_t i = 0; i < NCCLZ_SUPER_STREAM_BYTES; ++i)
      if (rawBegin + i < rawBytes)
        bits += book->lengths[uint8_t(raw[rawBegin + i])];
    uint32_t bytes = (bits + 7) / 8;
    uint32_t prefix = bytes;
    for (int shift = 1; shift < 32; shift <<= 1) {
      uint32_t prev = __shfl_up_sync(0xffffffffu, prefix, shift);
      if (lane >= shift) prefix += prev;
    }
    uint32_t start = prefix - bytes;
    uint32_t total = __shfl_sync(0xffffffffu, prefix, 31);
    uint32_t blockStart = offsets[block];
    payload[blockStart + lane] = uint8_t(start);
    uint8_t* stream = payload + blockStart + NCCLZ_SUPER_STREAMS + start;
    uint32_t held = 0, heldBits = 0, written = 0;
    for (uint32_t i = 0; i < NCCLZ_SUPER_STREAM_BYTES; ++i) {
      if (rawBegin + i >= rawBytes) break;
      uint8_t symbol = uint8_t(raw[rawBegin + i]);
      uint32_t len = book->lengths[symbol];
      uint32_t reversed = __brev(book->codes[symbol]) >> (32 - len);
      held |= reversed << heldBits;
      heldBits += len;
      while (heldBits >= 8) {
        stream[written++] = uint8_t(held);
        held >>= 8;
        heldBits -= 8;
      }
    }
    if (heldBits) stream[written++] = uint8_t(held);
    __syncwarp();
    if (lane == 31) {
      uint32_t used = NCCLZ_SUPER_STREAMS + total;
      uint32_t padded = offsets[block + 1] - blockStart;
      for (uint32_t i = used; i < padded; ++i)
        payload[blockStart + i] = 0;
    }
    __syncwarp();
  }
}

static __device__ __forceinline__ bool ncclzSuperDecode(
    const char* stage, uint32_t frameBytes, char* raw, uint32_t rawBytes,
    int tid, int nworkers) {
  const volatile ncclzFrameHeader* h =
      reinterpret_cast<const volatile ncclzFrameHeader*>(stage);
  uint32_t blocks = (rawBytes + NCCLZ_SUPER_BLOCK_BYTES - 1) /
                    NCCLZ_SUPER_BLOCK_BYTES;
  uint32_t tableBytes = (blocks + 1) * sizeof(uint32_t);
  if (h->magic != NCCLZ_FRAME_MAGIC || h->mode != 4 || h->invalid ||
      h->rawBytes != rawBytes || rawBytes == 0 ||
      h->reserved[0] != blocks ||
      h->reserved[1] != sizeof(ncclzCanonicalBook) ||
      h->reserved[2] != tableBytes ||
      h->reserved[3] == 0 || h->reserved[3] > 24 ||
      h->reserved[4] != 4 ||
      h->payloadBytes < sizeof(ncclzCanonicalBook) + tableBytes ||
      h->payloadBytes > rawBytes ||
      frameBytes != NCCLZ_HEADER_BYTES + h->payloadBytes)
    return false;
  const volatile uint32_t* bookWords =
      reinterpret_cast<const volatile uint32_t*>(stage + NCCLZ_HEADER_BYTES);
  uint32_t* localWords = reinterpret_cast<uint32_t*>(
      ncclScratchForWarp(threadIdx.x / 32));
  for (uint32_t i = tid & 31;
       i < sizeof(ncclzCanonicalBook) / sizeof(uint32_t); i += 32)
    localWords[i] = bookWords[i];
  __syncwarp();
  const ncclzCanonicalBook* book =
      reinterpret_cast<const ncclzCanonicalBook*>(localWords);
  const volatile uint32_t* offsets = reinterpret_cast<const volatile uint32_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook));
  const volatile uint8_t* payload = reinterpret_cast<const volatile uint8_t*>(
      stage + NCCLZ_HEADER_BYTES + sizeof(ncclzCanonicalBook) + tableBytes);
  uint32_t encodedBytes = h->payloadBytes - sizeof(ncclzCanonicalBook) - tableBytes;
  // These two entries bound every block. Reject a corrupt frame before any
  // lane follows an offset into its metadata or bitstream.
  if (offsets[0] != 0 || offsets[blocks] != encodedBytes) return false;
  bool okay = true;
  uint32_t lane = tid & 31;
  for (uint32_t block = tid / 32; block < blocks; block += nworkers / 32) {
    uint32_t begin = offsets[block], end = offsets[block + 1];
    if (begin > end || end > encodedBytes || ((begin | end) & 3) ||
        end - begin < NCCLZ_SUPER_STREAMS ||
        end - begin > NCCLZ_SUPER_STREAMS +
                      NCCLZ_SUPER_STREAMS * 48 + 3) {
      okay = false;
      continue;
    }
    uint32_t dataBytes = end - begin - NCCLZ_SUPER_STREAMS;
    uint32_t start = payload[begin + lane];
    uint32_t next = lane == 31 ? dataBytes : payload[begin + lane + 1];
    bool streamValid = (lane != 0 || start == 0) && start <= next &&
                       next <= dataBytes &&
                       next - start <= (lane == 31 ? 51u : 48u);
    if (__any_sync(0xffffffffu, !streamValid)) {
      okay = false;
      continue;
    }
    const volatile uint8_t* stream =
        payload + begin + NCCLZ_SUPER_STREAMS + start;
    uint32_t streamBits = (next - start) * 8;
    // One lane decodes only 16 raw symbols. Cache the first aligned 16
    // compressed bytes once; a long canonical stream still uses the bounded
    // frame bytes below. The NET frame and per-warp shared book are unchanged.
    uint32_t dataBegin = begin + NCCLZ_SUPER_STREAMS + start;
    const volatile uint32_t* payloadWords =
        reinterpret_cast<const volatile uint32_t*>(payload);
    uint32_t wordBase = dataBegin >> 2;
    uint32_t wordLimit = encodedBytes >> 2;
    uint32_t packed0 = wordBase < wordLimit ? payloadWords[wordBase] : 0;
    uint32_t packed1 = wordBase + 1 < wordLimit ? payloadWords[wordBase + 1] : 0;
    uint32_t packed2 = wordBase + 2 < wordLimit ? payloadWords[wordBase + 2] : 0;
    uint32_t packed3 = wordBase + 3 < wordLimit ? payloadWords[wordBase + 3] : 0;
    uint32_t baseBit = (dataBegin & 3u) * 8u;
    uint32_t cachedBits = min(streamBits, 128u - baseBit);
    uint32_t rawBegin = block * NCCLZ_SUPER_BLOCK_BYTES +
                        lane * NCCLZ_SUPER_STREAM_BYTES;
    uint32_t count = rawBegin < rawBytes ?
        min(uint32_t(NCCLZ_SUPER_STREAM_BYTES), rawBytes - rawBegin) : 0;
    uint32_t bit = 0;
    for (uint32_t i = 0; i < count; ++i) {
      if (bit < streamBits) {
        uint32_t available = min(uint32_t(8), streamBits - bit);
        uint32_t look;
        if (bit + available <= cachedBits) {
          uint32_t localBit = baseBit + bit;
          uint32_t slot = localBit >> 5, shift = localBit & 31;
          look = ncclzCanonicalRegWord(slot, packed0, packed1,
                                       packed2, packed3) >> shift;
          if (shift > 24)
            look |= ncclzCanonicalRegWord(slot + 1, packed0, packed1,
                                          packed2, packed3) << (32 - shift);
        } else {
          uint32_t byte = bit >> 3, shift = bit & 7;
          look = stream[byte] >> shift;
          if (shift && byte + 1 < (next - start))
            look |= uint32_t(stream[byte + 1]) << (8 - shift);
        }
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
        if (bit >= streamBits) { okay = false; break; }
        uint32_t nextBit;
        if (bit < cachedBits) {
          uint32_t localBit = baseBit + bit;
          nextBit = (ncclzCanonicalRegWord(localBit >> 5, packed0,
                      packed1, packed2, packed3) >> (localBit & 31)) & 1u;
        } else {
          nextBit = (stream[bit >> 3] >> (bit & 7)) & 1u;
        }
        code = (code << 1) | nextBit;
        ++bit;
        uint32_t first = book->firstCodes[len];
        uint32_t countAtLen = book->counts[len];
        if (code >= first && code - first < countAtLen) {
          uint32_t index = uint32_t(book->firstIndices[len]) + code - first;
          if (index >= 256 || book->sorted[index] >= 256) {
            okay = false;
            break;
          }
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
