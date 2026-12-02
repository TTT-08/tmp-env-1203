#ifndef NCCLZ_REA_HOST_H_
#define NCCLZ_REA_HOST_H_

#include <cstdint>
#include <cstdlib>
#include <cstring>

// This gate is deliberately weaker than the device-side REA. It only skips
// the framed connection when even a zero-byte compressed payload cannot pay
// for either enabled codec's exposed cost. The device still selects per frame
// whenever a codec could conceivably win.
static inline bool ncclzReaHostEnvOne(const char* name) {
  const char* value = ncclGetEnv(name);
  return value && std::strcmp(value, "1") == 0;
}

static inline uint32_t ncclzReaHostPositiveInt(const char* name,
                                                uint32_t fallback,
                                                uint32_t maximum) {
  const char* value = ncclGetEnv(name);
  if (!value || !*value) return fallback;
  char* end = nullptr;
  unsigned long parsed = std::strtoul(value, &end, 10);
  return end != value && *end == '\0' && parsed >= 1 && parsed <= maximum ?
      uint32_t(parsed) : fallback;
}

static inline bool ncclzReaHostAllRawBypass() {
  // The time-based REA is itself opt-in. Allow an explicit zero only for
  // diagnostics that need to inspect Raw NET frames under the same model.
  const char* override = ncclGetEnv("NCCLZ_REA_GLOBAL_RAW_BYPASS");
  if ((override && std::strcmp(override, "0") == 0) ||
      !ncclzReaHostEnvOne("NCCLZ_REA_TIME_ENABLE")) return false;
  uint64_t bandwidth = ncclzReaHostPositiveInt("NCCLZ_REA_BW_GBPS", 7, 255);
  bool huffmanMayWin = ncclzReaHostEnvOne("NCCLZ_HUFFMAN_ENABLE") &&
      uint64_t(ncclzReaHostPositiveInt("NCCLZ_REA_HUFF_US_PER_MIB", 1000, 10000)) *
          1000 * bandwidth < (1u << 20);
  bool fixedMayWin = ncclzReaHostEnvOne("NCCLZ_FIXEDLEN_ENABLE") &&
      uint64_t(ncclzReaHostPositiveInt("NCCLZ_REA_FIXED_US_PER_MIB", 4000, 10000)) *
          1000 * bandwidth < (1u << 20);
  return !huffmanMayWin && !fixedMayWin;
}

#endif
