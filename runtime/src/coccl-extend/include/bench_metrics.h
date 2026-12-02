#ifndef COCCL_BENCH_METRICS_H_
#define COCCL_BENCH_METRICS_H_

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace bench {
enum class Phase { Workspace, Profiling };

class ColdScope {
 public:
  explicit ColdScope(Phase phase);
  ~ColdScope();
  ColdScope(const ColdScope&) = delete;
  ColdScope& operator=(const ColdScope&) = delete;

 private:
  Phase phase_;
  bool enabled_;
  bool outermost_;
  std::chrono::steady_clock::time_point start_;
};

void collective(uint64_t communicator, uint64_t operation, size_t count, int datatype);
void allocated(size_t bytes);
void released(size_t bytes);
void ipcRegistration();
void rdmaRegistration();
void plan(size_t bytes, size_t slices);
}  // namespace bench
#endif
