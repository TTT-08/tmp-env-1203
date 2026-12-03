#ifndef COCCL_PIPELINE_CANDIDATE_H_
#define COCCL_PIPELINE_CANDIDATE_H_
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <limits>
// Include the unsliced candidate before adding bounded parallel candidates.
// Keeping this policy CUDA-free permits exact host regression tests.
inline bool cocclAppendPipelineSliceCandidate(size_t bytes, size_t* values,
                                              int capacity, int* count) {
  if (!bytes || !values || !count || *count < 0 || *count > capacity) return false;
  for (int i = 0; i < *count; ++i) if (values[i] == bytes) return true;
  if (*count == capacity) return false;
  values[(*count)++] = bytes;
  return true;
}
struct cocclPipelineCandidate {
  size_t sliceBytes=0;
  double scoreUs=std::numeric_limits<double>::infinity();
  size_t workspaceBytes=0;
  bool valid=false;
  size_t slices=0;
};
// Pure policy shared by the tuner and host tests. 0 means no capacity budget.
inline int cocclSelectPipelineCandidate(const cocclPipelineCandidate* c,int n,size_t budget,double slack=.03) {
  if (!c || n<=0 || !std::isfinite(slack) || slack<0) return -1;
  double best=std::numeric_limits<double>::infinity();
  for (int i=0;i<n;++i)
    if (c[i].valid && c[i].sliceBytes && std::isfinite(c[i].scoreUs) && c[i].scoreUs>=0 && (!budget || c[i].workspaceBytes<=budget))
      best=std::fmin(best,c[i].scoreUs);
  if (!std::isfinite(best)) return -1;
  const char* order = std::getenv("LOOMRT_TIE_BREAK");
  const char* legacyOrder = std::getenv("LOOMRT_TIE_BREAK_POLICY");
  if (order && legacyOrder && std::strcmp(order, legacyOrder)) return -1;
  if (!order) order = legacyOrder;
  if (order && std::strcmp(order, "fewer_slices") &&
      std::strcmp(order, "lower_memory")) return -1;
  const bool memoryFirst = order && !std::strcmp(order, "lower_memory");
  auto better=[&](int a,int b) {
    const size_t ka=c[a].slices ? c[a].slices : std::numeric_limits<size_t>::max()-c[a].sliceBytes;
    const size_t kb=c[b].slices ? c[b].slices : std::numeric_limits<size_t>::max()-c[b].sliceBytes;
    if (memoryFirst && c[a].workspaceBytes!=c[b].workspaceBytes) return c[a].workspaceBytes<c[b].workspaceBytes;
    if (ka!=kb) return ka<kb;
    if (c[a].workspaceBytes!=c[b].workspaceBytes) return c[a].workspaceBytes<c[b].workspaceBytes;
    return c[a].scoreUs<c[b].scoreUs;
  };
  int selected=-1;
  for (int i=0;i<n;++i)
    if (c[i].valid && c[i].sliceBytes && std::isfinite(c[i].scoreUs) && c[i].scoreUs>=0 &&
        (!budget || c[i].workspaceBytes<=budget) && c[i].scoreUs<=best*(1+slack) &&
        (selected<0 || better(i,selected))) selected=i;
  return selected;
}
inline bool cocclPaperWorkspaceBudget(size_t* value) {
  *value=0;
  const char* text=std::getenv("COCCL_PAPER_WORKSPACE_BUDGET_BYTES");
  if (!text) return true;
  if (!*text || *text<'0' || *text>'9') return false;
  char* end=nullptr; errno=0;
  unsigned long long parsed=std::strtoull(text,&end,10);
  if (errno || !end || *end || parsed>std::numeric_limits<size_t>::max()) return false;
  *value=(size_t)parsed; return true;
}
#endif
