#include "core/tuning/coccl_pipeline_candidate.h"
#include <cassert>
#include <cstdlib>
#include <limits>
int main(){
  cocclPipelineCandidate c[4];
  c[0]={1024,100.,8000,true,1};
  c[1]={512,101.,4000,true,2};
  c[2]={256,102.9,2000,true,4};
  c[3]={128,104.,1000,true,8};
  unsetenv("LOOMRT_TIE_BREAK_POLICY");
  assert(cocclSelectPipelineCandidate(c,4,0)==0);
  setenv("LOOMRT_TIE_BREAK_POLICY","lower_memory",1);
  assert(cocclSelectPipelineCandidate(c,4,0)==2); // 4% slower candidate excluded.
  assert(cocclSelectPipelineCandidate(c,4,0,0.)==0);
  assert(cocclSelectPipelineCandidate(c,4,3000)==3); // Best feasible score changes.
  assert(cocclSelectPipelineCandidate(c,4,500)==-1);
  setenv("LOOMRT_TIE_BREAK_POLICY","fewer_slices",1);
  c[1].slices=1;c[1].scoreUs=100.;assert(cocclSelectPipelineCandidate(c,4,0)==1);
  c[1].scoreUs=std::numeric_limits<double>::quiet_NaN();assert(cocclSelectPipelineCandidate(c,4,0)==0);
  assert(cocclSelectPipelineCandidate(nullptr,0,0)==-1);
  setenv("LOOMRT_TIE_BREAK_POLICY","invalid",1);assert(cocclSelectPipelineCandidate(c,4,0)==-1);
  unsetenv("LOOMRT_TIE_BREAK_POLICY");
  setenv("LOOMRT_TIE_BREAK","lower_memory",1);
  assert(cocclSelectPipelineCandidate(c,4,0)==2);
  setenv("LOOMRT_TIE_BREAK_POLICY","fewer_slices",1);
  assert(cocclSelectPipelineCandidate(c,4,0)==-1);
}
