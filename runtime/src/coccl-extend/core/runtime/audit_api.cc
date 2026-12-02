#include "paper_memory_api.h"
extern "C" __attribute__((visibility("default"))) int benchPoolAudit(unsigned long long* out,size_t n){
 if(!out||n<34)return (int)ncclInvalidArgument;
 PaperMemoryStats s;auto r=paperMemorySnapshot(&s);if(r!=ncclSuccess)return (int)r;
 for(int i=0;i<10;i++){out[i]=s.calls[i];out[i+10]=s.bytes[i];}
 size_t extra[]={s.pool_physical,s.pool_virtual,s.registered_logical,s.registered_physical,s.active_lease_bytes,s.active_leases,
  s.pool_blocks,s.pool_count,s.codec_persistent_live,s.codec_scratch_call_peak,s.pool_physical_peak,s.symmetric_windows,s.ordinary_handles,0};
 for(int i=0;i<14;i++)out[20+i]=extra[i];return 0;
}
extern "C" __attribute__((visibility("default"))) int benchPoolReset(int mode){return (int)paperMemoryReset(mode);}
