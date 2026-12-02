"""Direct async COCCL DP-RS2 / TP-AR2. Events measure execution envelopes,
not proof of simultaneous GPU kernels. Pool ownership remains per communicator.
"""
import ctypes as C,json,os,time
from pathlib import Path
import torch,torch.distributed as dist
R=Path(__file__).resolve().parent
V=C.c_void_p;I=C.c_int;Z=C.c_size_t;U=C.c_ulonglong
class Id(C.Structure):_fields_=[('data',C.c_char*128)]
contexts=[];events=[];pending_events=[];max_pending=0;cross_pending=0;epoch=None
original_all_reduce=dist.all_reduce
class Work:
 def __init__(self,event,refs):self.event=event;self.refs=refs
 def wait(self):torch.cuda.current_stream().wait_event(self.event);return True
 def is_completed(self):return self.event.query()
class CocclBackend:
 def __init__(self,method,codec,group,control,role='dp'):
  assert method=='coccl'
  self.role=role;self.codec=codec;self.group=group;self.rank=dist.get_rank(group);self.world=dist.get_world_size(group);self.stream=torch.cuda.Stream();self.buffers={};self.calls=0;self.records=[]
  self.path=R.parent/'build/lib'/os.environ.get('BENCH_NEW_LIBRARY','libnccl_opt.so');self.lib=C.CDLL(str(self.path),mode=os.RTLD_LOCAL|os.RTLD_DEEPBIND)
  for n,args in {'ncclGetUniqueId':[V],'ncclCommInitRank':[V,I,Id,I],'ncclCommDestroy':[V],'cocclAllGatherComp':[V,V,Z,I,V,V],'cocclReduceScatterCompTwoShot':[V,V,Z,I,I,V,V],'cocclAllReduceCompTwoShot':[V,V,Z,I,I,V,V],'cocclUnifiedMemoryStats':[C.POINTER(U),Z],'cocclCommunicationInventory':[V,C.POINTER(U),Z],'cocclBudgetFinishCall':[I]}.items():
   f=getattr(self.lib,n);f.argtypes=args;f.restype=I
  uid=Id()
  if self.rank==0:self.check(self.lib.ncclGetUniqueId(C.byref(uid)))
  values=[bytes(uid) if self.rank==0 else None];src=dist.get_process_group_ranks(group)[0]
  dist.broadcast_object_list(values,src=src,group=control);uid=Id.from_buffer_copy(values[0]);self.comm=V();self.check(self.lib.ncclCommInitRank(C.byref(self.comm),self.world,uid,self.rank));contexts.append(self)
 def check(self,c):
  if c:raise RuntimeError(f'{self.role} COCCL error {c}')
 def submit(self,x,y,average=False):
  global epoch,max_pending,cross_pending,pending_events
  assert x.is_contiguous() and y.is_contiguous() and x.dtype==y.dtype
  dtype={torch.float32:7,torch.bfloat16:9}[x.dtype]
  if self.role=='dp':assert dtype==7 and x.numel()==y.numel()*self.world
  elif self.role=='ag':assert y.numel()==x.numel()*self.world
  else:assert x.numel()==y.numel() and x.numel()%self.world==0
  if epoch is None:epoch=torch.cuda.Event(enable_timing=True);epoch.record()
  ready=torch.cuda.Event();ready.record();begin=torch.cuda.Event(enable_timing=True);done=torch.cuda.Event(enable_timing=True)
  key=(y.numel(),y.dtype)
  if key not in self.buffers:self.buffers[key]=torch.empty_like(y)
  temp=self.buffers[key];pending=[v for v in pending_events if not v['end'].query()];pending_events=pending
  max_pending=max(max_pending,len(pending)+1)
  if any(v['role']!=self.role for v in pending):cross_pending+=1
  with torch.cuda.stream(self.stream):
   self.stream.wait_event(epoch);self.stream.wait_event(ready);begin.record()
   self.execute(x,temp,dtype)
   if average:temp.div_(self.world)
   y.copy_(temp.view_as(y));done.record();x.record_stream(self.stream);y.record_stream(self.stream);temp.record_stream(self.stream)
  events.append(dict(role=self.role,start=begin,end=done,bytes=x.numel()*x.element_size()))
  pending_events.append(events[-1])
  if len(events)>30000:raise RuntimeError('event audit bound exceeded')
  self.calls+=1
  if len(self.records)<30:self.records.append(dict(elements=x.numel(),dtype=str(x.dtype),bytes=x.numel()*x.element_size()))
  return Work(done,(x,y,temp,ready))
 def execute(self,x,temp,dtype):
  if self.role=='ag':
   self.check(self.lib.cocclAllGatherComp(x.data_ptr(),temp.data_ptr(),x.numel(),dtype,self.comm,self.stream.cuda_stream));return
  fn=self.lib.cocclReduceScatterCompTwoShot if self.role=='dp' else self.lib.cocclAllReduceCompTwoShot
  self.check(fn(x.data_ptr(),temp.data_ptr(),temp.numel() if self.role=='dp' else x.numel(),dtype,0,self.comm,self.stream.cuda_stream))
 def info(self):
  v=(U*5)();self.check(self.lib.cocclCommunicationInventory(self.comm,v,5))
  return dict(memory_snapshot=stats(),role=self.role,codec=self.codec,calls=self.calls,group=dist.get_process_group_ranks(self.group),samples=self.records,communicators=int(v[4]),staging_bytes=sum(x.numel()*x.element_size() for x in self.buffers.values()),algorithm='RS2' if self.role=='dp' else 'AG' if self.role=='ag' else 'AR2',depth=1)
 def close(self):
  torch.cuda.synchronize();self.buffers.clear();self.check(self.lib.ncclCommDestroy(self.comm))
def stats():
 if not contexts:return {}
 if not isinstance(contexts[0],CocclBackend) or isinstance(contexts[0],ExternalBackend):return {'available':False,'reason':'COCCL-specific counters not exported by this backend'}
 a=(U*8)();contexts[0].check(contexts[0].lib.cocclUnifiedMemoryStats(a,8))
 values=dict(zip(['pool_bytes','pool_peak_bytes','active_bytes','active_leases','scratch_peak_bytes','persistent_bytes','budget_rejections','pool_trims'],map(int,a)))
 f=contexts[0].lib.cocclStageLifetimeStats;f.argtypes=[C.POINTER(U),Z];f.restype=I
 b=(U*4)();contexts[0].check(f(b,4));values['stage_lifetime']=dict(zip(['borrow_calls','borrow_bytes','fallback_calls','fallback_bytes'],map(int,b)));return values
def trim():
 if contexts:contexts[0].check(contexts[0].lib.cocclBudgetFinishCall(1))
def audit():
 torch.cuda.synchronize();out=[dict(role=v['role'],start_ms=epoch.elapsed_time(v['start']),end_ms=epoch.elapsed_time(v['end']),bytes=v['bytes']) for v in events]
 dp=[v for v in out if v['role']=='dp'];tp=[v for v in out if v['role']=='tp'];pairs=0;duration=0.;j=0
 for d in dp:
  while j<len(tp) and tp[j]['end_ms']<=d['start_ms']:j+=1
  k=j
  while k<len(tp) and tp[k]['start_ms']<d['end_ms']:
   overlap=min(d['end_ms'],tp[k]['end_ms'])-max(d['start_ms'],tp[k]['start_ms'])
   if overlap>0:pairs+=1;duration+=overlap
   k+=1
 return dict(max_pending_events=max_pending,cross_role_pending_submissions=cross_pending,envelope_overlap_pairs=pairs,envelope_overlap_ms=duration,warning='Event intervals include queued waits and host gaps; not proof of kernel-level simultaneous execution',intervals=out)
tp_context=None;tp_controls=None
def tp_hook(tensor,op=dist.ReduceOp.SUM,group=None,async_op=False,**kwargs):
 global tp_context,tp_controls
 from megatron.core import parallel_state as ps
 target=ps.get_tensor_model_parallel_group()
 if group is not target or op!=dist.ReduceOp.SUM or tensor.dtype not in (torch.float32,torch.bfloat16) or tensor.numel()<4096 or target.size()==1:
  return original_all_reduce(tensor,op=op,group=group,async_op=async_op,**kwargs)
 if not tensor.is_contiguous():raise RuntimeError('noncontiguous TP tensor not supported')
 if tp_context is None:
  size=target.size();tp_controls={}
  for start in range(0,dist.get_world_size(),size):
   members=list(range(start,start+size));ctrl=dist.new_group(ranks=members,backend='gloo')
   if dist.get_rank() in members:tp_controls['local']=ctrl;assert members==dist.get_process_group_ranks(target)
  tp_context=Backend(os.environ['INTRO_METHOD'],'dietgpu',target,tp_controls['local'],'tp')
  # Exactly representable BF16 pattern; validates real TP SUM before training.
  check=(torch.arange(16384,device=tensor.device,dtype=torch.float32).remainder(31)+dist.get_rank(target)).div_(32).to(torch.bfloat16)
  ref=check.clone();original_all_reduce(ref,group=target)
  tp_context.submit(check,check).wait();torch.cuda.synchronize()
  error=float((check.float()-ref.float()).abs().max())
  if error!=0:raise RuntimeError(f'TP DietGPU BF16 numerical gate failed: {error}')
  print('PROGRESS TP_CODEC_GATE '+json.dumps(dict(rank=dist.get_rank(),max_abs_error=error)),flush=True)
 w=tp_context.submit(tensor,tensor)
 if async_op:return w
 w.wait();return None

class ExternalBackend(CocclBackend):
 def __init__(self,method,codec,group,control,role='dp'):
  self.method=method;self.role=role;self.codec=codec;self.group=group;self.rank=dist.get_rank(group);self.world=dist.get_world_size(group)
  self.stream=torch.cuda.Stream();self.buffers={};self.calls=0;self.records=[];self.plans={}
  members=dist.get_process_group_ranks(group);local_world=int(os.environ['LOCAL_WORLD_SIZE'])
  self.nodes=len({r//local_world for r in members});self.local=self.world//self.nodes
  self.path=R.parent/'build/lib'/('libnccl_old.so' if method=='old' else 'libbackend_'+method+'.so')
  self.lib=C.CDLL(str(self.path),mode=os.RTLD_LOCAL|os.RTLD_DEEPBIND)
  for n,args in {'ncclGetUniqueId':[V],'ncclCommInitRank':[V,I,Id,I],'ncclCommDestroy':[V]}.items():
   f=getattr(self.lib,n);f.argtypes=args;f.restype=I
  uid=Id()
  if self.rank==0:self.check(self.lib.ncclGetUniqueId(C.byref(uid)))
  values=[bytes(uid) if self.rank==0 else None]
  dist.broadcast_object_list(values,src=members[0],group=control);uid=Id.from_buffer_copy(values[0]);self.comm=V()
  self.check(self.lib.ncclCommInitRank(C.byref(self.comm),self.world,uid,self.rank))
  self.legacy_native=method=='old' and role=='dp' and codec=='sdp4bit'
  self.api=C.CDLL(str(R.parent/'build/lib'/('libold_pack.so' if self.legacy_native else 'libtyped_codec_debug.so' if os.environ.get('BENCH_TYPED_API_DEBUG')=='1' else 'libminimal_codec_api.so')))
  if self.legacy_native:
   self.api.oldPackedCreate.argtypes=[C.c_char_p,I,Z,I,I,V];self.api.oldPackedCreate.restype=V
   self.api.oldPackedRun.argtypes=[V,V,V,V];self.api.oldPackedRun.restype=I
   self.api.oldPackedLastError.restype=C.c_char_p;self.api.oldPackedDestroy.argtypes=[V]
   self.api.oldPackedStats.argtypes=[V,C.POINTER(U),Z];self.api.oldPackedStats.restype=I
  else:
   self.api.benchTypedCodecCreate.argtypes=[C.c_char_p,C.c_char_p,C.c_char_p,C.c_char_p,I,Z,I,I,I,I,V,I];self.api.benchTypedCodecCreate.restype=V
   self.api.benchNativeCodecRun.argtypes=[V,V,V,V];self.api.benchNativeCodecRun.restype=I
   self.api.benchNativeCodecLastError.restype=C.c_char_p;self.api.benchNativeCodecDestroy.argtypes=[V]
   self.api.benchNativeCodecStats.argtypes=[V,C.POINTER(U),Z];self.api.benchNativeCodecStats.restype=I
  contexts.append(self)
 def execute(self,x,temp,dtype):
  key=(x.numel(),dtype)
  if key not in self.plans:
   if self.legacy_native:
    os.environ['BENCH_DP_LOCAL_WORLD_SIZE']=str(self.local)
    plan=self.api.oldPackedCreate(str(self.path).encode(),2,x.numel(),self.world,1,self.comm)
   else:
    cfg='probBits=10,batchFrames=16' if self.codec=='dietgpu' else 'groupCount=32,quantBits=4,quantType=Symmetric,hadamard=true,pipelineSize=1,subAdd=false'
    plan=self.api.benchTypedCodecCreate(str(self.path).encode(),str(R.parent/'build/plugins'/('lib'+self.codec+'.so')).encode(),self.codec.encode(),cfg.encode(),2 if self.role=='dp' else 0 if self.role=='ag' else 3,x.numel(),self.rank,self.world,torch.cuda.current_device(),self.nodes,self.comm,dtype)
   if not plan:raise RuntimeError((self.api.oldPackedLastError() if self.legacy_native else self.api.benchNativeCodecLastError()).decode())
   self.plans[key]=(plan,None)
  plan,previous=self.plans[key]
  if os.environ.get('BENCH_ALIGNED_ASYNC')!='1' and previous is not None and not previous.query():previous.synchronize()
  rc=(self.api.oldPackedRun if self.legacy_native else self.api.benchNativeCodecRun)(plan,x.data_ptr(),temp.data_ptr(),self.stream.cuda_stream)
  if rc:raise RuntimeError((self.api.oldPackedLastError() if self.legacy_native else self.api.benchNativeCodecLastError()).decode())
  done=torch.cuda.Event();done.record();self.plans[key]=(plan,done)
 def info(self):
  stats=[]
  if self.legacy_native:
   for key,(plan,event) in self.plans.items():
    v=(U*5)();self.check(self.api.oldPackedStats(plan,v,5));stats.append(dict(elements=key[0],dtype=key[1],legacy_pack_counters=list(v)))
  if not self.legacy_native:
   for key,(plan,event) in self.plans.items():
    v=(U*9)();self.check(self.api.benchNativeCodecStats(plan,v,9));stats.append(dict(elements=key[0],dtype=key[1],counters=list(v)))
  return dict(method=self.method,role=self.role,codec=self.codec,calls=self.calls,group=dist.get_process_group_ranks(self.group),
   samples=self.records,staging_bytes=sum(x.numel()*x.element_size() for x in self.buffers.values()),plan_stats=stats,
   algorithm='legacy native RS2 plus hierarchical pack' if self.legacy_native else 'host codec RS' if self.role=='dp' else 'host codec AG' if self.role=='ag' else 'host codec RS+AG AllReduce',
   depth=1,library=str(self.path),metadata_exchange='same-backend grouped P2P' if os.environ.get('BENCH_METADATA_P2P')=='1' and self.nodes==1 and self.world>2 else 'same-backend AllGather',scope='local codec-adapted backend; not original paper persistent kernel fusion; legacy TP DietGPU uses adapter')
 def close(self):
  torch.cuda.synchronize()
  for plan,event in self.plans.values():(self.api.oldPackedDestroy if self.legacy_native else self.api.benchNativeCodecDestroy)(plan)
  self.plans.clear();self.buffers.clear()
  if not self.legacy_native:
   self.api.benchHierCommRelease.argtypes=[V];self.api.benchHierCommRelease.restype=I;self.check(self.api.benchHierCommRelease(self.comm))
  self.check(self.lib.ncclCommDestroy(self.comm))
def Backend(method,codec,group,control,role='dp'):
 return (CocclBackend if method=='coccl' else ExternalBackend)(method,codec,group,control,role)

class RawOutput:
 def __init__(self,p,count):self.p=p;self.count=count
 def data_ptr(self):return self.p.value
 def numel(self):return self.count
class UncachedLegacy(ExternalBackend):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.allocations=0;self.releases=0;self.max_plan_workspace=0;self.max_plan_scratch=0;self.last_core_stats=None
  self.rt=C.CDLL('libcudart.so.12')
  self.rt.cudaMalloc.argtypes=[C.POINTER(V),Z];self.rt.cudaFree.argtypes=[V]
  self.rt.cudaMemcpyAsync.argtypes=[V,V,Z,I,V]
 def submit(self,x,y,average=False):
  global epoch,max_pending,cross_pending,pending_events
  assert x.is_contiguous() and y.is_contiguous() and x.dtype==y.dtype
  dtype={torch.float32:7,torch.bfloat16:9}[x.dtype]
  assert (y.numel()==x.numel()*self.world) if self.role=='ag' else (x.numel()==y.numel()*(self.world if self.role=='dp' else 1))
  ready=torch.cuda.Event();ready.record()
  if epoch is None:epoch=torch.cuda.Event(enable_timing=True);epoch.record()
  begin=torch.cuda.Event(enable_timing=True);done=torch.cuda.Event(enable_timing=True)
  pending_events=[v for v in pending_events if not v['end'].query()]
  max_pending=max(max_pending,len(pending_events)+1)
  if any(v['role']!=self.role for v in pending_events):cross_pending+=1
  pointer=V();self.check(self.rt.cudaMalloc(C.byref(pointer),y.numel()*y.element_size()));self.allocations+=1
  try:
   with torch.cuda.stream(self.stream):
    self.stream.wait_event(ready);self.stream.wait_event(epoch);begin.record()
    self.execute(x,RawOutput(pointer,y.numel()),dtype)
    self.check(self.rt.cudaMemcpyAsync(y.data_ptr(),pointer,y.numel()*y.element_size(),3,self.stream.cuda_stream))
    if average:y.div_(self.world)
    done.record();x.record_stream(self.stream);y.record_stream(self.stream)
   done.synchronize()
   for plan,ev in self.plans.values():
    if self.legacy_native:
     v=(U*5)();self.check(self.api.oldPackedStats(plan,v,5));self.max_plan_workspace=max(self.max_plan_workspace,int(v[0]))
     self.api.oldPackedDestroy(plan)
    else:
     v=(U*9)();self.check(self.api.benchNativeCodecStats(plan,v,9))
     assert v[1]==0 and v[2]==0 and v[3]==v[4], 'codec scratch/cache was retained'
     self.max_plan_workspace=max(self.max_plan_workspace,int(v[0]));self.max_plan_scratch=max(self.max_plan_scratch,int(v[1]))
     self.api.benchNativeCodecDestroy(plan)
   self.plans.clear()
  finally:
   self.check(self.rt.cudaFree(pointer));self.releases+=1
  self.calls+=1
  if len(self.records)<30:self.records.append(dict(elements=x.numel(),dtype=str(x.dtype),bytes=x.numel()*x.element_size()))
  events.append(dict(role=self.role,start=begin,end=done,bytes=x.numel()*x.element_size()));pending_events.append(events[-1])
  return Work(done,(x,y,ready))
 def info(self):
  v=(U*8)()
  if self.last_core_stats is not None:v=self.last_core_stats
  r=super().info()
  r.update(variant='minimal adapter without plan/codec/staging cache; original legacy core reuse retained; external native compression bypassed',
   core_stats={'available':False,'original_legacy_core_reuse_retained':self.method=='old'},
   raw_staging_allocations=self.allocations,raw_staging_frees=self.releases,retained_plans=len(self.plans),
   maximum_adapter_workspace_bytes=self.max_plan_workspace,maximum_adapter_retained_scratch_bytes=self.max_plan_scratch)
  return r
def Backend(method,codec,group,control,role='dp'):
 assert method in ('old','coccl')
 legacy=ExternalBackend if os.environ.get('BENCH_ALIGNED_ASYNC')=='1' else UncachedLegacy
 return (CocclBackend if method=='coccl' else legacy)(method,codec,group,control,role)
