"""Scoped local-paper Zip AR and native Uzip BF16 AR; no COCCL codec."""
import ctypes as C,importlib.util,json,os
from pathlib import Path
import torch,torch.distributed as dist
from common_backend import Native,Work,P,I,Z
R=Path(__file__).resolve().parent
class ScopedDist:
 def __init__(self,group,control):
  self.group=group;self.control=control;self.members=dist.get_process_group_ranks(group)
  self.raw_all_reduce=dist.all_reduce
 def get_world_size(self,*args):return len(self.members)
 def get_rank(self,*args):return self.members.index(dist.get_rank())
 def broadcast_object_list(self,items,src=0,**kwargs):return dist.broadcast_object_list(items,src=self.members[src],group=self.control)
 def __getattr__(self,name):
  value=self.raw_all_reduce if name=='all_reduce' else getattr(dist,name)
  if name in ['all_reduce','all_gather_into_tensor','all_to_all_single','reduce_scatter_tensor','barrier']:
   def scoped(*args,**kwargs):kwargs.setdefault('group',self.group);return value(*args,**kwargs)
   return scoped
  if name=='new_group':raise RuntimeError('unscoped group creation prohibited in Zip native TP route')
  return value
class TPBackend:
 def __init__(self,method,group,control):
  assert method in ['zip','uccl'];self.method=method;self.group=group;self.control=control;self.calls=0;self.bytes=0;self.contexts={};self.stream=torch.cuda.Stream();self.native=None
  if method=='uccl':
   self.native=Native(method,control,group);self.native.lib.ncclAllReduce.argtypes=[P,P,Z,I,I,P,P];self.native.lib.ncclAllReduce.restype=I
  else:
   spec=importlib.util.spec_from_file_location('zip_tp_scoped_'+str(id(self)),R/'zip_reference_scoped.py');self.module=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.module)
   self.module.GROUP=group;self.module.CONTROL=control;self.module.dist=ScopedDist(group,control)
 def submit(self,x,y):
  assert x.dtype==y.dtype==torch.bfloat16 and x.is_contiguous() and y.is_contiguous() and x.numel()==y.numel()
  ready=torch.cuda.Event();ready.record();done=torch.cuda.Event()
  if self.method=='zip' and x.numel() not in self.contexts:self.contexts[x.numel()]=self.module.Collective('allreduce',x.numel(),mode='compressed',transport='native')
  with torch.cuda.stream(self.stream):
   self.stream.wait_event(ready)
   if self.native:self.native.check(self.native.lib.ncclAllReduce(x.data_ptr(),y.data_ptr(),x.numel(),9,0,self.native.comm,self.stream.cuda_stream))
   else:self.contexts[x.numel()].compressed(x,y)
   done.record();x.record_stream(self.stream);y.record_stream(self.stream)
  self.calls+=1;self.bytes+=x.numel()*x.element_size();return Work(done,(x,y,ready))
 def info(self):return dict(method=self.method,role='tp',dtype='bfloat16',calls=self.calls,input_bytes=self.bytes,members=dist.get_process_group_ranks(self.group),algorithm='local Zip reproduction RS+AG' if self.method=='zip' else 'native Uzip NCCL AR; codec subject to NET/dtype eligibility',scope='no COCCL codec; same BF16 input/output; reduction order may differ')
 def close(self):
  torch.cuda.synchronize();self.contexts.clear()
  if self.native:self.native.close()
