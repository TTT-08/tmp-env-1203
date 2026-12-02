import os
"""FP32 DP QSGD-style stochastic quantization with a shared maximum rank L2
scale and conservative int32 reduction bounds. This is a local adaptation.
"""
import ctypes as C
from pathlib import Path
import torch,torch.distributed as dist
from common_backend import Native,P,Work
R=Path(__file__).resolve().parent
class Workspace(C.Structure):_fields_=[('input',P),('output',P),('status',P)]
class QuantizedDP:
 def __init__(self,group,control):
  self.group=group;self.world=dist.get_world_size(group);self.native=Native('ncclz',control,group);self.calls=0;self.bytes=0;self.shapes={};self.scale_samples=[];self.stream=torch.cuda.Stream()
  self.lib=C.CDLL(str(R.parent/'build/lib/libncclz_quantized_qsgd.so'));self.lib.benchNcclzBind.argtypes=[C.c_char_p]
  if self.lib.benchNcclzBind(str(self.native.path).encode()):raise RuntimeError('NCCLZ explicit binding failed')
  self.lib.ncclzQuantizedRun.argtypes=[C.c_int,P,P,C.c_size_t,C.c_float,Workspace,P,P];self.lib.ncclzQuantizedRun.restype=C.c_int
 def submit(self,x,y,average=False):
  assert x.dtype==y.dtype==torch.float32 and x.numel()==y.numel()*self.world and x.is_contiguous() and y.is_contiguous()
  ready=torch.cuda.Event();ready.record();done=torch.cuda.Event()
  if x.numel() not in self.shapes:self.shapes[x.numel()]=(torch.empty_like(x,dtype=torch.int32),torch.empty_like(y,dtype=torch.int32),torch.empty(2,device=x.device,dtype=torch.int32))
  qi,qo,status=self.shapes[x.numel()]
  with torch.cuda.stream(self.stream):
   self.stream.wait_event(ready)
   maximum=torch.linalg.vector_norm(x,ord=2);dist.all_reduce(maximum,op=dist.ReduceOp.MAX,group=self.group)
   max_value=float(maximum.item())
   if not torch.isfinite(maximum):raise RuntimeError('nonfinite gradient scale')
   step=max(max_value/(2**20),1e-30)
   self.lib.benchQsgdSetSeed.argtypes=[C.c_uint64]
   self.lib.benchQsgdSetSeed((20261003<<32) ^ (dist.get_rank()*2654435761) ^ self.calls)
   rc=self.lib.ncclzQuantizedRun(2,x.data_ptr(),y.data_ptr(),y.numel(),step,Workspace(qi.data_ptr(),qo.data_ptr(),status.data_ptr()),self.native.comm,self.stream.cuda_stream)
   if rc:raise RuntimeError('NCCLZ quantized call failed '+str(rc))
   self.stream.synchronize()
   if status[0].item()!=0:raise RuntimeError('NCCLZ quantized status '+str(status.tolist()))
   if average:y.div_(self.world)
   done.record();x.record_stream(self.stream);y.record_stream(self.stream)
  self.calls+=1;self.bytes+=x.numel()*4
  if len(self.scale_samples)<16:self.scale_samples.append(dict(common_l2_bound=max_value,step=step))
  return Work(done,(x,y,ready,qi,qo,status))
 def info(self):return dict(method='ncclz',role='dp',calls=self.calls,input_bytes=self.bytes,dtype='float32',quantization='QSGD-style stochastic rounding; common max-rank L2 norm; levels=2^20; common-scale adaptation for int32 SUM, not author artifact',synchronization='global scale reduction, host scale read and status check included',library=str(self.native.path),native_version=self.native.version,workspace_bytes=sum(t.numel()*t.element_size() for v in self.shapes.values() for t in v),scale_samples=self.scale_samples)
 def close(self):torch.cuda.synchronize();self.shapes.clear();self.native.close()
