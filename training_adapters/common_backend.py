"""Lossless BF16 parameter AllGather; native implementations stay identifiable.

Only the world DP group is supported in this first integration. FP32 gradient
reductions are left to the framework's original NCCL. No quantization is added.
"""
import ctypes, json, os, sys
from pathlib import Path
import torch
import torch.distributed as dist

ROOT=Path(__file__).resolve().parent
LY=Path(__file__).resolve().parents[1]
BASE=Path(__file__).resolve().parents[1]
P=ctypes.c_void_p; I=ctypes.c_int; Z=ctypes.c_size_t
class UniqueId(ctypes.Structure):
    _fields_=[('internal',ctypes.c_char*128)]

class Native:
    def __init__(self, method, control, group=None):
        self.method=method;self.world=dist.get_world_size(group);self.rank=dist.get_rank(group)
        self.members=dist.get_process_group_ranks(group) if group is not None else list(range(self.world))
        paths={'uccl':LY/'build/ucclzip/lib/libnccl.so.2',
               'ncclz':LY/'build/ncclz/lib/libnccl.so.2',
               'ncclz_frame':LY/'build/ncclz/lib/libnccl.so.2',
               'coccl':BASE/'build/runtime/lib/libnccl.so.2'}
        self.path=paths[method]
        # The separate communicator must call the same library that created it.
        self.lib=ctypes.CDLL(str(self.path),mode=os.RTLD_LOCAL|os.RTLD_DEEPBIND)
        signatures={'ncclGetUniqueId':([P],I),'ncclCommInitRank':([P,I,UniqueId,I],I),
            'ncclAllGather':([P,P,Z,I,P,P],I),'ncclCommDestroy':([P],I),
            'ncclGetVersion':([P],I),'ncclGetErrorString':([I],ctypes.c_char_p)}
        for n,(args,ret) in signatures.items():
            f=getattr(self.lib,n);f.argtypes=args;f.restype=ret
        ident=UniqueId()
        if self.rank==0:self.check(self.lib.ncclGetUniqueId(ctypes.byref(ident)))
        ids=[bytes(ident) if self.rank==0 else None]
        dist.broadcast_object_list(ids,src=self.members[0],group=control)
        ident=UniqueId.from_buffer_copy(ids[0]);self.comm=P()
        self.check(self.lib.ncclCommInitRank(ctypes.byref(self.comm),self.world,ident,self.rank))
        v=I();self.check(self.lib.ncclGetVersion(ctypes.byref(v)));self.version=v.value
        self.fn=self.lib.ncclAllGather
        if method=='coccl':
            self.fn=self.lib.cocclAllGatherComp;self.fn.argtypes=[P,P,Z,I,P,P];self.fn.restype=I
    def check(self,code):
        if code:raise RuntimeError(f'{self.method} NCCL error {code}: {self.lib.ncclGetErrorString(code)}')
    def __call__(self,x,out):
        self.check(self.fn(x.data_ptr(),out.data_ptr(),x.numel(),9,self.comm,
                          torch.cuda.current_stream().cuda_stream))
    def close(self):
        if self.comm:self.check(self.lib.ncclCommDestroy(self.comm));self.comm=P()

class Work:
    def __init__(self,event,refs):self.event=event;self.refs=refs
    def wait(self):
        torch.cuda.current_stream().wait_event(self.event)
        return True
    def is_completed(self):return self.event.query()

class Backend:
    def __init__(self, method,group=None,control=None):
        self.method=method;self.rank=dist.get_rank(group);self.world=dist.get_world_size(group)
        self.group=group;self.owns_control=control is None
        self.control=control if control is not None else dist.new_group(backend='gloo')
        self.stream=torch.cuda.Stream();self.contexts={};self.native=None;self.calls=0;self.pending=[]
        if method not in ('zip','raw'):self.native=Native(method,self.control,self.group)
        if method=='zip':
            sys.path.insert(0,str(LY))
            from zip_ag_group import NativeAllGatherCandidate
            self.factory=NativeAllGatherCandidate
    def submit(self,x,out,force_sync=False):
        if x.dtype!=torch.bfloat16 or out.dtype!=x.dtype or not x.is_contiguous() or not out.is_contiguous():
            raise ValueError('common AG requires contiguous BF16')
        if out.numel()!=x.numel()*self.world:raise ValueError('AG size mismatch')
        n=x.numel()
        if self.method=='zip' and n not in self.contexts:self.contexts[n]=self.factory(n,group=self.group,control=self.control)
        self.pending=[w for w in self.pending if not w.is_completed()]
        ready=torch.cuda.Event();ready.record();done=torch.cuda.Event()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(ready)
            if self.method=='raw':dist.all_gather_into_tensor(out,x,group=self.group)
            elif self.method=='zip':self.contexts[n](x,out)
            else:self.native(x,out)
            done.record()
            x.record_stream(self.stream);out.record_stream(self.stream)
        w=Work(done,(x,out,ready));self.pending.append(w);self.calls+=1
        if force_sync:w.wait()
        return w
    def info(self):
        return dict(method=self.method,group_members=dist.get_process_group_ranks(self.group) if self.group is not None else list(range(self.world)),allgather_dtype='bfloat16',semantics='bitwise_lossless',
            calls=self.calls,shape_contexts=len(self.contexts),
            library=str(self.native.path) if self.native else 'framework NCCL / Zip native extension',
            native_version=self.native.version if self.native else None,
            explicit_workspace_bytes=sum(c.workspace_bytes() for c in self.contexts.values()),
            workspace_scope='Zip codec scratch only; NCCL and other native allocations not counted here',
            ncclz_policy='time_REA' if self.method=='ncclz' else 'frame_enabled' if self.method=='ncclz_frame' else None)
    def close(self):
        torch.cuda.synchronize()
        for c in self.contexts.values():c.close()
        self.contexts.clear()
        if self.native:self.native.close()
        if self.owns_control:dist.destroy_process_group(self.control)
