"""Native ZipCCL All-Gather wrapper with a frozen default and isolated variants."""
import ctypes
import os
from pathlib import Path

import torch
import torch.distributed as dist

from zip_reference import LIB, P, bits_equal, ptr, stream

ROOT=Path(__file__).resolve().parents[1]
LIBAG=ctypes.CDLL(os.environ.get('ZIP_AG_LIBRARY',str(
    ROOT/'build/lib/libzip_native_allgather_default_20260930.so')))
LIBAG.suiteZipBindNccl.argtypes=[ctypes.c_char_p];LIBAG.suiteZipBindNccl.restype=ctypes.c_int
if LIBAG.suiteZipBindNccl(str(ROOT/'build/zipccl/lib/libnccl.so.2').encode()):raise RuntimeError('Zip AG transport binding failed')
LIBAG.zip_ag_candidate_unique_id_bytes.restype=ctypes.c_size_t
LIBAG.zip_ag_candidate_get_unique_id.argtypes=[P,ctypes.c_size_t]
LIBAG.zip_ag_candidate_get_unique_id.restype=ctypes.c_int
LIBAG.zip_ag_candidate_create.argtypes=[ctypes.POINTER(P),ctypes.c_int,ctypes.c_int,
                                        ctypes.c_size_t,P,P]
LIBAG.zip_ag_candidate_create.restype=ctypes.c_int
LIBAG.zip_ag_candidate_destroy.argtypes=[P]
LIBAG.zip_ag_candidate_call.argtypes=[P,P,P,P,P]
LIBAG.zip_ag_candidate_call.restype=ctypes.c_int
LIBAG.zip_ag_candidate_last_payload_bytes.argtypes=[P]
LIBAG.zip_ag_candidate_last_payload_bytes.restype=ctypes.c_size_t
LIBAG.zip_ag_candidate_phase_ms.argtypes=[P,ctypes.POINTER(ctypes.c_float),ctypes.c_size_t]
LIBAG.zip_ag_candidate_phase_ms.restype=ctypes.c_int


class NativeAllGatherCandidate:
    def __init__(self,n,sigma_dtype=None,group=None,control=None):
        self.n=n;self.world=dist.get_world_size(group);self.rank=dist.get_rank(group)
        self.group=group;self.control=control;self.members=dist.get_process_group_ranks(group) if group is not None else list(range(self.world))
        if not 0<n<=0xffffffff:raise ValueError('candidate count out of range')
        self.sigma_dtype=sigma_dtype or os.environ.get('ZIP_AG_SIGMA_DTYPE','bf16')
        if self.sigma_dtype not in ('fp32','bf16'):
            raise ValueError('AG sigma dtype must be fp32 or bf16')
        self.handle=P();self.trace=os.environ.get('ZIP_AG_CANDIDATE_TRACE','0')=='1'
        self.base=torch.empty(1,device='cuda',dtype=torch.int32)
        self.stride=LIB.zip_static_bytes(n)
        self.padded=(n+1023)//1024*1024
        if self.trace:
            self.sigma_start=torch.cuda.Event(enable_timing=True)
            self.sigma_end=torch.cuda.Event(enable_timing=True)
        def unique_id():
            size=LIBAG.zip_ag_candidate_unique_id_bytes()
            buffer=ctypes.create_string_buffer(size)
            if self.rank==0:
                code=LIBAG.zip_ag_candidate_get_unique_id(buffer,size)
                if code:raise RuntimeError(f'AG candidate NCCL ID error {code}')
                item=bytes(buffer.raw)
            else:item=None
            items=[item]
            dist.broadcast_object_list(items,src=self.members[0],group=self.control)
            return ctypes.create_string_buffer(items[0],size)
        static_id,dynamic_id=unique_id(),unique_id()
        code=LIBAG.zip_ag_candidate_create(ctypes.byref(self.handle),self.rank,
                                            self.world,n,static_id,dynamic_id)
        if code:raise RuntimeError(f'AG candidate initialization error {code}')

    def __call__(self,x,out):
        if self.trace:self.sigma_start.record()
        sigma=(x if self.sigma_dtype=='bf16' else x.float()).std(unbiased=False)
        base=(torch.log2(sigma.float().clamp_min(1e-30))+121.65).round()
        self.base.copy_(torch.nan_to_num(base,nan=122,posinf=249).clamp(0,249).int())
        if self.trace:self.sigma_end.record()
        code=LIBAG.zip_ag_candidate_call(self.handle,P(ptr(x)),P(ptr(out)),
                                          P(ptr(self.base)),P(stream()))
        if code:raise RuntimeError(f'AG candidate call error {code}')
        return out

    def payload_bytes(self):
        return LIBAG.zip_ag_candidate_last_payload_bytes(self.handle)

    def phase_report(self):
        if not self.trace:return None
        values=(ctypes.c_float*5)()
        code=LIBAG.zip_ag_candidate_phase_ms(self.handle,values,5)
        if code:raise RuntimeError(f'AG candidate phase error {code}')
        result=dict(zip(('encode','static_allgather','metadata_allgather',
                         'dynamic_allgather','decode'),map(float,values)))
        result['sigma_and_base']=self.sigma_start.elapsed_time(self.sigma_end)
        return result

    def workspace_bytes(self):
        # Device scratch only: send/receive sections, counts, metadata,
        # receive bases, and the Python-owned local base.
        return ((self.world+1)*(self.stride+self.padded)
                +4+8+8*self.world+4*self.world+4)

    def close(self):
        if self.handle:
            torch.cuda.synchronize()
            LIBAG.zip_ag_candidate_destroy(self.handle)
            self.handle=P()

    def __del__(self):
        try:self.close()
        except Exception:pass
