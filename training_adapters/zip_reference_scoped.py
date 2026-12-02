"""Paper-based ZipCCL reference: exponent bitplanes and split payload collectives.

Not author code. Native/compressed profiling and all buffer capacities are exposed.
"""
import ctypes,pathlib,time,os
import torch
import torch.distributed as dist
from communication_capabilities import CAPABILITIES

CAPABILITY=CAPABILITIES['zipccl']

ROOT=pathlib.Path(__file__).resolve().parents[1]
LIB=ctypes.CDLL(str(ROOT/'build/lib/libzip_reference.so'))
P=ctypes.c_void_p;Z=ctypes.c_size_t;I=ctypes.c_int
LIB.zip_static_bytes.argtypes=[Z];LIB.zip_static_bytes.restype=Z
LIB.zip_encode.argtypes=[P,P,P,P,P,Z,I,P];LIB.zip_encode.restype=I
LIB.zip_encode_tiled.argtypes=LIB.zip_encode.argtypes;LIB.zip_encode_tiled.restype=I
LIB.zip_decode.argtypes=[P,P,P,P,Z,I,Z,P];LIB.zip_decode.restype=I
LIB.zip_decode_tiled.argtypes=LIB.zip_decode.argtypes;LIB.zip_decode_tiled.restype=I
def check(code):
    if code:raise RuntimeError('CUDA codec error '+str(code))
def ptr(x):return x.data_ptr()
def stream():return torch.cuda.current_stream().cuda_stream
def bits_equal(a,b):return torch.equal(a.view(torch.int16),b.view(torch.int16))

_META_GROUP=None
def metadata_group():
    # The static NCCL collective uses the default communicator. A second
    # communicator lets the tiny size exchange and subsequent dynamic P2P
    # advance while the fixed-size static section is still in flight.
    global _META_GROUP
    if _META_GROUP is None:_META_GROUP=dist.new_group(backend='nccl')
    return _META_GROUP

def fit_cost(samples):
    """Fit paper §5.2's T(d)=alpha+beta*d from two (bytes, seconds) pairs."""
    (d0,t0),(d1,t1)=samples
    if d1<=d0 or d0<=0:raise ValueError('cost-model sample sizes must increase')
    # A slower small sample is measurement noise for a nonnegative bandwidth
    # slope. Use the larger sample's observed latency as the constant estimate.
    if t1<=t0:return t1,0.0
    beta=max(0.0,(t1-t0)/(d1-d0))
    return max(0.0,t1-beta*d1),beta

def predict_cost(cost,bytes_):
    return cost[0]+cost[1]*bytes_

class Codec:
    def __init__(self,n,peers=1,trace_gpu=False):
        if not isinstance(n,int) or n<=0 or not isinstance(peers,int) or peers<=0:
            raise ValueError('n and peers must be positive integers')
        self.n=n;self.peers=peers;self.padded=(n+1023)//1024*1024
        self.stride=LIB.zip_static_bytes(n)
        self.static=torch.empty((peers,self.stride),device='cuda',dtype=torch.uint8)
        self.dynamic=torch.empty((peers,self.padded),device='cuda',dtype=torch.uint8)
        self.counts=torch.empty(peers,device='cuda',dtype=torch.int32)
        self.bases=torch.empty(peers,device='cuda',dtype=torch.int32)
        self.gpu_events=None
        if trace_gpu:
            self.gpu_events={name:torch.cuda.Event(enable_timing=True) for name in
                             ('sigma_start','sigma_end','encode_end')}
    def encode(self,x,base=None):
        assert x.is_cuda and x.dtype==torch.bfloat16 and x.is_contiguous()
        assert x.numel()==self.n*self.peers
        if self.gpu_events:self.gpu_events['sigma_start'].record()
        if base is None:
            # §4.1: determine the contiguous exponent window from standard deviation,
            # without an exponent histogram or sorting. Each destination is separate.
            sigma=x.reshape(self.peers,self.n).float().std(dim=1,unbiased=False)
            base=(torch.log2(sigma.clamp_min(1e-30))+121.65).round()
            self.bases.copy_(torch.nan_to_num(base,nan=122,posinf=249).clamp(0,249).int())
        else:self.bases.fill_(base)
        if self.gpu_events:self.gpu_events['sigma_end'].record()
        encoder=LIB.zip_encode_tiled if os.environ.get('ZIP_TILED','1')=='1' else LIB.zip_encode
        check(encoder(ptr(x),ptr(self.static),ptr(self.dynamic),ptr(self.counts),ptr(self.bases),self.n,self.peers,stream()))
        if self.gpu_events:self.gpu_events['encode_end'].record()
    def decode(self,out,static=None,dynamic=None,bases=None):
        static=self.static if static is None else static
        dynamic=self.dynamic if dynamic is None else dynamic
        bases=self.bases if bases is None else bases
        decoder=LIB.zip_decode_tiled if os.environ.get('ZIP_TILED','1')=='1' else LIB.zip_decode
        check(decoder(ptr(static),ptr(dynamic),ptr(out),ptr(bases),self.n,self.peers,dynamic.shape[-1],stream()))
    def bytes(self):return sum(x.numel()*x.element_size() for x in (self.static,self.dynamic,self.counts,self.bases))

_NATIVE_LIB=None
def native_library():
    global _NATIVE_LIB
    if _NATIVE_LIB is None:
        lib=ctypes.CDLL(os.environ.get('ZIP_NATIVE_LIB',str(ROOT/'build/lib/libzip_native_collective.so')))
        lib.suiteZipBindNccl.argtypes=[ctypes.c_char_p];lib.suiteZipBindNccl.restype=ctypes.c_int
        if lib.suiteZipBindNccl(str(ROOT/'build/zipccl/lib/libnccl.so.2').encode()):raise RuntimeError('Zip transport binding failed')
        lib.zip_native_unique_id_bytes.restype=Z
        lib.zip_native_get_unique_id.argtypes=[P,Z];lib.zip_native_get_unique_id.restype=I
        lib.zip_native_create.argtypes=[ctypes.POINTER(P),I,I,Z,P,P]
        lib.zip_native_create.restype=I
        lib.zip_native_destroy.argtypes=[P]
        lib.zip_native_alltoall.argtypes=[P,P,P,P,P]
        lib.zip_native_alltoall.restype=I
        lib.zip_native_alltoall_metadata_first.argtypes=[P,P,P,P,P]
        lib.zip_native_alltoall_metadata_first.restype=I
        if hasattr(lib,'zip_native_alltoall_split_static'):
            lib.zip_native_alltoall_split_static.argtypes=[P,P,P,P,P]
            lib.zip_native_alltoall_split_static.restype=I
        lib.zip_native_alltoall_baseline.argtypes=[P,P,P,P]
        lib.zip_native_alltoall_baseline.restype=I
        lib.zip_native_last_payload_bytes.argtypes=[P]
        lib.zip_native_last_payload_bytes.restype=Z
        lib.zip_native_phase_ms.argtypes=[P,ctypes.POINTER(ctypes.c_float),Z]
        lib.zip_native_phase_ms.restype=I
        _NATIVE_LIB=lib
    return _NATIVE_LIB

class NativeAllToAll:
    """Paper Design-2 A2A: native NCCL static/meta/dynamic overlap.

    Construction is collective across the current distributed process group,
    because it creates two NCCL communicators for the same rank set.
    """
    def __init__(self,n,sigma_dtype='fp32'):
        self.n=n;self.p=dist.get_world_size();self.rank=dist.get_rank()
        if sigma_dtype not in ('fp32','bf16'):
            raise ValueError('A2A sigma dtype must be fp32 or bf16')
        self.sigma_dtype=sigma_dtype
        if n<=0 or n%self.p:raise ValueError('native A2A count must divide world size')
        self.per=n//self.p;self.padded=(self.per+1023)//1024*1024
        self.stride=LIB.zip_static_bytes(self.per)
        self.lib=native_library()
        self.trace=os.environ.get('ZIP_NATIVE_PHASE_TRACE','0')=='1'
        if self.trace:
            self.sigma_start=torch.cuda.Event(enable_timing=True)
            self.sigma_end=torch.cuda.Event(enable_timing=True)
        self.bases=torch.empty(self.p,device='cuda',dtype=torch.int32)
        self.handle=P()
        def unique_id():
            size=self.lib.zip_native_unique_id_bytes()
            value=ctypes.create_string_buffer(size)
            if self.rank==0:
                code=self.lib.zip_native_get_unique_id(value,size)
                if code:raise RuntimeError(f'native Zip NCCL ID error {code}')
                item=bytes(value.raw)
            else:item=None
            items=[item]
            dist.broadcast_object_list(items,src=0)
            return ctypes.create_string_buffer(items[0],size)
        static_id,dynamic_id=unique_id(),unique_id()
        code=self.lib.zip_native_create(ctypes.byref(self.handle),self.rank,self.p,n,
                                        static_id,dynamic_id)
        if code:raise RuntimeError(f'native Zip A2A initialization error {code}')
    def _compressed(self,x,out,fn):
        if self.trace:self.sigma_start.record()
        values=x.reshape(self.p,self.per)
        sigma=(values if self.sigma_dtype=='bf16' else values.float()).std(
            dim=1,unbiased=False)
        base=(torch.log2(sigma.float().clamp_min(1e-30))+121.65).round()
        self.bases.copy_(torch.nan_to_num(base,nan=122,posinf=249).clamp(0,249).int())
        if self.trace:self.sigma_end.record()
        code=fn(self.handle,P(ptr(x)),P(ptr(out)),P(ptr(self.bases)),P(stream()))
        if code:raise RuntimeError(f'native Zip A2A error {code}')
        return out
    def __call__(self,x,out):
        return self._compressed(x,out,self.lib.zip_native_alltoall)
    def metadata_first(self,x,out):
        return self._compressed(x,out,self.lib.zip_native_alltoall_metadata_first)
    def split_static(self,x,out):
        if not hasattr(self.lib,'zip_native_alltoall_split_static'):
            raise RuntimeError('native Zip split-static candidate is not loaded')
        return self._compressed(x,out,self.lib.zip_native_alltoall_split_static)
    def baseline(self,x,out):
        code=self.lib.zip_native_alltoall_baseline(self.handle,P(ptr(x)),
                                                   P(ptr(out)),P(stream()))
        if code:raise RuntimeError(f'native NCCL A2A error {code}')
        return out
    def payload_bytes(self):return self.lib.zip_native_last_payload_bytes(self.handle)
    def phase_report(self):
        if not self.trace:return None
        values=(ctypes.c_float*5)()
        code=self.lib.zip_native_phase_ms(self.handle,values,5)
        if code:raise RuntimeError(f'native Zip phase trace error {code}')
        names=('encode','static_transfer','metadata','dynamic_transfer','decode')
        report=dict(zip(names,map(float,values)))
        report['sigma_and_base']=self.sigma_start.elapsed_time(self.sigma_end)
        return report
    def workspace_bytes(self):
        return 2*self.p*(self.stride+self.padded)+self.p*(4+8+8+4)+self.bases.numel()*4
    def close(self):
        if self.handle:
            torch.cuda.synchronize()
            self.lib.zip_native_destroy(self.handle)
            self.handle=P()
    def __del__(self):
        try:self.close()
        except Exception:pass

class Collective:
    def __new__(cls,op,n,mode=None,codec='native',native_rs_precision='fp32',transport='auto'):
        if cls is Collective and codec!='native':
            from integrated_collectives import Collective as Integrated
            return Integrated('zipccl',codec,op,n,None,torch.bfloat16)
        return super().__new__(cls)

    def __init__(self,op,n,mode=None,codec='native',native_rs_precision='fp32',transport='auto'):
        if op not in ('allgather','alltoall','reducescatter','allreduce'):raise ValueError(op)
        if not isinstance(n,int) or n<=0:raise ValueError('input count must be a positive integer')
        if mode is None:mode='auto' if op=='reducescatter' else 'compressed'
        if mode not in ('native','compressed','auto'):raise ValueError('mode must be native, compressed, or auto')
        if native_rs_precision not in ('fp32','bf16'):
            raise ValueError('native_rs_precision must be fp32 or bf16')
        if transport not in ('auto','native','python'):
            raise ValueError('transport must be auto, native, or python')
        self.op=op;self.n=n;self.p=dist.get_world_size();self.rank=dist.get_rank();self.mode=mode
        self.transport=transport
        self.native_a2a=None
        self.native_ag=None
        self.native_rs_precision=native_rs_precision
        self.native_fp32_in=None;self.native_fp32_out=None
        self.rs_model=None
        self.phase_trace=os.environ.get('ZIP_PHASE_TRACE','0')=='1'
        self.last_phase_ms=None
        if op!='allgather' and n%self.p:raise ValueError('input count must divide world size')
        if op=='allreduce':
            self.rs=Collective('reducescatter',n,'compressed')
            self.ag=Collective('allgather',n//self.p,'compressed')
            self.partial=torch.empty(n//self.p,device='cuda',dtype=torch.bfloat16)
            self.profile_result=None;self.last_payload_bytes=None
            return
        self.per=n if op=='allgather' else n//self.p
        # ZipCCL §3.1 compressed-block AllGather is the normal AG path.
        # Explicit transport='python' retains the prior PyTorch/P2P path.
        use_native_ag=(op=='allgather' and transport!='python')
        if use_native_ag:
            from zip_ag_group import NativeAllGatherCandidate
            self.native_ag=NativeAllGatherCandidate(n,group=GROUP,control=CONTROL)
            self.decoded=torch.empty(0,dtype=torch.bfloat16,device='cuda')
            self.profile_result=None;self.last_payload_bytes=None
            return
        if op in ('alltoall','reducescatter') and transport!='python':
            try:
                sigma_dtype=(os.environ.get('ZIP_A2A_SIGMA_DTYPE','bf16')
                             if op=='alltoall' else 'fp32')
                self.native_a2a=NativeAllToAll(n,sigma_dtype=sigma_dtype)
            except OSError:
                if transport=='native':raise
        if self.native_a2a is not None:
            self.decoded=torch.empty(self.n if op=='reducescatter' else 0,
                                     dtype=torch.bfloat16,device='cuda')
            self.profile_result=None;self.last_payload_bytes=None
            return
        self.meta_group=metadata_group()
        self.codec=Codec(self.per,1 if op=='allgather' else self.p,
                         trace_gpu=self.phase_trace and op=='allgather')
        self.decode_gpu_events=None
        if self.phase_trace and op=='allgather':
            self.decode_gpu_events={name:torch.cuda.Event(enable_timing=True)
                                    for name in ('start','end')}
        s=self.codec.stride;k=self.codec.padded
        self.recv_static=torch.empty((self.p,s),dtype=torch.uint8,device='cuda')
        self.recv_dynamic=torch.empty((self.p,k),dtype=torch.uint8,device='cuda')
        self.meta_send=torch.empty((1 if op=='allgather' else self.p,2),dtype=torch.int32,device='cuda')
        self.meta_recv=torch.empty((self.p,2),dtype=torch.int32,device='cuda')
        # NCCL send/recv counts are host API arguments. Stage both vectors with
        # one explicit stream synchronization instead of two implicit tolist()
        # synchronizations per call. Pinned buffers are reused across calls.
        self.meta_send_host=torch.empty(self.meta_send.shape,dtype=torch.int32,device='cpu',pin_memory=True)
        self.meta_recv_host=torch.empty(self.meta_recv.shape,dtype=torch.int32,device='cpu',pin_memory=True)
        self.recv_bases=torch.empty(self.p,dtype=torch.int32,device='cuda')
        self.decoded=torch.empty(self.p*self.per if op=='reducescatter' else 0,dtype=torch.bfloat16,device='cuda')
        # Decoder has no additional scratch; construct only its shape contract.
        self.profile_result=None;self.last_payload_bytes=None
    def native(self,x,out):
        if self.op=='allreduce':out.copy_(x);dist.all_reduce(out)
        elif self.op=='allgather':dist.all_gather_into_tensor(out,x)
        elif self.op=='alltoall':dist.all_to_all_single(out,x)
        elif self.native_rs_precision=='fp32':
            # ZipCCL §5.2: BF16 gradients are reduced in FP32 in the native
            # fallback, matching the precision scale used by the cost model.
            if self.native_fp32_in is None:
                self.native_fp32_in=torch.empty(self.n,device=x.device,dtype=torch.float32)
                self.native_fp32_out=torch.empty(self.n//self.p,device=x.device,dtype=torch.float32)
            self.native_fp32_in.copy_(x)
            dist.reduce_scatter_tensor(self.native_fp32_out,self.native_fp32_in)
            out.copy_(self.native_fp32_out)
        else:dist.reduce_scatter_tensor(out,x)
    def compressed(self,x,out):
        if self.op=='allreduce':
            self.rs.compressed(x,self.partial);self.ag.compressed(self.partial,out)
            self.last_payload_bytes=self.rs.last_payload_bytes+self.ag.last_payload_bytes
            return
        if self.native_ag is not None:
            self.native_ag(x,out)
            self.last_payload_bytes=self.native_ag.payload_bytes()
            return
        if self.native_a2a is not None:
            target=self.decoded if self.op=='reducescatter' else out
            self.native_a2a(x,target)
            if self.op=='reducescatter':
                out.copy_(self.decoded.reshape(self.p,self.per).sum(dim=0,dtype=torch.float32))
            self.last_payload_bytes=self.native_a2a.payload_bytes()
            return
        clock=time.perf_counter if self.phase_trace else None
        t0=clock() if clock else None
        c=self.codec;c.encode(x)
        t1=clock() if clock else None
        self.meta_send[:,0].copy_(c.counts);self.meta_send[:,1].copy_(c.bases)
        # Static section is ready without waiting for dynamic size on the CPU.
        if self.op=='allgather':
            a=dist.all_gather_into_tensor(self.recv_static.flatten(),c.static.flatten(),async_op=True)
            m=dist.all_gather_into_tensor(self.meta_recv.flatten(),self.meta_send.flatten(),group=self.meta_group,async_op=True)
        else:
            a=dist.all_to_all_single(self.recv_static.flatten(),c.static.flatten(),async_op=True)
            m=dist.all_to_all_single(self.meta_recv.flatten(),self.meta_send.flatten(),group=self.meta_group,async_op=True)
        t2=clock() if clock else None
        m.wait()
        self.meta_send_host.copy_(self.meta_send,non_blocking=True)
        self.meta_recv_host.copy_(self.meta_recv,non_blocking=True)
        torch.cuda.current_stream().synchronize()
        t3=clock() if clock else None
        send_counts=self.meta_send_host[:,0].tolist()
        recv_counts=self.meta_recv_host[:,0].tolist()
        self.recv_bases.copy_(self.meta_recv[:,1]);ops=[]
        for peer in range(self.p):
            si=0 if self.op=='allgather' else peer
            sn=send_counts[si];rn=recv_counts[peer]
            if peer==self.rank:
                self.recv_dynamic[peer,:rn].copy_(c.dynamic[si,:sn])
            else:
                if sn:ops.append(dist.P2POp(dist.isend,c.dynamic[si,:sn],peer,self.meta_group))
                if rn:ops.append(dist.P2POp(dist.irecv,self.recv_dynamic[peer,:rn],peer,self.meta_group))
        if ops:
            for w in dist.batch_isend_irecv(ops):w.wait()
        t4=clock() if clock else None
        a.wait()
        t5=clock() if clock else None
        target=self.decoded if self.op=='reducescatter' else out
        decoder=LIB.zip_decode_tiled if os.environ.get('ZIP_TILED','1')=='1' else LIB.zip_decode
        if self.decode_gpu_events:self.decode_gpu_events['start'].record()
        check(decoder(ptr(self.recv_static),ptr(self.recv_dynamic),ptr(target),ptr(self.recv_bases),self.per,self.p,self.codec.padded,stream()))
        if self.decode_gpu_events:self.decode_gpu_events['end'].record()
        if self.op=='reducescatter':
            # §3.3: compressed all-to-all followed by a local sum, one BF16 output rounding.
            out.copy_(self.decoded.reshape(self.p,self.per).sum(dim=0,dtype=torch.float32))
        self.last_payload_bytes=self.codec.stride*self.codec.peers+sum(send_counts)
        if clock:
            t6=clock()
            self.last_phase_ms={'encode_submit':(t1-t0)*1000,
                'static_and_meta_submit':(t2-t1)*1000,
                'meta_wait_and_counts':(t3-t2)*1000,
                'dynamic_transfer':(t4-t3)*1000,
                'static_wait':(t5-t4)*1000,
                'decode_and_reduce_submit':(t6-t5)*1000}
    def profile(self,x,out,repeats=3):
        result={}
        for name,fn in [('native',self.native),('compressed',self.compressed)]:
            fn(x,out);torch.cuda.synchronize();dist.barrier()
            t=time.perf_counter()
            for _ in range(repeats):
                fn(x,out)
                torch.cuda.synchronize()
            dt=(time.perf_counter()-t)/repeats
            v=torch.tensor(dt,device='cuda',dtype=torch.float64);dist.all_reduce(v,op=dist.ReduceOp.MAX)
            result[name]=v.item()
        # Both paths have been measured on every rank; decision is globally identical.
        self.mode=min(result,key=result.get);self.profile_result=result;return result
    def calibrate_reducescatter(self,x,repeats=5):
        """Fit RS and compressed A2A costs once, then select by paper §5.2.

        Calibration uses the actual input distribution and message sizes near
        the target. It is a first-use step; later calls run the selected path.
        """
        if self.op!='reducescatter':raise ValueError('cost model applies to reducescatter')
        large=min(self.n,1<<23)
        if large>=4*self.p:
            large=(large//2//self.p)*self.p
        large-=large%self.p
        small=max(self.p,(large//4//self.p)*self.p)
        if small>=large:
            self.profile(x,torch.empty(self.n//self.p,device=x.device,dtype=x.dtype),repeats)
            self.rs_model={'method':'same-size measurement','selected':self.mode}
            return self.rs_model
        observations={'native':[],'compressed':[]}
        factors=[]
        for sample_n in (small,large):
            sample=Collective('reducescatter',sample_n,mode='compressed',
                              native_rs_precision=self.native_rs_precision)
            sample_x=x[:sample_n]
            sample_out=torch.empty(sample_n//self.p,device=x.device,dtype=x.dtype)
            for label,fn in (('native',sample.native),('compressed',sample.compressed)):
                for _ in range(2):
                    fn(sample_x,sample_out)
                    torch.cuda.synchronize()
                dist.barrier()
                rounds=[]
                for _ in range(repeats):
                    started=time.perf_counter()
                    fn(sample_x,sample_out)
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-started
                    worst=torch.tensor(elapsed,device=x.device,dtype=torch.float64)
                    dist.all_reduce(worst,op=dist.ReduceOp.MAX)
                    rounds.append(worst.item())
                native_bytes=sample_n*(4 if self.native_rs_precision=='fp32' else 2)
                bytes_=native_bytes
                if label=='compressed':
                    factor_tensor=torch.tensor(sample.last_payload_bytes/(sample_n*2),device=x.device,dtype=torch.float64)
                    dist.all_reduce(factor_tensor,op=dist.ReduceOp.MAX)
                    factor=factor_tensor.item()
                    factors.append(factor)
                    bytes_=native_bytes*factor*(0.5 if self.native_rs_precision=='fp32' else 1.0)
                observations[label].append((bytes_,sorted(rounds)[len(rounds)//2]))
        native=fit_cost(observations['native'])
        compressed=fit_cost(observations['compressed'])
        # e is the measured compression factor; s=0.5 for zipped BF16 versus
        # native FP32, or 1.0 when explicitly comparing BF16 to BF16.
        estimated_factor=factors[-1]
        precision_scale=0.5 if self.native_rs_precision=='fp32' else 1.0
        target_bytes=self.n*(4 if self.native_rs_precision=='fp32' else 2)
        selected='compressed' if predict_cost(compressed,target_bytes*estimated_factor*precision_scale)<predict_cost(native,target_bytes) else 'native'
        self.mode=selected
        self.rs_model={'method':'paper linear alpha+beta*d','native':native,
                       'compressed_a2a':compressed,'compression_factor':estimated_factor,
                       'precision_scale':precision_scale,'samples':observations,'selected':selected}
        self.profile_result=self.rs_model
        return self.rs_model
    def __call__(self,x,out):
        expected=self.n*self.p if self.op=='allgather' else (self.n//self.p if self.op=='reducescatter' else self.n)
        if (not x.is_cuda or x.dtype!=torch.bfloat16 or not x.is_contiguous() or x.numel()!=self.n):
            raise ValueError(f'input must be contiguous CUDA BF16 with {self.n} elements')
        if (not out.is_cuda or out.dtype!=torch.bfloat16 or not out.is_contiguous() or
                out.numel()!=expected or out.device!=x.device):
            raise ValueError(f'output must be contiguous CUDA BF16 on the input device with {expected} elements')
        if self.mode=='auto':
            if self.op=='reducescatter':self.calibrate_reducescatter(x)
            else:self.profile(x,out)
        (self.native if self.mode=='native' else self.compressed)(x,out)
        return out
    @staticmethod
    def capabilities():return CAPABILITY
    def workspace_bytes(self):
        if self.op=='allreduce':return self.rs.workspace_bytes()+self.ag.workspace_bytes()+self.partial.numel()*2
        if self.native_ag is not None:return self.native_ag.workspace_bytes()
        native=sum(x.numel()*x.element_size() for x in (self.native_fp32_in,self.native_fp32_out) if x is not None)
        if self.native_a2a is not None:
            return native+self.native_a2a.workspace_bytes()+self.decoded.numel()*2
        return native+self.codec.bytes()+sum(x.numel()*x.element_size() for x in (self.recv_static,self.recv_dynamic,self.meta_send,self.meta_recv,self.recv_bases,self.decoded))
    def phase_report(self):
        if self.native_ag is not None:return self.native_ag.phase_report()
        if self.native_a2a is not None:return self.native_a2a.phase_report()
        if self.op=='allreduce':return None
        if self.last_phase_ms is None:return None
        report=dict(self.last_phase_ms)
        # The caller must synchronize before reading CUDA event durations. The
        # complete-call benchmark already does so before phase_report().
        if self.codec.gpu_events:
            events=self.codec.gpu_events
            report['gpu_sigma_and_base']=events['sigma_start'].elapsed_time(events['sigma_end'])
            report['gpu_encode']=events['sigma_end'].elapsed_time(events['encode_end'])
        if self.decode_gpu_events:
            report['gpu_decode']=self.decode_gpu_events['start'].elapsed_time(self.decode_gpu_events['end'])
        return report
