"""COCCL codec plugins integrated into UCCL or NCCL communication paths.

This is a functional in-process integration. It retains codec workspaces and
executes encode -> transport -> decode in every collective call. It is not a
claim that codec kernels are fused into a paper's persistent device kernel.
"""
import hashlib
import os
import torch
import torch.distributed as dist
from coccl_plugin_codec import Codec


def gather(value):
    values=[None]*dist.get_world_size();dist.all_gather_object(values,value);return values


class Collective:
    def __init__(self,library,codec,op,count,runtime=None,dtype=torch.bfloat16):
        if library not in ('uccl_zip','zipccl','ncclz'):raise ValueError(library)
        if codec not in ('dietgpu','sdp4bit','zfp'):raise ValueError(codec)
        if op not in ('allgather','alltoall','reducescatter','allreduce'):raise ValueError(op)
        self.library=library;self.codec_name=codec;self.op=op;self.n=count
        self.r=dist.get_rank();self.p=dist.get_world_size();self.runtime=runtime
        self.transport='uccl' if library=='uccl_zip' else 'nccl'
        self.dtype=dtype;self.registrations=[];self.last_stats={}
        if op!='allgather' and count%self.p:raise ValueError('count must divide ranks')
        if op=='allreduce':
            self.rs=Collective(library,codec,'reducescatter',count,runtime,dtype)
            self.ag=Collective(library,codec,'allgather',count//self.p,runtime,dtype)
            self.out=torch.empty(count,device='cuda',dtype=dtype);return
        self.per=count if op=='allgather' else count//self.p
        local=int(os.environ['LOCAL_RANK'])
        nodes=int(os.environ.get('GROUP_WORLD_SIZE','1'))
        self.codec=Codec(codec,self.per,dtype,local,self.r,self.p,nodes,max(1,self.p//nodes))
        self.input=torch.empty(count,device='cuda',dtype=dtype)
        self.received=torch.empty((self.p,self.per),device='cuda',dtype=dtype)
        self.out=(torch.empty(self.per,device='cuda',dtype=dtype) if op=='reducescatter'
                  else self.received.flatten())
        self.sources=[self.input] if op=='allgather' else list(self.input.view(self.p,self.per).unbind())
        if self.transport=='uccl':
            from uccl import p2p
            ok,self.tx_mr=runtime.endpoint.reg(self.codec.tx.data_ptr(),self.codec.tx.numel(),p2p.FloatType.kUndefined)
            if not ok:raise RuntimeError('UCCL plugin TX registration failed')
            self.registrations.append(self.tx_mr)
            ok,self.rx_mr=runtime.endpoint.reg(self.codec.rx.data_ptr(),self.codec.rx.numel(),p2p.FloatType.kUndefined)
            if not ok:raise RuntimeError('UCCL plugin RX registration failed')
            self.registrations.append(self.rx_mr)
            ok,blob=runtime.endpoint.advertise(self.rx_mr,self.codec.rx.data_ptr(),self.codec.rx.numel())
            if not ok:raise RuntimeError('UCCL plugin RX advertise failed')
            self.remote=gather(bytes(blob))

    def _verify_payload(self,origin,recv_wire,send_wire):
        if os.environ.get('COCCL_PLUGIN_VERIFY_PAYLOAD')!='1':return True
        actual=hashlib.sha256(self.codec.rx[:recv_wire].cpu().numpy().tobytes()).hexdigest()
        expected=gather((send_wire,hashlib.sha256(
            self.codec.tx[:send_wire].cpu().numpy().tobytes()).hexdigest()))
        return recv_wire==expected[origin][0] and actual==expected[origin][1]

    def _exchange(self,source,dest,origin):
        wire,mode,slot=self.codec.encode(source)
        records=gather((dest,wire,mode,slot))
        target,recv_wire,recv_mode,recv_slot=records[origin]
        if target!=self.r:raise RuntimeError(('phase metadata mismatch',records))
        if self.transport=='uccl':
            ok=self.runtime.endpoint.write(self.runtime.connections[dest],self.tx_mr,
                self.codec.tx.data_ptr(),wire,self.remote[dest])
            if not ok:raise RuntimeError(f'UCCL plugin write {self.r}->{dest} failed')
            dist.barrier()
        else:
            works=dist.batch_isend_irecv([
                dist.P2POp(dist.isend,self.codec.tx[:wire],dest),
                dist.P2POp(dist.irecv,self.codec.rx[:recv_wire],origin)])
            for work in works:work.wait()
        payload_ok=self._verify_payload(origin,recv_wire,wire)
        torch.cuda.synchronize()
        self.codec.decode(self.codec.rx,recv_wire,recv_mode,recv_slot,self.received[origin])
        return wire,recv_wire,payload_ok

    def __call__(self,x):
        if (x.dtype!=self.dtype or not x.is_cuda or not x.is_contiguous() or x.numel()!=self.n):
            raise ValueError('integrated collective input contract mismatch')
        dist.barrier()
        if self.op=='allreduce':
            self.out.copy_(self.ag(self.rs(x)))
            self.last_stats=dict(rs=self.rs.last_stats,ag=self.ag.last_stats)
            return self.out
        self.input.copy_(x);torch.cuda.synchronize()
        own=self.sources[0 if self.op=='allgather' else self.r]
        _,local_meta=self.codec.roundtrip(own,self.received[self.r])
        sent=local_meta['wire_bytes'];received=local_meta['wire_bytes'];payload_ok=True
        for phase in range(1,self.p):
            dest=(self.r+phase)%self.p;origin=(self.r-phase)%self.p
            index=0 if self.op=='allgather' else dest
            s,r,ok=self._exchange(self.sources[index],dest,origin)
            sent+=s;received+=r;payload_ok=payload_ok and ok
            dist.barrier()
        if self.op=='reducescatter':self.out.copy_(self.received.sum(0,dtype=torch.float32))
        self.last_stats=dict(codec=self.codec_name,library=self.library,sent_bytes=sent,
            received_bytes=received,payload_bitwise=payload_ok,workspace_bytes=self.workspace_bytes(),
            **self.codec.memory_breakdown(),
            integration='in-process encode-transport-decode; not persistent-kernel fusion')
        return self.out

    def workspace_bytes(self):
        if self.op=='allreduce':return self.rs.workspace_bytes()+self.ag.workspace_bytes()+self.out.numel()*self.out.element_size()
        return (self.input.numel()+self.received.numel()+
                (self.out.numel() if self.op=='reducescatter' else 0))*self.input.element_size()+self.codec.workspace_bytes()

    def memory_breakdown(self):
        if self.op=='allreduce':
            left=self.rs.memory_breakdown();right=self.ag.memory_breakdown()
            result={key:left.get(key,0)+right.get(key,0) for key in set(left)|set(right)}
            output_bytes=self.out.numel()*self.out.element_size()
            result['collective_tensor_bytes']=result.get('collective_tensor_bytes',0)+output_bytes
            result['total_planned_bytes']=result.get('total_planned_bytes',0)+output_bytes
            return result
        result=self.codec.memory_breakdown()
        result['collective_tensor_bytes']=self.workspace_bytes()-self.codec.workspace_bytes()
        result['total_planned_bytes']=self.workspace_bytes()
        return result

    def close(self):
        torch.cuda.synchronize();dist.barrier()
        if self.op=='allreduce':self.rs.close();self.ag.close();return
        if self.transport=='uccl':
            for mr in self.registrations:self.runtime.endpoint.dereg(mr)
        self.codec.close()
