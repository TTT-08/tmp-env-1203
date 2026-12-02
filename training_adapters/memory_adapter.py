"""Isolated training adapter: stream-ordered scratch and matched host submission.

No communication streams are merged. No synchronizations are introduced for
memory reuse. Direct mode is an experimental path requiring a numerical gate.
"""
import ctypes as C
import json
import os
import time
import torch

def install(gb):
    if os.environ.get('BENCH_ALIGNED_ASYNC') != '1':
        raise RuntimeError('This experiment requires an explicit aligned-async policy')
    original_info = gb.CocclBackend.info
    external_info = gb.ExternalBackend.info

    def submit(self, x, y, average=False):
        assert x.is_contiguous() and y.is_contiguous() and x.dtype == y.dtype
        dtype = {torch.float32:7, torch.bfloat16:9}[x.dtype]
        assert (y.numel() == x.numel()*self.world) if self.role=='ag' else (x.numel() == y.numel()*(self.world if self.role=='dp' else 1))
        mode = os.environ.get('BENCH_OUTPUT_MODE','sizes')
        if mode not in ('sizes','shared','direct'): raise ValueError(mode)
        if mode == 'direct':
            # Only documented training alias layouts; arbitrary partial overlaps fail.
            xp,yp=x.data_ptr(),y.data_ptr();xb=x.numel()*x.element_size();yb=y.numel()*y.element_size()
            overlap=xp<yp+yb and yp<xp+xb
            valid=(self.role=='dp' and yp==xp+self.rank*yb) or (self.role=='ag' and xp==yp+self.rank*xb) or (self.role=='tp' and xp==yp)
            if overlap and not valid: raise RuntimeError('unsupported direct-output alias')
            temp=y
        elif mode=='sizes':
            key=(y.numel(),y.dtype)
            if key not in self.buffers:self.buffers[key]=torch.empty_like(y)
            temp=self.buffers[key]
        else:
            # All writes and final copies are on this backend's one stream.
            # Distinct communicators/roles keep distinct arenas for true overlap.
            key=('max',y.dtype)
            if key not in self.buffers or self.buffers[key].numel()<y.numel():
                hint=int(os.environ.get('BENCH_OUTPUT_RESERVE_BYTES','0'))
                self.buffers[key]=torch.empty(max(y.numel(),(hint+y.element_size()-1)//y.element_size()),dtype=y.dtype,device=y.device)
            temp=self.buffers[key][:y.numel()].view_as(y)
        ready=torch.cuda.Event();ready.record()
        done=torch.cuda.Event()
        start=time.perf_counter()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(ready)
            self.execute(x,temp,dtype)
            if average:temp.div_(self.world)
            if mode!='direct':y.copy_(temp.view_as(y))
            done.record()
            x.record_stream(self.stream);y.record_stream(self.stream)
            if mode!='direct':temp.record_stream(self.stream)
        if os.environ.get('BENCH_SYNC_POLICY','async')=='host':done.synchronize()
        self.host_submit_s=getattr(self,'host_submit_s',0.)+time.perf_counter()-start
        self.calls+=1
        if len(self.records)<30:self.records.append(dict(elements=x.numel(),dtype=str(x.dtype),bytes=x.numel()*x.element_size()))
        if not hasattr(self,'shape_audit'):self.shape_audit={}
        key=f'{x.numel()}:{y.numel()}:{x.dtype}'
        row=self.shape_audit.setdefault(key,dict(input_bytes=x.numel()*x.element_size(),output_bytes=y.numel()*y.element_size(),calls=0))
        row['calls']+=1
        # No unbounded timing-event history. Work + stream allocator own lifetimes.
        return gb.Work(done,(x,y,temp,ready))

    def info(self):
        result=(external_info if isinstance(self,gb.ExternalBackend) else original_info)(self)
        result.update(output_mode=os.environ.get('BENCH_OUTPUT_MODE','sizes'),
                      sync_policy=os.environ.get('BENCH_SYNC_POLICY','async'),
                      host_submit_s=getattr(self,'host_submit_s',0),
                      shapes=getattr(self,'shape_audit',{}))
        return result
    gb.CocclBackend.submit=submit
    gb.CocclBackend.info=info
    gb.ExternalBackend.info=info

def snapshot(gb,out,rank,step):
    # Called after train_step's existing synchronize and after its timer stops.
    rows=[];inventory=[]
    for ctx in gb.contexts:
        rows.append(ctx.info())
        if inventory or isinstance(ctx,gb.ExternalBackend):continue
        if not hasattr(ctx.lib,'cocclPoolInventory'):continue
        f=ctx.lib.cocclPoolInventory
        f.argtypes=[C.POINTER(C.c_ulonglong),C.c_size_t,C.POINTER(C.c_size_t)];f.restype=C.c_int
        n=C.c_size_t();ctx.check(f(None,0,C.byref(n)))
        data=(C.c_ulonglong*(n.value*11))();ctx.check(f(data,n.value,C.byref(n)))
        names=['owner','block','capacity','offset','bytes','state','event_ready','stream','registrations','backend','device']
        inventory=[dict(zip(names,list(data[i*11:(i+1)*11]))) for i in range(n.value)]
    unique={r['block']:r['capacity'] for r in inventory}
    result=dict(step=step,rank=rank,contexts=rows,pool_slices=inventory,pool_capacity=sum(unique.values()),
                torch_allocated=torch.cuda.memory_allocated(),torch_reserved=torch.cuda.memory_reserved(),
                memory_stats=torch.cuda.memory_stats(),snapshot_scope='after existing step boundary; outside timed interval')
    (out/f'memory-rank-{rank:02}-step-{step:02}.json').write_text(json.dumps(result,indent=2))
