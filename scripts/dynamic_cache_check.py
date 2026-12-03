"""One launch alternates two warmed shapes and two admissible workspace budgets."""
import os
import time
from itertools import product
from device_memory import DeviceMemory


def run_dynamic(args,transports,streams,runtime,torch,dist,validate):
    transport,stream=transports[0],streams[0]
    sizes=(args.bytes//4,args.bytes)
    buffers={}
    for size in sizes:
        generator=torch.Generator(device="cuda").manual_seed(20261001+transport.rank)
        x=torch.randn(size//4,generator=generator,device="cuda")
        buffers[size]=(x,torch.empty_like(x))
    torch.cuda.synchronize()
    memory=DeviceMemory([1],torch,endpoints=True)
    base_used=memory.read();memory.start()

    def call(size,budget):
        if budget:os.environ['COCCL_PAPER_WORKSPACE_BUDGET_BYTES']=str(budget)
        else:os.environ.pop('COCCL_PAPER_WORKSPACE_BUDGET_BYTES',None)
        dist.barrier()
        start=time.perf_counter()
        transport.call('ar',*buffers[size],stream)
        submitted=time.perf_counter()
        stream.synchronize()
        return dict(seconds=time.perf_counter()-start,host_submit_us=(submitted-start)*1e6,
                    bytes=size,budget_bytes=budget)

    for size in sizes:call(size,None)
    stats=runtime.snapshot()
    bound=torch.tensor([max(stats['pool_peak_bytes'],stats['max_workspace_bytes'])],dtype=torch.int64)
    dist.all_reduce(bound,op=dist.ReduceOp.MAX)
    low=int(bound.item())
    if low<=0:raise RuntimeError('No positive workspace bound observed')
    combinations=list(product(sizes,(low,2*low)))
    for size,budget in combinations:
        for _ in range(args.warmup):call(size,budget)
    before=runtime.snapshot();runtime.begin_cold()
    rows=[]
    for i in range(args.iterations):rows.append(call(*combinations[i%len(combinations)]))
    cold=runtime.read_cold();after=runtime.snapshot()
    sampled=memory.finish()
    changed={key:after[key]-before[key] for key in
             ('cuMemCreate_calls','ncclCommRegister_calls','ncclCommWindowRegister_calls')}
    if any(changed.values()) or cold['stage_profiling_s']!=0:
        raise RuntimeError('Warmed shape/budget switch allocated, registered or reprofiled')
    for size in sizes:
        validate([('ar',0,*buffers[size])],transports,args,torch)
    os.environ.pop('COCCL_PAPER_WORKSPACE_BUDGET_BYTES',None)
    return dict(rank=dist.get_rank(),world=dist.get_world_size(),rows=rows,before=before,after=after,
                bytes_per_rank_per_iter=sum(row['bytes'] for row in rows)//len(rows),
                nvml=sampled,base_used_bytes=base_used,
                dynamic_cache=dict(passed=True,shapes_bytes=list(sizes),budgets_bytes=[low,2*low],
                                   changes=changed,stage_profiling_s=cold['stage_profiling_s'],
                                   host_submit_us=[row['host_submit_us'] for row in rows],
                                   scope='warmed runtime microbenchmark; host submission includes enqueue, not isolated planner lookup'))
