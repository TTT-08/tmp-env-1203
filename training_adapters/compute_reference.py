"""Communication-elided performance reference. Not valid distributed training."""
def install(dist):
    import torch
    class Done:
        def wait(self):return True
        def is_completed(self):return True
    original_ar=dist.all_reduce;original_ag=dist.all_gather_into_tensor;original_rs=dist.reduce_scatter_tensor
    original_list_ag=dist.all_gather
    def ar(tensor,op=None,group=None,async_op=False,**kw):
        if not tensor.is_cuda:return original_ar(tensor,op=op or dist.ReduceOp.SUM,group=group,async_op=async_op,**kw)
        return Done() if async_op else None
    def ag(output,input,group=None,async_op=False,**kw):
        if not input.is_cuda:return original_ag(output,input,group=group,async_op=async_op,**kw)
        dst=output.reshape(-1);src=input.reshape(-1)
        for offset in range(0,dst.numel(),src.numel()):dst[offset:offset+src.numel()].copy_(src)
        return Done() if async_op else None
    def rs(output,input,op=None,group=None,async_op=False,**kw):
        if not input.is_cuda:return original_rs(output,input,op=op or dist.ReduceOp.SUM,group=group,async_op=async_op,**kw)
        n=output.numel();r=dist.get_rank(group);output.reshape(-1).copy_(input.reshape(-1)[r*n:(r+1)*n])
        return Done() if async_op else None
    def list_ag(output,input,group=None,async_op=False,**kw):
        if not input.is_cuda:return original_list_ag(output,input,group=group,async_op=async_op,**kw)
        for target in output:target.copy_(input)
        return Done() if async_op else None
    dist.all_reduce=ar;dist.all_gather_into_tensor=ag;dist.reduce_scatter_tensor=rs
    dist.all_gather=list_ag
    dist._all_gather_base=ag
    dist._reduce_scatter_base=rs
    dist.distributed_c10d.all_gather_into_tensor=ag
    dist.distributed_c10d.reduce_scatter_tensor=rs
    dist.distributed_c10d._all_gather_base=ag
    dist.distributed_c10d._reduce_scatter_base=rs
