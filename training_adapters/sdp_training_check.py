"""Small numerical gate for each compressed ablation role, during warmup only."""
def check_backend(backend, dtype, execute, torch, dist, native_all_reduce):
    world, rank = backend.world, backend.rank
    count = 8192
    size = count * world if backend.role == "dp" else count
    source = ((torch.arange(size,device="cuda",dtype=torch.float32).remainder(31)+rank+1)/32).to(dtype)
    length = size // world if backend.role == "dp" else size * world if backend.role == "ag" else size
    actual = torch.empty(length,device="cuda",dtype=dtype)
    expected = torch.empty_like(actual)
    if backend.role == "dp":
        dist.reduce_scatter_tensor(expected,source,group=backend.group)
    elif backend.role == "ag":
        dist.all_gather_into_tensor(expected,source,group=backend.group)
    else:
        expected.copy_(source)
        native_all_reduce(expected,group=backend.group)
    execute(backend,source,actual,{torch.float32:7,torch.bfloat16:9}[dtype])
    torch.cuda.synchronize()
    error=(torch.linalg.vector_norm(actual.float()-expected.float()) /
           torch.linalg.vector_norm(expected.float()).clamp_min(1e-20)).item()
    if not torch.isfinite(actual).all().item() or error > .15:
        raise RuntimeError(f"SDP4Bit {backend.role} numerical gate failed: {error}")
    return dict(dtype=str(dtype),relative_l2=error,limit=.15,elements=size,
                scope="small warmup diagnostic; not a convergence or general error-bound proof")
