"""GPU worker for fixed-size collective and chained workloads."""
import argparse
import ctypes as C
import datetime
import json
import os
import sys
import time
import traceback
from pathlib import Path

from bench_stats import RuntimeStats
from device_trace import DeviceTrace, intersection_duration
from runtime_config import ROOT, configure

P, I, Z = C.c_void_p, C.c_int, C.c_size_t
TREES = {
    "raw": "zipccl", "old": "coccl_baseline", "runtime": "runtime",
    "ncclz": "ncclz", "uccl": "ucclzip", "zip": "zipccl",
}
OPERATIONS = {"rs": "ReduceScatter", "ag": "AllGather", "ar": "AllReduce", "a2a": "AllToAll"}


class UniqueId(C.Structure):
    _fields_ = [("data", C.c_char * 128)]


class Transport:
    def __init__(self, args, rank, members, control, torch, dist):
        self.args = args
        self.control = control
        self.rank = members.index(rank)
        self.world = len(members)
        self.nodes = len({r // int(os.environ["LOCAL_WORLD_SIZE"]) for r in members})
        self.device = torch.cuda.current_device()
        self.path = ROOT / "build" / TREES[args.method] / "lib/libnccl.so.2"
        self.lib = C.CDLL(str(self.path), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
        self.plans = {}
        signatures = {
            "ncclGetUniqueId": [P], "ncclCommInitRank": [P, I, UniqueId, I],
            "ncclCommDestroy": [P], "ncclGetVersion": [P], "ncclGetErrorString": [I],
            "ncclGroupStart": [], "ncclGroupEnd": [],
            "ncclSend": [P, Z, I, I, P, P], "ncclRecv": [P, Z, I, I, P, P],
        }
        for name, arguments in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = arguments
            function.restype = I
        self.lib.ncclGetErrorString.restype = C.c_char_p
        uid = UniqueId()
        if self.rank == 0:
            self.check(self.lib.ncclGetUniqueId(C.byref(uid)))
        objects = [bytes(uid) if self.rank == 0 else None]
        dist.broadcast_object_list(objects, src=members[0], group=control)
        self.comm = P()
        self.check(self.lib.ncclCommInitRank(C.byref(self.comm), self.world,
                                            UniqueId.from_buffer_copy(objects[0]), self.rank))
        version = I()
        self.check(self.lib.ncclGetVersion(C.byref(version)))
        self.version = version.value
        if args.method in {"ncclz", "uccl", "zip"}:
            self.api = C.CDLL(str(ROOT / "build/lib/libminimal_codec_api.so"))
            self.api.benchTypedCodecCreate.argtypes = [C.c_char_p] * 4 + [I, Z, I, I, I, I, P, I]
            self.api.benchTypedCodecCreate.restype = P
            self.api.benchNativeCodecRun.argtypes = [P, P, P, P]
            self.api.benchNativeCodecRun.restype = I
            self.api.benchNativeCodecLastError.restype = C.c_char_p
            self.api.benchNativeCodecDestroy.argtypes = [P]
            self.api.benchHierCommRelease.argtypes = [P]
            self.api.benchHierCommRelease.restype = I

    def check(self, code):
        if code:
            detail = self.lib.ncclGetErrorString(code).decode(errors="replace")
            raise RuntimeError(f"{self.args.method} collective error {code}: {detail}")

    def call(self, op, x, y, stream):
        method = self.args.method
        ptrs = x.data_ptr(), y.data_ptr()
        handle = stream.cuda_stream
        if method in {"ncclz", "uccl", "zip"}:
            key = op, x.numel()
            if key not in self.plans:
                codec = self.args.codec
                settings = (ROOT / "configs/codecs" / f"{codec}.toml").read_text()
                settings = ",".join(line.replace('"', "").replace(" ", "")
                                    for line in settings.splitlines() if line.strip())
                plan = self.api.benchTypedCodecCreate(
                    str(self.path).encode(),
                    str(ROOT / "build/plugins" / f"lib{codec}.so").encode(),
                    codec.encode(), settings.encode(), {"ag": 0, "a2a": 1, "rs": 2, "ar": 3}[op],
                    x.numel(), self.rank, self.world, self.device, self.nodes, self.comm, 7,
                )
                if not plan:
                    raise RuntimeError(self.api.benchNativeCodecLastError().decode())
                self.plans[key] = plan
            if self.api.benchNativeCodecRun(self.plans[key], *ptrs, handle):
                raise RuntimeError(self.api.benchNativeCodecLastError().decode())
            return
        if method == "raw" and op == "a2a":
            count = x.numel() // self.world
            self.check(self.lib.ncclGroupStart())
            for peer in range(self.world):
                self.check(self.lib.ncclSend(ptrs[0] + peer * count * 4, count, 7,
                                             peer, self.comm, handle))
                self.check(self.lib.ncclRecv(ptrs[1] + peer * count * 4, count, 7,
                                             peer, self.comm, handle))
            self.check(self.lib.ncclGroupEnd())
            return
        reduction = op in {"rs", "ar"}
        suffix = OPERATIONS[op]
        if method != "raw":
            suffix += "Comp" + ("TwoShot" if reduction else "")
        function = getattr(self.lib, ("coccl" if method == "runtime" else "nccl") + suffix)
        function.argtypes = [P, P, Z, I] + ([I] if reduction else []) + [P, P]
        function.restype = I
        count = {"rs": y.numel(), "a2a": x.numel() // self.world}.get(op, x.numel())
        self.check(function(*ptrs, count, 7, *([0] if reduction else []), self.comm, handle))

    def close(self):
        for plan in self.plans.values():
            self.api.benchNativeCodecDestroy(plan)
        if self.plans:
            self.check(self.api.benchHierCommRelease(self.comm))
        self.check(self.lib.ncclCommDestroy(self.comm))


def paired_memberships(world, local):
    width = 4
    if world % local or local % width:
        raise ValueError("The paired workload requires four-rank groups on each node")
    rows = [list(range(start, start + width)) for start in range(0, world, width)]
    columns = [[base + lane + width * j for j in range(width)]
               for base in range(0, world, width * width) for lane in range(width)
               if base + lane + width * (width - 1) < world]
    if sum(map(len, columns)) != world:
        raise ValueError("The paired workload requires a complete 4 by 4 communicator grid")
    return rows + columns


def work_buffers(args, transports, torch):
    elements = args.bytes // 4

    def data(transport, count=elements):
        generator = torch.Generator(device="cuda").manual_seed(20261001 + transport.rank)
        return torch.randn((count,),generator=generator,device="cuda",dtype=torch.float32)

    def empty(count=elements):
        return torch.empty(count, device="cuda", dtype=torch.float32)

    if args.bytes <= 0 or any(args.bytes % (4 * t.world) for t in transports):
        raise ValueError("FP32 payload must divide each communicator's shard alignment")
    if args.op == "concurrent":
        if args.variant:
            calls = []
            for lane, transport in enumerate(transports):
                reduced, gathered, summed, exchanged = empty(elements // transport.world), empty(), empty(), empty()
                calls.extend([
                    ("rs", lane, data(transport), reduced),
                    ("ag", lane, reduced, gathered),
                    ("ar", lane, gathered, summed),
                    ("a2a", lane, summed, exchanged),
                ])
            # Interleave the two chains to expose independent work.
            return [calls[index + lane * 4] for index in range(4) for lane in range(2)]
        first, second = transports
        summed, exchange = empty(), empty()
        # The AG input is 2 GiB. RS writes an ordered dependency into its first shard.
        gather_input = data(second)
        shard = gather_input[:elements // second.world]
        gathered = empty(elements * second.world)
        calls = [
            ("ar", 0, data(first), summed),
            ("rs", 1, data(second), shard),
            ("a2a", 0, summed, exchange),
            ("ag", 1, gather_input, gathered),
        ]
        return calls
    transport = transports[0]
    shard = elements // transport.world
    if args.op in {"c1", "c3", "chain"}:
        reduced, gathered = empty(shard), empty()
        calls = [("rs", 0, data(transport), reduced), ("ag", 0, reduced, gathered)]
        if args.op != "c1":
            summed = empty()
            calls += [("ar", 0, gathered, summed), ("a2a", 0, summed, empty())]
        return calls
    return [(args.op, 0, data(transport, shard if args.op == "ag" else elements),
             empty(shard if args.op == "rs" else elements))]


def validate_outputs(calls, transports, args, torch):
    import torch.distributed as dist
    for op, lane, source, dest in calls:
        transport = transports[lane]
        world = transport.world
        indices = torch.linspace(0, dest.numel() - 1, steps=min(8192, dest.numel()),
                                 device="cuda", dtype=torch.float64).long()
        actual = dest[indices].cpu()
        if op == "ar":
            expected = source[indices].cpu()
            dist.all_reduce(expected,group=transport.control)
        elif op == "rs":
            offsets = torch.arange(world,device="cuda")[:,None]*dest.numel()+indices[None,:]
            samples = source[offsets].cpu()
            dist.all_reduce(samples,group=transport.control)
            expected = samples[transport.rank]
        else:
            chunk = source.numel() if op == "ag" else source.numel()//world
            offsets = indices.remainder(chunk)
            if op == "a2a":
                offsets = torch.arange(world,device="cuda")[:,None]*chunk+offsets[None,:]
            samples = source[offsets].cpu()
            peers = [torch.empty_like(samples) for _ in range(world)]
            dist.all_gather(peers,samples,group=transport.control)
            values = torch.stack(peers)
            if op == "a2a":values = values[:,transport.rank,:]
            expected = values[indices.cpu()//chunk,torch.arange(indices.numel())]
        tolerance = 1e-5 if args.method == "raw" or args.codec == "dietgpu" else 0.35
        error = (torch.linalg.vector_norm(actual - expected) /
                 torch.linalg.vector_norm(expected).clamp_min(1e-20)).item()
        if not torch.isfinite(actual).all().item() or not error <= tolerance:
            raise RuntimeError(f"{op} sampled numerical check failed: relative L2={error}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=TREES, required=True)
    parser.add_argument("--op", choices=[*OPERATIONS, "c1", "c3", "chain", "concurrent"], required=True)
    parser.add_argument("--codec", choices=["sdp4bit", "zfp", "dietgpu"], default="sdp4bit")
    parser.add_argument("--bytes", type=int, default=2**31)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pool-mode", choices=["primitive_private", "shared_pool", "single_slot_cap"])
    parser.add_argument("--variant", choices=["L0P0", "L1P0", "L0P1", "L1P1", "L1P1_cap"])
    parser.add_argument("--execution", choices=["concurrent", "sequential"], default="concurrent")
    parser.add_argument("--quick-test", action="store_true")
    args = parser.parse_args()
    if args.warmup < 1 or args.iterations < 1:
        parser.error("At least one warmup and one measured iteration are required")
    rank, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"))
    mode = os.environ.get("SUITE_MEASURE_MODE", "timing")
    if args.op == "concurrent":
        if not (args.pool_mode or args.variant) or args.method != "runtime" or (not args.quick_test and (args.warmup < 5 or args.iterations < 20)):
            parser.error("Exp 1 requires runtime pool mode, at least five warmups and twenty timed iterations")
        os.environ.update(COCCL_PAPER_WORKSPACE="unified", COCCL_STAGE_LIFETIME="1")
        if args.pool_mode == "single_slot_cap":
            os.environ["SUITE_MAX_POOL_SLOTS"] = "1"
    if args.variant:
        from ablation_control import configure_variant
        configure_variant(args.variant)
    if args.depth > 1 or args.auto:
        os.environ["COCCL_EXPERIMENTAL_SINGLE_NODE_DEPTH"] = "1"
    os.environ.update(NCCLZ_ENABLE="0", UZIP_NCCL_ENABLE="0", UZIP_NCCL_CODEC_ENABLE="0",
                      COCCL_PIPELINE_GRAPH="0")
    configure(args.output, args.codec, args.depth, args.auto, args.method)

    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=600))
    transports = []
    families = ([list(range(world)), list(range(world))] if args.variant and args.op=="concurrent"
                else paired_memberships(world, local) if args.op=="concurrent" else [list(range(world))])
    for members in families:
        control = dist.new_group(members, backend="gloo") if len(families) > 1 else None
        if rank in members:
            transports.append(Transport(args, rank, members, control, torch, dist))
    streams = [torch.cuda.Stream() for _ in transports]
    if args.execution == "sequential":
        streams = [streams[0]] * len(transports)
    if args.op == "concurrent":
        driver = C.CDLL("libcuda.so.1")
        driver.cuStreamGetFlags.argtypes = [P, C.POINTER(C.c_uint)]
        for stream in streams:
            flags = C.c_uint()
            if driver.cuStreamGetFlags(stream.cuda_stream, C.byref(flags)) or not flags.value & 1:
                raise RuntimeError("The paired workload requires two nonblocking CUDA streams")
    lib = transports[0].lib
    runtime = RuntimeStats(lib) if args.method == "runtime" else None
    control = None
    if args.variant:
        from ablation_control import PoolControl
        control = PoolControl(lib, args.variant)
    if args.pool_mode in {"shared_pool", "single_slot_cap"}:
        lib.suiteSetPoolOwner.argtypes = [P]
        lib.suiteSetPoolOwner.restype = None
        lib.suiteSetPoolOwner(transports[0].comm)
    if args.pool_mode == "primitive_private":
        lib.benchFollowupSetPrimitiveNamespace.argtypes = [C.c_uint]
        lib.benchFollowupSetPrimitiveNamespace.restype = None
    calls = work_buffers(args, transports, torch)
    torch.cuda.synchronize()
    if os.environ.get("SUITE_DYNAMIC_CACHE")=="1":
        if args.method!="runtime" or args.op!="ar" or not args.auto:
            raise ValueError("Dynamic cache verification requires runtime Auto AllReduce")
        del calls
        from dynamic_cache_check import run_dynamic
        result=run_dynamic(args,transports,streams,runtime,torch,dist,validate_outputs)
        (args.output/f"rank-{rank:02}.json").write_text(json.dumps(result,indent=2))
        for transport in reversed(transports):transport.close()
        dist.destroy_process_group()
        return

    memory = None
    if mode == "memory1":
        from device_memory import DeviceMemory
        memory = DeviceMemory([1], torch, endpoints=args.quick_test)
        base_used = memory.read()
        memory.start()

    def cycle(trace=None):
        dist.barrier()
        started = time.perf_counter()
        if trace:
            trace_start = trace.now()
            reference = torch.cuda.Event(enable_timing=True)
            reference.record()
            for stream in streams:
                stream.wait_event(reference)
        events = []
        for index, (op, lane, source, dest) in enumerate(calls):
            if control:
                control.select(transports[lane].comm, list(OPERATIONS).index(op) + 1)
            if args.pool_mode == "primitive_private":
                lib.benchFollowupSetPrimitiveNamespace(index + 1)
            stream = streams[lane]
            if trace:
                left = torch.cuda.Event(enable_timing=True)
                right = torch.cuda.Event(enable_timing=True)
                left.record(stream)
            transports[lane].call(op, source, dest, stream)
            if trace:
                right.record(stream)
                events.append((op, lane, left, right))
        for stream in streams:
            stream.synchronize()
        row = {"seconds": time.perf_counter() - started}
        if trace:
            row["trace_window_ns"] = trace_start, trace.now()
            spans = [(op, lane, reference.elapsed_time(left), reference.elapsed_time(right))
                     for op, lane, left, right in events]
            row["cuda_event_intervals_ms"] = spans
            row["cuda_event_overlap_ms"] = intersection_duration(
                [(x[2], x[3]) for x in spans if x[1] == 0],
                [(x[2], x[3]) for x in spans if x[1] == 1],
            )
        return row

    for _ in range(args.warmup):
        cycle()
    before = runtime.snapshot() if runtime else {}
    if runtime and mode != "memory1":
        runtime.reset_peak()
    trace = DeviceTrace(streams) if mode == "profile" else None
    rows = [cycle(trace) for _ in range(args.iterations)]
    if trace:
        trace.finish(rows)
    after = runtime.snapshot() if runtime else {}
    if (args.pool_mode == "single_slot_cap" or args.variant == "L1P1_cap") and (
        after["pool_blocks"] != 1 or after["cuMemCreate_calls"] != before["cuMemCreate_calls"]
    ):
        raise RuntimeError("Single-slot gate failed: unexpected steady-state backing allocation")
    sampled = memory.finish() if memory else {}
    validate_outputs(calls, transports, args, torch)
    result = {
        "rank": rank, "world": world, "method": args.method, "op": args.op,
        "codec": args.codec, "pool_mode": args.pool_mode, "nccl_version": transports[0].version,
        "bytes_per_rank_per_iter": sum(x.numel() * x.element_size() for _, _, x, _ in calls),
        "warmup": args.warmup, "rows": rows, "before": before, "after": after,
        "nvml": sampled, "base_used_bytes": base_used if memory else None,
        "compression_scope": ("common codec adapter" if args.method in {"ncclz", "uccl", "zip"}
                              else "native collective entry"),
        "variant": args.variant, "execution": args.execution,
        "input_distribution":"FP32 normal(0,1), generator seed 20261001 + communicator rank",
    }
    (args.output / f"rank-{rank:02}.json").write_text(json.dumps(result, indent=2))
    if control:
        control.clear()
    if args.pool_mode:
        lib.suiteSetPoolOwner.argtypes = [P]
        lib.suiteSetPoolOwner.restype = None
        lib.suiteSetPoolOwner(None)
    for transport in reversed(transports):
        transport.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if "--output" in sys.argv:
            path = Path(sys.argv[sys.argv.index("--output") + 1])
            path.mkdir(parents=True, exist_ok=True)
            (path / f"error-{os.environ.get('RANK', 'unknown')}.txt").write_text(traceback.format_exc())
        raise
