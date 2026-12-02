"""Benchmark conditions shared by the launcher and dry runs."""
from dataclasses import dataclass, field
from itertools import product

MIB = 2**20
GIB = 2**30
SIZES = (512 * MIB, GIB, 2 * GIB)
COMPRESSED = ("old", "ncclz", "uccl", "zip")
CONTROLLED = ("old", "ncclz", "runtime")
BOUNDARY_SEQUENCES = (9216, 10240, 10752, 11264, 11776, 12288)
POLICIES = ("fewer_slices", "lower_memory")
POOLS = ("primitive_private", "shared_pool", "single_slot_cap")


@dataclass(frozen=True)
class Case:
    group: str
    name: str
    method: str
    nodes: int = 2
    op: str = "rs"
    size: int = 2 * GIB
    codec: str = "sdp4bit"
    depth: int = 1
    auto: bool = False
    modes: tuple = ("timing",)
    pool_mode: str | None = None
    policy: str | None = None
    algorithm: str | None = None
    model: str | None = None
    sequence: int | None = None
    tp: int = 4
    warmup: int = 5
    iterations: int = 20
    repeat: int | None = None
    controlled: bool = False
    shapes: tuple = ()
    environment: dict = field(default_factory=dict)


def train(group, name, method, sequence, **kwargs):
    options = {"model": "14b", "warmup": 15, "iterations": 25, "auto": method == "runtime"}
    options.update(kwargs)
    return Case(group, name, method, sequence=sequence, **options)


def micro_cases(experiment):
    if experiment == "smoke":
        return [
            Case("smoke", f"{nodes}x8-{method}", method, nodes=nodes, op="c1",
                 size=16 * MIB, warmup=1, iterations=2)
            for nodes, method in product((1, 2), ("raw", *COMPRESSED, "runtime"))
        ]
    if experiment == "1":
        return [
            Case("exp1", pool, "runtime", op="concurrent", pool_mode=pool,
                 modes=("timing", "profile"))
            for pool in POOLS
        ]
    if experiment == "2":
        rows = []
        depths = {"sdp4bit": (1, 2, 4, 8), "zfp": (4, 8), "dietgpu": (4, 8)}
        for nodes, op, size in product((1, 2), ("rs", "ag", "ar"), SIZES):
            name = f"{nodes}x8-{op}-{size // MIB}m"
            rows.append(Case("exp2_single", f"{name}-raw", "raw", nodes, op, size))
            for codec, choices in depths.items():
                for depth in choices:
                    rows.append(Case("exp2_single", f"{name}-{codec}-k{depth}", "runtime",
                                     nodes, op, size, codec=codec, depth=depth))
        for nodes, op, method in product((1, 2), ("c1", "c3"), ("runtime", *COMPRESSED)):
            rows.append(Case("exp2_chain", f"{nodes}x8-{op}-{method}", method,
                             nodes, op, modes=("memory1",)))
        return rows
    if experiment == "3":
        return [
            Case("exp3", f"{op}-{method}-{algorithm.lower()}", method, op=op, algorithm=algorithm,
                 environment={"NCCL_ALGO": algorithm, "NCCL_PROTO": "Simple", "NCCL_NVLS_ENABLE": "0"})
            for op, method, algorithm in product(("ar", "rs"), ("raw", "runtime"), ("Ring", "Tree"))
        ]
    if experiment == "5":
        return [
            Case("exp5_chain", f"{op}-{codec}-{size // MIB}m-{policy}", "runtime",
                 op=op, size=size, codec=codec, auto=True, policy=policy,
                 modes=("timing", "memory1"))
            for op, codec, size, policy in product(("c1", "c3"), ("sdp4bit", "zfp"), SIZES, POLICIES)
        ]
    raise ValueError(f"Unknown micro experiment {experiment}")


def exp4_feasible(sequence):
    return [
        train("exp4_feasible", method, method, sequence, modes=("memory1",))
        for method in ("raw", "compute", *COMPRESSED, "runtime")
    ]


def probe_case(sequence, method):
    return train("exp4_probe", f"{sequence}-{method}", method, sequence, warmup=0, iterations=2)


def exp4_boundary(sequence):
    result = [
        train("exp4_boundary", "runtime-tp4", "runtime", sequence),
        train("exp4_boundary", "raw-tp4", "raw", sequence),
    ]
    result.extend(train("exp4_boundary", f"{method}-tp8", method, sequence, tp=8)
                  for method in COMPRESSED)
    return result


def exp4_variance(sequence):
    return [train("exp4_variance", f"launch-{i + 1}", "runtime", sequence,
                  modes=("dual_nvml",), repeat=i + 1) for i in range(5)]


def exp4_dynamic(sequence):
    return train("exp4_dynamic", "alternating", "runtime", sequence, warmup=4, iterations=10,
                 shapes=(sequence, sequence // 2))


def exp4_controlled(sequence, label):
    return [train(f"exp4_controlled_{label}", method, method, sequence,
                  controlled=True, modes=("memory1",)) for method in CONTROLLED]


def exp5_training(sequence):
    return [
        train("exp5_training", f"{model}-{policy}", "runtime", sequence,
              model=model, auto=True, policy=policy, modes=("timing", "memory1"))
        for model, policy in product(("14b", "8b"), POLICIES)
    ]
