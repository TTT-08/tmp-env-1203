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
    variant: str | None = None
    execution: str = "concurrent"
