"""Figure 9 controls, with stage-local scratch borrowing held fixed."""
import ctypes as C
import os

VARIANTS = ("L0P0", "L1P0", "L0P1", "L1P1", "L1P1_cap")


def configure_variant(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    reuse = variant[1] == "1"
    os.environ.update(
        COCCL_PAPER_WORKSPACE="auto" if reuse else "no_reuse",
        COCCL_STAGE_LIFETIME="1", COCCL_REUSE_PARENT_COMM="1",
        COCCL_STREAM_ORDERED_COALESCE="1",
        COCCL_ACTIVE_WORKSPACE_BUDGET_MIB="0", COCCL_POOL_RETAIN_MIB="0",
        COCCL_PIPELINE_GRAPH="0", COCCL_PAPER_EXECUTOR="auto",
        BENCH_FIG9="1",
    )
    if variant.endswith("_cap"):
        # A slot is one lease. Unified placement keeps the call's raw and
        # registered scratch in that lease while preserving lifetime aliasing.
        os.environ.update(SUITE_MAX_POOL_SLOTS="1", COCCL_PAPER_WORKSPACE="unified")
    else:
        os.environ.pop("SUITE_MAX_POOL_SLOTS", None)


class PoolControl:
    def __init__(self, lib, variant):
        self.lib, self.variant, self.owner = lib, variant, None
        lib.suiteSetPoolOwner.argtypes = [C.c_void_p]
        lib.suiteSetPoolOwner.restype = None
        lib.benchFollowupSetPrimitiveNamespace.argtypes = [C.c_uint]
        lib.benchFollowupSetPrimitiveNamespace.restype = C.c_int

    def select(self, communicator, primitive):
        shared = self.variant[3] == "1"
        if self.owner is None:
            self.owner = communicator
        self.lib.suiteSetPoolOwner(self.owner if shared else None)
        code = self.lib.benchFollowupSetPrimitiveNamespace(0 if shared else primitive)
        if code:
            raise RuntimeError("Could not select a private cache namespace")

    def clear(self):
        self.lib.suiteSetPoolOwner(None)
        self.lib.benchFollowupSetPrimitiveNamespace(0)
