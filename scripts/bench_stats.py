"""Typed Python access to the runtime's measurement counters."""
import ctypes as C
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
U64 = C.c_ulonglong


class RuntimeStats:
    def __init__(self, lib=None):
        self.lib = lib or C.CDLL(
            str(ROOT / "build/runtime/lib/libnccl.so.2"),
            mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND,
        )
        self.lib.cocclBenchReadCounters.argtypes = [C.POINTER(U64)]
        self.lib.cocclBenchReadCounters.restype = None
        self.lib.cocclBenchResetPeak.argtypes = []
        self.lib.cocclBenchResetPeak.restype = None
        self.lib.cocclBenchBeginCold.argtypes = []
        self.lib.cocclBenchBeginCold.restype = None
        self.lib.cocclBenchReadCold.argtypes = [C.POINTER(U64), C.c_size_t, C.POINTER(U64)]
        self.lib.cocclBenchReadCold.restype = C.c_size_t
        self.lib.cocclBenchSlotWait.argtypes = [C.POINTER(U64), C.POINTER(C.c_double)]
        self.lib.cocclBenchSlotWait.restype = C.c_int
        self.lib.benchPoolAudit.argtypes = [C.POINTER(U64), C.c_size_t]
        self.lib.benchPoolAudit.restype = C.c_int

    def snapshot(self):
        values = (U64 * 7)()
        self.lib.cocclBenchReadCounters(values)
        keys = (
            "cuMemCreate_calls", "pool_peak_bytes", "pool_physical_bytes",
            "symmetric_ipc_imports", "gpudirect_rdma_registrations",
            "max_workspace_bytes", "max_selected_k",
        )
        report = dict(zip(keys, map(int, values)))
        audit = (U64 * 34)()
        if self.lib.benchPoolAudit(audit, len(audit)):
            raise RuntimeError("Runtime memory audit failed")
        count, ms = U64(), C.c_double()
        if self.lib.cocclBenchSlotWait(C.byref(count), C.byref(ms)):
            raise RuntimeError("Runtime slot wait audit failed")
        report.update(
            ncclCommRegister_calls=int(audit[3]),
            ncclCommWindowRegister_calls=int(audit[2]),
            symmetric_windows=int(audit[31]),
            pool_blocks=int(audit[26]),
            slot_wait_calls=count.value,
            slot_wait_ms=ms.value,
        )
        return report

    def reset_peak(self):
        self.lib.cocclBenchResetPeak()

    def begin_cold(self):
        self.lib.cocclBenchBeginCold()

    def read_cold(self):
        times = (U64 * 2)()
        count = self.lib.cocclBenchReadCold(None, 0, times)
        words = (U64 * (4 * count))()
        if self.lib.cocclBenchReadCold(words, count, times) != count:
            raise RuntimeError("Cold-start key capture changed after stopping")
        return {
            "keys": [list(words[i:i + 4]) for i in range(0, len(words), 4)],
            "workspace_setup_s": times[0] / 1e9,
            "stage_profiling_s": times[1] / 1e9,
            "setup_total_s": sum(times) / 1e9,
        }
