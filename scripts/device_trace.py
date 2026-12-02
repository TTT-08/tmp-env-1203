"""Measure the intersection of two streams' device work on a common clock."""
import ctypes as C
from bench_stats import ROOT


def union(intervals):
    spans = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
        else:
            spans.append((start, end))
    return spans


def intersection_duration(first, second):
    first, second = union(first), union(second)
    left = right = 0
    total = 0
    while left < len(first) and right < len(second):
        a0, a1 = first[left]
        b0, b1 = second[right]
        total += max(0, min(a1, b1) - max(a0, b0))
        if a1 <= b1:
            left += 1
        else:
            right += 1
    return total


class Interval(C.Structure):
    _fields_ = [
        ("start", C.c_uint64), ("end", C.c_uint64),
        ("lane", C.c_uint32), ("kind", C.c_uint32),
    ]


class DeviceTrace:
    def __init__(self, streams):
        self.lib = C.CDLL(str(ROOT / "build/lib/libdevice_trace.so"))
        self.lib.deviceTraceStart.argtypes = [C.c_void_p, C.c_void_p]
        self.lib.deviceTraceStart.restype = C.c_int
        self.lib.deviceTraceTime.restype = C.c_uint64
        self.lib.deviceTraceStop.restype = C.c_int
        self.lib.deviceTraceRead.argtypes = [
            C.POINTER(Interval), C.c_size_t, C.POINTER(C.c_ulonglong),
        ]
        self.lib.deviceTraceRead.restype = C.c_size_t
        self.check(self.lib.deviceTraceStart(*(s.cuda_stream for s in streams)))

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"CUPTI device trace failed ({code})")

    def now(self):
        timestamp = self.lib.deviceTraceTime()
        if not timestamp:
            raise RuntimeError("CUPTI timestamp unavailable")
        return timestamp

    def finish(self, rows):
        self.check(self.lib.deviceTraceStop())
        missing = C.c_ulonglong()
        count = self.lib.deviceTraceRead(None, 0, C.byref(missing))
        intervals = (Interval * count)()
        actual = self.lib.deviceTraceRead(intervals, count, C.byref(missing))
        if actual != count or missing.value:
            raise RuntimeError(f"Incomplete device trace ({missing.value} lost records)")
        for row in rows:
            start, end = row.pop("trace_window_ns")
            lanes = [[], []]
            records = []
            for item in intervals:
                if item.start < end and item.end > start:
                    begin, finish = max(start, item.start), min(end, item.end)
                    lanes[item.lane].append((begin, finish))
                    records.append([
                        item.lane, item.kind, begin - start, finish - start,
                    ])
            if not all(lanes):
                raise RuntimeError("Missing GPU activity for a benchmark stream")
            row["gpu_overlap_ms"] = intersection_duration(*lanes) / 1e6
            row["device_activity_ns"] = records
