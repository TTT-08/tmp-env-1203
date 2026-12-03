"""NVML sampling threads sharing one rank's physical-device identity."""
import ctypes as C
import threading
import time


class MemoryInfo(C.Structure):
    _fields_ = [(name, C.c_ulonglong) for name in ("total", "free", "used")]


class DeviceMemory:
    def __init__(self, intervals, torch, downsample=False, endpoints=False):
        device = torch.cuda.get_device_properties(torch.cuda.current_device())
        identifier = str(getattr(device, "uuid", "") or "")
        if not identifier:
            raise RuntimeError("A physical CUDA device UUID is required for NVML")
        if not identifier.startswith(("GPU-", "MIG-")):
            identifier = "GPU-" + identifier
        self.nvml = C.CDLL("libnvidia-ml.so.1")
        self.nvml.nvmlDeviceGetHandleByUUID.argtypes = [C.c_char_p, C.POINTER(C.c_void_p)]
        self.nvml.nvmlDeviceGetMemoryInfo.argtypes = [C.c_void_p, C.POINTER(MemoryInfo)]
        self.check(self.nvml.nvmlInit_v2())
        self.device = C.c_void_p()
        self.check(self.nvml.nvmlDeviceGetHandleByUUID(identifier.encode(), C.byref(self.device)))
        self.intervals = intervals
        self.stop_signal = threading.Event()
        self.threads = []
        self.results = {}
        self.errors = {}
        self.start_ns = None
        self.downsample = downsample
        self.trace = []
        self.endpoints = endpoints
        self.endpoint_samples = []

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"NVML call failed ({code})")

    def read(self):
        info = MemoryInfo()
        self.check(self.nvml.nvmlDeviceGetMemoryInfo(self.device, C.byref(info)))
        return info.used

    def _sample(self, interval):
        samples = peak = max_gap = 0
        previous = None
        period_ns = interval * 1_000_000
        deadline = self.start_ns
        try:
            while not self.stop_signal.is_set():
                deadline += period_ns
                if self.stop_signal.wait(max(0, (deadline - time.monotonic_ns()) / 1e9)):
                    break
                value = self.read()
                now = time.monotonic_ns()
                if self.downsample:
                    self.trace.append((now - self.start_ns, int(value)))
                peak = max(peak, value)
                samples += 1
                if previous is not None:
                    max_gap = max(max_gap, now - previous)
                previous = now
                if now - deadline >= period_ns:
                    deadline += ((now - deadline) // period_ns) * period_ns
            span = (previous - self.start_ns) / 1e9 if previous else 0
            self.results[str(interval)] = {
                "peak_bytes": peak if samples else None, "samples": samples,
                "target_interval_ms": interval, "duration_s": span,
                "max_gap_ms": max_gap / 1e6 if samples > 1 else None,
            }
        except Exception as exc:
            self.errors[str(interval)] = str(exc)

    def start(self):
        self.start_ns = time.monotonic_ns()
        if self.endpoints:
            self.endpoint_samples = [(0, self.read())]
        for interval in self.intervals:
            thread = threading.Thread(target=self._sample, args=(interval,), daemon=True)
            self.threads.append(thread)
            thread.start()

    def finish(self):
        if self.endpoints:
            value = self.read()
            self.endpoint_samples.append((time.monotonic_ns() - self.start_ns, value))
        self.stop_signal.set()
        for thread in self.threads:
            thread.join()
        if self.endpoints:
            sample = self.results["1"]
            sample["periodic_samples"] = sample["samples"]
            sample["endpoint_samples"] = len(self.endpoint_samples)
            sample["samples"] += len(self.endpoint_samples)
            sample["peak_bytes"] = max(sample["peak_bytes"] or 0,
                                       *(used for _, used in self.endpoint_samples))
            if self.downsample:
                self.trace = sorted(self.trace + self.endpoint_samples)
        if self.downsample:
            self.results["20"] = downsample_trace(self.trace,20)
            self.results["1"]["trajectory_ns_bytes"] = self.trace
        self.nvml.nvmlShutdown()
        if self.errors or any(not x["samples"] for x in self.results.values()):
            raise RuntimeError(f"Incomplete NVML observation: {self.errors}")
        return self.results


def downsample_trace(trace, interval_ms):
    selected = []
    next_ns = interval_ms * 1_000_000
    for timestamp, used in trace:
        if timestamp >= next_ns:
            selected.append((timestamp, used))
            next_ns = (timestamp // (interval_ms * 1_000_000) + 1) * interval_ms * 1_000_000
    return {"peak_bytes": max((used for _,used in selected), default=None),
            "samples":len(selected),"target_interval_ms":interval_ms,
            "source":"same 1 ms trajectory; first observation at each elapsed 20 ms boundary"}
