import ctypes as C
def snapshot(gb):
    contexts=[c for c in gb.contexts if isinstance(c,gb.CocclBackend) and not isinstance(c,gb.ExternalBackend)]
    if not contexts:return {}
    lib=contexts[0].lib;U=C.c_ulonglong
    a=(U*34)();lib.benchPoolAudit.argtypes=[C.POINTER(U),C.c_size_t]
    if lib.benchPoolAudit(a,34):raise RuntimeError('Pool snapshot failed')
    counts=(U*3)();ms=C.c_double();lib.suiteLeaseSnapshot.argtypes=[C.POINTER(U),C.POINTER(C.c_double)]
    if lib.suiteLeaseSnapshot(counts,C.byref(ms)):raise RuntimeError('Lease snapshot failed')
    tuning=(U*5)();lib.suiteTuningSnapshot.argtypes=[C.POINTER(U)];lib.suiteTuningSnapshot(tuning)
    return dict(vmm_pool_peak_bytes=int(a[30]),pool_bytes=int(a[20]),window_register=int(a[2]),ordinary_register=int(a[3]),zero_wait_reuse_cnt=int(counts[0]),concurrent_multi_lease_cnt=int(counts[1]),stall_ms=ms.value,tuning_cache_hits=int(tuning[0]),tuning_cache_misses=int(tuning[1]),selected_slices=int(tuning[2]),selected_slice_bytes=int(tuning[3]))
