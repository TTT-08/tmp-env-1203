"""Restore the historical old async audit; preserve latest new runtime policy."""
import os

def install(gb):
    if os.environ.get('INTRO_METHOD')=='old':
        import audit_memory_adapter
        assert os.environ['BENCH_ALIGNED_ASYNC']=='1'
        assert os.environ['BENCH_SYNC_POLICY']=='async'
        assert os.environ['BENCH_OUTPUT_MODE']=='sizes'
        assert os.environ['SHARED_CODEC_NO_REUSE']=='0'
        audit_memory_adapter.install(gb)
    else:
        import memory_adapter
        memory_adapter.install(gb)
    gb.Backend=lambda method,codec,group,control,role='dp': (gb.CocclBackend if method=='coccl' else gb.ExternalBackend)(method,codec,group,control,role)

def finish_step(gb):
    # Historical audit retains plans and per-size output buffers until close.
    pass

def context_stats(gb):
    return [ctx.info() for ctx in gb.contexts]
