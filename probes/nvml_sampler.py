"""Process sampling; run separately from timed trials. Intervals are targets."""
import argparse,ctypes as C,json,os,signal,time
from pathlib import Path
class Memory(C.Structure):_fields_=[('total',C.c_ulonglong),('free',C.c_ulonglong),('used',C.c_ulonglong)]
def main():
    p=argparse.ArgumentParser();p.add_argument('--interval-ms',type=float,choices=[1,20],required=True);p.add_argument('--output',required=True);p.add_argument('--pid',type=int);p.add_argument('--device',type=int,default=0);p.add_argument('--uuid');a=p.parse_args()
    lib=C.CDLL('libnvidia-ml.so.1');lib.nvmlInit_v2.restype=C.c_int
    if lib.nvmlInit_v2():raise RuntimeError('NVML init failed')
    lib.nvmlDeviceGetHandleByIndex_v2.argtypes=[C.c_uint,C.POINTER(C.c_void_p)]
    lib.nvmlDeviceGetMemoryInfo.argtypes=[C.c_void_p,C.POINTER(Memory)]
    handle=C.c_void_p()
    if a.uuid:
        lib.nvmlDeviceGetHandleByUUID.argtypes=[C.c_char_p,C.POINTER(C.c_void_p)]
        code=lib.nvmlDeviceGetHandleByUUID(a.uuid.encode(),C.byref(handle))
    else:code=lib.nvmlDeviceGetHandleByIndex_v2(a.device,C.byref(handle))
    if code:raise RuntimeError('NVML device lookup failed')
    running=True
    def stop(*unused):
        nonlocal running;running=False
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    samples=0;peak=0;gaps=[];last=time.monotonic_ns();start=last;deadline=time.monotonic()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        while running:
            if a.pid:
                try:os.kill(a.pid,0)
                except ProcessLookupError:break
            mem=Memory();rc=lib.nvmlDeviceGetMemoryInfo(handle,C.byref(mem));now=time.monotonic_ns()
            if rc:raise RuntimeError(f'NVML memory read failed: {rc}')
            peak=max(peak,int(mem.used));samples+=1
            if samples>1:gaps.append((now-last)/1e6)
            last=now;f.write(json.dumps(dict(time_ns=time.time_ns(),monotonic_ns=now,used_bytes=int(mem.used)))+'\n')
            deadline+=a.interval_ms/1000
            time.sleep(max(0,deadline-time.monotonic()))
    out.with_suffix('.summary.json').write_text(json.dumps(dict(peak_bytes=peak,samples=samples,target_interval_ms=a.interval_ms,mean_interval_ms=sum(gaps)/len(gaps) if gaps else None,max_interval_ms=max(gaps) if gaps else None,seconds=(last-start)/1e9,scope='whole device, includes other processes; sampled peak may miss transients'),indent=2))
    lib.nvmlShutdown()
if __name__=='__main__':main()
