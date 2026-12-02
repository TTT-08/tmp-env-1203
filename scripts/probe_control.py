import atexit,os,subprocess,sys
from pathlib import Path
def start(output):
    mode=os.environ.get('SUITE_MEASURE_MODE','timing')
    if not mode.startswith('memory'):return None
    import torch
    root=Path(__file__).resolve().parents[1]
    props=torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid=getattr(props,'uuid',None)
    if not uuid:raise RuntimeError('GPU UUID required to map CUDA device to NVML reliably')
    env=os.environ.copy();env.pop('MEMHOOK_OUTPUT_DIR',None)
    preloads=[x for x in env.get('LD_PRELOAD','').replace(':',' ').split() if Path(x).name!='libmemhook.so']
    if preloads:env['LD_PRELOAD']=':'.join(preloads)
    else:env.pop('LD_PRELOAD',None)
    p=subprocess.Popen([sys.executable,str(root/'probes/nvml_sampler.py'),'--interval-ms','20' if mode=='memory20' else '1','--uuid',str(uuid),'--pid',str(os.getpid()),'--output',str(Path(output)/f'nvml-rank-{os.environ.get("RANK","0")}.jsonl')],env=env)
    def stop():
        if p.poll() is None:p.terminate()
        try:p.wait(timeout=10)
        except subprocess.TimeoutExpired:p.kill();p.wait()
    atexit.register(stop);return p
