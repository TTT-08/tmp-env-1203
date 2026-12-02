"""Configure probe preload before importing the CUDA runtime in each worker."""
import os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];mode=os.environ.get('SUITE_MEASURE_MODE','timing')
env=os.environ.copy()
if mode.startswith('memory'):
    env['MEMHOOK_OUTPUT_DIR']=env['SUITE_OUTPUT']
    env['LD_PRELOAD']=str(root/'build/lib/libmemhook.so')+(':'+env['LD_PRELOAD'] if env.get('LD_PRELOAD') else '')
else:
    env.pop('MEMHOOK_OUTPUT_DIR',None)
    if 'libmemhook' in env.get('LD_PRELOAD',''):raise SystemExit('Timing trial cannot preload memhook')
os.execve(sys.executable,[sys.executable,*sys.argv[1:]],env)
