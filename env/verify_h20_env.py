import argparse,ctypes as C,importlib,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--distributed',action='store_true');p.add_argument('--allow-other-gpu',action='store_true');p.add_argument('--mock-data',action='store_true',default=os.environ.get('MOCK_DATA')=='1');a=p.parse_args()
checks=[]
def check(name,fn):
    try:value=fn();checks.append(dict(check=name,status='PASS',detail=value));print('PASS',name,value)
    except Exception as e:checks.append(dict(check=name,status='FAIL',detail=str(e)));print('FAIL',name,str(e))
def gpu():
    import torch
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK','0')))
    d=torch.cuda.get_device_properties(torch.cuda.current_device())
    if not a.allow_other_gpu:
        assert 'H20' in d.name and d.major==9,(d.name,d.major,d.minor)
        assert d.total_memory>=90*2**30,'GPU memory below expected H20 capacity'
    return dict(name=d.name,bytes=d.total_memory,capability=[d.major,d.minor],torch=torch.__version__,cuda=torch.version.cuda,nccl=torch.cuda.nccl.version())
def vmm():
    lib=C.CDLL('libcuda.so.1');device=C.c_int();support=C.c_int()
    assert lib.cuInit(0)==0
    assert lib.cuDeviceGet(C.byref(device),int(os.environ.get('LOCAL_RANK','0')))==0
    # CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102.
    assert lib.cuDeviceGetAttribute(C.byref(support),102,device)==0 and support.value==1
    return True
def model():
    folder=Path(os.environ['TOKENIZER_PATH']);assert folder.is_dir()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    return dict(vocabulary=len(tok),mock_data=a.mock_data)
def data():
    if a.mock_data:return 'synthetic input selected; no dataset quality claim'
    prefix=Path(os.environ['DATA_PATH'])
    for suffix in ['.bin','.idx']:
        f=Path(str(prefix)+suffix);assert f.is_file() and f.stat().st_size>0,f.name
    return 'indexed files present'
def megatron():
    root=Path(os.environ['MEGATRON_ROOT']);sys.path.insert(0,str(root))
    import megatron.core
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    assert commit=='309ffca6a40553362d44fd17efc56b772fa1aa44',commit
    import transformer_engine.pytorch
    import apex
    return commit
def distributed():
    import datetime,torch,torch.distributed as dist
    dist.init_process_group('gloo',timeout=datetime.timedelta(seconds=120));world=dist.get_world_size()
    assert world in [8,16],world
    t=torch.tensor([dist.get_rank()+1.]);dist.all_reduce(t);assert t.item()==world*(world+1)/2
    group=dist.new_group(backend='nccl',timeout=datetime.timedelta(seconds=120));t=t.cuda();t.fill_(1);dist.all_reduce(t,group=group);assert t.item()==world
    dist.barrier();dist.destroy_process_group();return dict(world=world,gloo=True,nccl=True)
for name,fn in [('GPU',gpu),('CUDA VMM',vmm),('Megatron + TE + Apex',megatron),('Tokenizer',model),('Dataset',data)]:check(name,fn)
if a.distributed:check('Distributed connectivity',distributed)
out=Path(os.environ.get('RESULTS_DIR',Path(__file__).resolve().parents[1]/'results'));out.mkdir(parents=True,exist_ok=True)
(out/f'environment-rank-{os.environ.get("RANK","local")}.json').write_text(json.dumps(checks,indent=2))
raise SystemExit(any(x['status']=='FAIL' for x in checks))
