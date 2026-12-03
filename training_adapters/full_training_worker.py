import argparse,atexit,json,os,runpy,sys,time,re,shutil
from collections import Counter
from pathlib import Path
R=Path(__file__).resolve().parent
REPO_ROOT=R.parent
M=Path(os.environ['MEGATRON_ROOT'])
p=argparse.ArgumentParser();p.add_argument('--method',choices=['raw','old','ncclz','uccl','zip','coccl'],required=True);p.add_argument('--output',required=True)
p.add_argument('--warmup',type=int,default=2);p.add_argument('--iterations',type=int,default=5)
p.add_argument('--seq',type=int,default=512);p.add_argument('--micro-batch',type=int,default=1)
p.add_argument('--global-batch',type=int,default=128);p.add_argument('--bucket-elements',type=int,default=33554432)
p.add_argument('--codec',choices=['sdp4bit','dietgpu'],default='sdp4bit')
p.add_argument('--tp',type=int,choices=[1,2,4,8],default=1)
p.add_argument('--model',choices=['8b','14b','32b'],default='8b')
p.add_argument('--initialization',choices=['pretrained','random'],default='pretrained')
p.add_argument('--mock-data',action='store_true',default=os.environ.get('MOCK_DATA')=='1')
p.add_argument('--shape-sequence',default='')
p.add_argument('--verify-hf',action='store_true',help='Optional full HF model comparison; uses additional GPU memory')
p.add_argument('--recompute',choices=['none','selective','full'],default='selective')
p.add_argument('--controlled',action='store_true')
p.add_argument('--variant',choices=['L0P0','L1P0','L0P1','L1P1','L1P1_cap'])
p.add_argument('--depth',type=int,choices=range(1,17),default=1)
p.add_argument('--auto',action=argparse.BooleanOptionalAction,default=True)
p.add_argument('--dynamic-check',action='store_true')
a=p.parse_args();out=Path(a.output);world=int(os.environ['WORLD_SIZE']);rank=int(os.environ['RANK'])
out.mkdir(parents=True,exist_ok=True)
model_dir=Path(os.environ.get('MODEL_PATH_'+a.model.upper(),str(Path(os.environ['MODEL_DIR'])/a.model)))
tokenizer_dir=Path(os.environ['TOKENIZER_PATH'])
shape_sequence=[int(x) for x in a.shape_sequence.split(',') if x]
if shape_sequence:a.seq=max(shape_sequence)
model_config=json.loads((R/'configs'/(a.model+'.json')).read_text())
assert world%a.tp==0
assert all(model_config[k]%a.tp==0 for k in ('hidden_size','intermediate_size','num_attention_heads','num_key_value_heads'))
if a.global_batch%((world//a.tp)*a.micro_batch):raise ValueError('global batch must divide DP * micro batch')
if a.dynamic_check and (a.method!='coccl' or len(set(shape_sequence)) != 2 or a.warmup<4 or a.iterations!=10):
    p.error('Dynamic verification requires runtime, two sequence lengths, four warmups and ten measured steps')
if a.controlled and (a.method not in ('old','ncclz','coccl') or a.codec!='sdp4bit'):
    p.error('Controlled training requires the three SDP4Bit paths')
os.environ.pop('NCCL_ALGO',None)
os.environ.pop('NCCL_PROTO',None)
os.environ.pop('NCCL_NVLS_ENABLE',None)
os.environ.update(COCCL_STAGE_LIFETIME='1',COCCL_REUSE_PARENT_COMM='1',SHARED_CODEC_NO_REUSE='0' if a.method in ('coccl','old') else '1',BENCH_HIER_RS='1' if a.method=='old' else '0')
os.environ.pop('NCCL_COMPRESS_MEMPOOL_HOLDSIZE',None)
if a.method=='coccl':
 from runtime_config import codec_settings
 settings=codec_settings(a.codec,ablation=bool(a.variant))
 t=f'[runtime]\nmode = "normal"\ncompression_threshold_bytes = 0\n[compressor_plugins]\ncompressors = ["{a.codec}"]\nlibrary_path = "{R.parent}/build/plugins"\n'
 for op in ['all_gather','reduce_scatter','all_reduce']:
  for scope in ['default','intra','inter']:t+=f'\n[normal.{op}.{scope}]\ncompressor = "{a.codec}"\n[normal.{op}.{scope}.config]\n{settings}\n'
 reserve=int(os.environ.get('BENCH_POOL_RESERVE_BYTES','0'))
 if reserve:t+=f'\n[buffer]\nlegacy_block_bytes = {reserve}\n'
 t+=f'\n[pipeline]\ndepth = {a.depth}\n[autotune]\nenabled = {str(a.auto).lower()}\n';cfg=out/f'codec-{rank}.toml';cfg.write_text(t);os.environ.update(COCCL_ENABLE='1',COCCL_CONFIG_FILE=str(cfg))
elif a.method=='old' and a.codec=='sdp4bit':
 conf=out/f'legacy-{rank}';shutil.copytree(R.parent/'third_party_baselines/coccl_baseline/src/device/compress/configs',conf)
 for f in (conf/'sdp4bit').glob('*.config'):
  t=f.read_text()
  for key,value in [('groupCount','32'),('inGroupCount','32'),('outGroupCount','32'),('quantBits','4'),('inQuanBits','4'),('outQuanBits','4'),('hadamard','1'),('pipelineSize','1')]:t=re.sub(r'^'+key+r'\s*:.*$',key+': '+value,t,flags=re.M)
  f.write_text(t)
 os.environ.update(NCCL_ENABLE_COMPRESS='1',NCCL_COMPRESSORS='sdp4bit',NCCL_COMPRESSORS_LIB_PATH=str(R.parent/'build/coccl_baseline/obj/device/compress/libcompress'),NCCL_COMPRESSORS_CONFIG_PATH=str(conf),NCCL_COMPRESS_ENABLE_THRESHOLD='0',NCCL_PIPELINE_DEPTH='1',NCCL_ENABLE_REDUCESCATTER_COMPRESS='1',NCCL_REDUCESCATTER_COMPRESSORS='sdp4bit')

shared_codec=a.controlled
os.environ.update(NCCLZ_ENABLE='0',NCCLZ_FIXEDLEN_ENABLE='0',NCCLZ_HUFFMAN_ENABLE='0',NCCLZ_REA_TIME_ENABLE='0',UZIP_NCCL_ENABLE='0',UZIP_NCCL_CODEC_ENABLE='0')
if a.method=='ncclz' and not shared_codec:os.environ.update(NCCLZ_ENABLE='1',NCCLZ_FIXEDLEN_ENABLE='1',NCCLZ_HUFFMAN_ENABLE='1',NCCLZ_REA_TIME_ENABLE='1')
if a.method=='uccl':os.environ.update(UZIP_NCCL_ENABLE='1',UZIP_NCCL_CODEC_ENABLE='1')
if a.method in ('ncclz','zip','uccl') and not shared_codec:
 for key,value in [('NCCL_MIN_NCHANNELS','16'),('NCCL_MAX_NCHANNELS','16'),('NCCL_BUFFSIZE','8388608')]:os.environ.setdefault(key,value)
sys.path.insert(0,str(M));os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='1'
if a.variant:
    from ablation_control import configure_variant
    configure_variant(a.variant)
    if a.method!='coccl':p.error('Ablation requires the runtime backend')
import torch,torch.distributed as dist
torch.set_num_threads(1);torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
from bench_stats import RuntimeStats
from device_memory import DeviceMemory
measurement_mode=os.environ.get('SUITE_MEASURE_MODE','timing')
nvml_intervals={'memory1':[1],'dual_nvml':[1]}.get(measurement_mode)
memory=DeviceMemory(nvml_intervals,torch,downsample=measurement_mode=='dual_nvml',endpoints=os.environ.get('SUITE_QUICK_TEST')=='1') if nvml_intervals else None
runtime=RuntimeStats() if a.method=='coccl' else None
pool_control=None
ablation_checks={}
if a.variant:
    from ablation_control import PoolControl
    pool_control=PoolControl(runtime.lib,a.variant)
from common_backend import Backend
import coccl_group_backend as gb
import intro_policy
intro_policy.install(gb)
if pool_control:
    original_execute=gb.CocclBackend.execute
    def ablation_execute(self,x,y,dtype):
        pool_control.select(self.comm,{'dp':1,'ag':2,'tp':3}[self.role])
        if a.codec=='sdp4bit' and self.role not in ablation_checks:
            from sdp_training_check import check_backend
            ablation_checks[self.role]=check_backend(self,x.dtype,original_execute,torch,dist,original_all_reduce)
        return original_execute(self,x,y,dtype)
    gb.CocclBackend.execute=ablation_execute
if os.environ.get('SUITE_COMPUTE_ONLY')=='1':
    from compute_reference import install
    install(dist)
from ncclz_training_backend import QuantizedDP
from tp_native_backend import TPBackend
from megatron.core.distributed import param_and_grad_buffer as pg
from megatron.core.datasets import utils as dataset_utils
def verified_helpers():
    from megatron.core.datasets import helpers
    if not callable(helpers.build_sample_idx):raise RuntimeError('missing prebuilt dataset helper')
dataset_utils.compile_helpers=verified_helpers
backend=None;dp_backend=None;tp_backend=None;tp_control=None;tp_fallback_calls=0;rows=[];buckets={}
scope=Counter()
dynamic_group=None
budgets=None
historical_pool_max=None
sampled={}

class Combined:
    def __init__(self,works):self.works=works
    def wait(self):
        for w in self.works:w.wait()

def start(self,force_sync=False):
    global backend
    assert self.ddp_config.use_distributed_optimizer
    group=self.intra_distributed_optimizer_instance_group
    dp=dist.get_world_size(group);dp_rank=dist.get_rank(group)
    assert dp==world//a.tp
    if force_sync and self.param_gather_handle is not None:
        self.param_gather_handle.wait();self.param_gather_handle=None;return
    if not force_sync:assert self.param_gather_handle is None
    if backend is None:
        from megatron.core import parallel_state
        control=parallel_state.get_data_parallel_group_gloo()
        if a.method in ('old','coccl') and (a.codec=='dietgpu' or a.variant):backend=gb.Backend(a.method,a.codec,group,control,'ag')
        else:backend=Backend('raw' if a.method in ('old','coccl') or a.controlled else a.method,group,control)
    async_op=self.ddp_config.overlap_param_gather and not force_sync
    works=[]
    for idx,bucket in enumerate(self.buckets):
        if self.cached_param_buffer_shard_list[idx] is None:
            self.cached_param_buffer_shard_list[idx]=pg.shard_buffer(bucket.param_data,dp)
        x=self.cached_param_buffer_shard_list[idx][dp_rank]
        if x.dtype!=torch.bfloat16:
            raise RuntimeError('Distributed optimizer parameter buffers must be BF16')
        if a.controlled:
            scope["native DP AG",x.numel(),str(x.dtype)]+=1
        buckets[str(bucket.param_data.data_ptr())]=dict(elements=bucket.param_data.numel(),dtype=str(bucket.param_data.dtype),
           local_shard_elements=x.numel(),inplace=True)
        works.append(backend.submit(x,bucket.param_data))
    self.param_gather_handle=Combined(works) if async_op else None
    if not async_op:
        for w in works:w.wait()
    self.param_gather_dispatched=True

pg._ParamAndGradBucketGroup.start_param_sync=start
def start_grad(self):
    global dp_backend
    assert self.grad_reduce_handle is None
    assert self.ddp_config.use_distributed_optimizer and self.ddp_config.num_distributed_optimizer_instances==1
    if self.ddp_config.check_for_nan_in_grad or self.ddp_config.check_for_large_grads:
        self.check_grads(check_for_nan_or_inf=self.ddp_config.check_for_nan_in_grad,check_for_large=self.ddp_config.check_for_large_grads)
    group=self.intra_distributed_optimizer_instance_group
    if dp_backend is None:
        from megatron.core import parallel_state
        dp_backend=QuantizedDP(group,parallel_state.get_data_parallel_group_gloo()) if a.method=='ncclz' and not a.controlled else gb.Backend(a.method,a.codec,group,parallel_state.get_data_parallel_group_gloo(),'dp')
    works=[]
    for idx,bucket in enumerate(self.buckets):
        if bucket.grad_data.dtype!=torch.float32:
            raise RuntimeError('Distributed optimizer gradient buffers must be FP32')
        if a.controlled:
            scope["SDP4Bit DP RS",bucket.grad_data.numel(),str(bucket.grad_data.dtype)]+=1
        if bucket.gradient_scaling_factor!=1.:bucket.grad_data.mul_(bucket.gradient_scaling_factor)
        if self.cached_grad_buffer_shard_list[idx] is None:
            self.cached_grad_buffer_shard_list[idx]=pg.shard_buffer(bucket.grad_data,dist.get_world_size(group))
        y=self.cached_grad_buffer_shard_list[idx][dist.get_rank(group)]
        works.append(dp_backend.submit(bucket.grad_data,y,self.ddp_config.average_in_collective))
    self.grad_reduce_handle=Combined(works) if self.ddp_config.overlap_grad_reduce else None
    if not self.ddp_config.overlap_grad_reduce:
        for w in works:w.wait()
if a.method in ('old','coccl','ncclz'):pg._ParamAndGradBucketGroup.start_grad_sync=start_grad

original_all_reduce=dist.all_reduce
def tp_hook(tensor,op=dist.ReduceOp.SUM,group=None,async_op=False,**kwargs):
    global tp_backend,tp_fallback_calls
    if a.controlled:
        if tensor.is_cuda:
            scope["native framework AllReduce",tensor.numel(),str(tensor.dtype)]+=1
        return original_all_reduce(tensor,op=op,group=group,async_op=async_op,**kwargs)
    from megatron.core import parallel_state as ps
    target=ps.get_tensor_model_parallel_group()
    if group is not target or op!=dist.ReduceOp.SUM or target.size()==1 or tensor.numel()<4096:
        return original_all_reduce(tensor,op=op,group=group,async_op=async_op,**kwargs)
    intra_uzip=a.method=='uccl' and len({r//int(os.environ['LOCAL_WORLD_SIZE']) for r in dist.get_process_group_ranks(target)})==1
    if intra_uzip or tensor.dtype!=torch.bfloat16 or a.method in ('raw','ncclz') or (a.method in ('old','coccl') and a.codec=='sdp4bit' and not a.variant):
        tp_fallback_calls+=1
        return original_all_reduce(tensor,op=op,group=group,async_op=async_op,**kwargs)
    if tp_backend is None:
        tp_backend=TPBackend(a.method,target,tp_control) if a.method in ('zip','uccl') else gb.Backend(a.method,a.codec,target,tp_control,'tp')
    work=tp_backend.submit(tensor,tensor)
    if async_op:return work
    work.wait();return None

import megatron.training.training as training
original_step=training.train_step
def measured(*args,**kwargs):
    global tp_control,dynamic_group,budgets,historical_pool_max,sampled
    step=len(rows)
    if shape_sequence:
        from megatron.training import get_args
        get_args().seq_length=shape_sequence[step%len(shape_sequence)]
    if step==0 and a.tp>1:
        from megatron.core import parallel_state as ps
        target=ps.get_tensor_model_parallel_group()
        for start_rank in range(0,world,a.tp):
            members=list(range(start_rank,start_rank+a.tp));control=dist.new_group(members,backend='gloo')
            if rank in members:
                assert members==dist.get_process_group_ranks(target);tp_control=control
        dist.all_reduce=tp_hook
    if step==0 and a.dynamic_check:
        dynamic_group=dist.new_group(backend='gloo')
        os.environ.pop('COCCL_PAPER_WORKSPACE_BUDGET_BYTES',None)
    if step==2 and a.dynamic_check:
        snapshot=runtime.snapshot()
        bounds=torch.tensor([snapshot['max_workspace_bytes'],snapshot['pool_peak_bytes']],dtype=torch.int64)
        dist.all_reduce(bounds,op=dist.ReduceOp.MAX,group=dynamic_group)
        lower,historical_pool_max=map(int,bounds.tolist())
        if not 0<lower<historical_pool_max:
            raise RuntimeError('Warmup did not establish two distinct admissible workspace budgets')
        budgets=(historical_pool_max,lower)
    budget=budgets[step%2] if budgets else None
    if budget:os.environ['COCCL_PAPER_WORKSPACE_BUDGET_BYTES']=str(budget)
    torch.cuda.synchronize()
    if step==a.warmup:torch.cuda.reset_peak_memory_stats()
    if step==0 and memory:memory.start()
    if step==0 and runtime:
        runtime.reset_peak()
        runtime.begin_cold()
    before=runtime.snapshot() if runtime and a.dynamic_check else None
    t=time.perf_counter();value=original_step(*args,**kwargs);torch.cuda.synchronize()
    intro_policy.finish_step(gb);torch.cuda.synchronize();dt=time.perf_counter()-t
    if step+1==a.warmup+a.iterations and memory:sampled=memory.finish()
    cold=runtime.read_cold() if step==0 and runtime else None
    if int(value[1])!=0:raise RuntimeError('optimizer update skipped')
    free,total=torch.cuda.mem_get_info()
    losses={}
    for key,v in value[0].items():
        if torch.is_tensor(v):
            if not torch.isfinite(v).all():raise RuntimeError('nonfinite training loss')
            losses[key]=v.detach().cpu().tolist()
    row=dict(step=step,seq=(shape_sequence[step%len(shape_sequence)] if shape_sequence else a.seq),seconds=dt,phase='warmup' if step<a.warmup else 'measure',loss=losses,
       torch_peak_allocated=torch.cuda.max_memory_allocated(),torch_peak_reserved=torch.cuda.max_memory_reserved(),
       device_used_snapshot=total-free,torch_allocated_snapshot=torch.cuda.memory_allocated(),torch_reserved_snapshot=torch.cuda.memory_reserved(),
       non_torch_used_snapshot=total-free-torch.cuda.memory_reserved(),ag_calls=backend.calls if backend else 0)
    row['communication_contexts']=intro_policy.context_stats(gb)
    row['runtime_stats']=runtime.snapshot() if runtime else {}
    if cold:row['cold_start']=cold
    if a.dynamic_check:
        row['workspace_budget_bytes']=budget
        row['historical_pool_max_bytes']=historical_pool_max
        after=row['runtime_stats']
        for field in ('cuMemCreate_calls','ncclCommRegister_calls','ncclCommWindowRegister_calls'):
            row['new_'+field]=after[field]-before[field]

    rows.append(row)
    with (out/f'steps-rank-{rank:02}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print('PROGRESS '+json.dumps(dict(rank=rank,**row)),flush=True)
    if step+1==a.warmup+a.iterations:dist.all_reduce=original_all_reduce
    return value
training.train_step=measured
if shape_sequence:
    import megatron.training.utils as training_utils
    original_batch=training_utils.get_batch_on_this_tp_rank
    def shaped_batch(iterator):
        from megatron.training import get_args
        args=get_args();length=args.seq_length
        try:
            args.seq_length=max(shape_sequence)
            batch=original_batch(iterator)
        finally:args.seq_length=length
        for name,value in batch.items():
            if value is None:continue
            if name=='attention_mask':batch[name]=value[...,:length,:length].contiguous()
            elif value.ndim>=2:batch[name]=value[:,:length].contiguous()
        return batch
    training_utils.get_batch_on_this_tp_rank=shaped_batch


argv=['pretrain_gpt.py','--use-mcore-models','--transformer-impl','transformer_engine',
 '--num-layers',str(model_config['num_hidden_layers']),'--hidden-size',str(model_config['hidden_size']),
 '--ffn-hidden-size',str(model_config['intermediate_size']),'--num-attention-heads',str(model_config['num_attention_heads']),
 '--group-query-attention','--num-query-groups',str(model_config['num_key_value_heads']),'--kv-channels',str(model_config['head_dim']),
 '--seq-length',str(a.seq),'--max-position-embeddings','32768','--position-embedding-type','rope',
 '--rotary-base','1000000','--rotary-percent','1.0','--normalization','RMSNorm','--norm-epsilon',str(model_config['rms_norm_eps']),'--swiglu',
 '--qk-layernorm','--disable-bias-linear','--attention-dropout','0.0','--hidden-dropout','0.0',
 '--init-method-std','0.02','--vocab-size','151936','--padded-vocab-size','151936','--make-vocab-size-divisible-by','128',
 '--local-rank',os.environ['LOCAL_RANK'],
 '--micro-batch-size',str(a.micro_batch),'--global-batch-size',str(a.global_batch),
 '--train-iters',str(a.warmup+a.iterations),'--lr-decay-iters',str(max(2,a.warmup+a.iterations)),
 '--lr-warmup-iters','0','--lr','1e-5','--min-lr','1e-6','--lr-decay-style','cosine',
 '--clip-grad','1.0','--weight-decay','0.1','--adam-beta1','0.9','--adam-beta2','0.95',
 '--bf16','--calculate-per-token-loss','--tensor-model-parallel-size',str(a.tp),
 '--pipeline-model-parallel-size','1','--context-parallel-size','1','--use-distributed-optimizer',
 '--accumulate-allreduce-grads-in-fp32','--main-grads-dtype','fp32','--main-params-dtype','fp32',
 '--exp-avg-dtype','fp32','--exp-avg-sq-dtype','fp32',
 '--overlap-grad-reduce','--overlap-param-gather','--ddp-bucket-size',str(a.bucket_elements),
 '--data-path',os.environ.get('DATA_PATH',''),
 '--split','99,1,0','--tokenizer-type','HuggingFaceTokenizer',
 '--tokenizer-model',str(tokenizer_dir),
 '--data-cache-path',str(R/('cache/data-'+a.model)),'--num-workers','1','--no-create-attention-mask-in-dataloader',
 '--log-interval','1','--timing-log-level','1','--log-throughput','--eval-iters','0',
 '--eval-interval',str(a.warmup+a.iterations),'--ckpt-format','torch_dist',
 '--no-initialization',
 '--distributed-timeout-minutes','10','--seed','20261001']
if a.mock_data:
 i=argv.index('--data-path');del argv[i:i+2];argv.append('--mock-data')
if not model_config.get('tie_word_embeddings',False):argv+=['--untie-embeddings-and-output-weights']
if a.initialization=='random':argv.remove('--no-initialization')
if a.recompute=='selective':argv+=['--recompute-granularity','selective']
elif a.recompute=='full':argv+=['--recompute-granularity','full','--recompute-method','uniform','--recompute-num-layers','1']
import model_provider as provider
original_provider=provider.model_provider
def loaded_provider(*args,**kwargs):
    from megatron.training import get_args
    get_args().padded_vocab_size=model_config['vocab_size']
    model=original_provider(*args,**kwargs)
    if a.initialization=='pretrained':
        from hf_loader import load
        load(model,model_dir,out,rank,verify=a.verify_hf)
    else:
        import hashlib
        digest=hashlib.sha256()
        for name,param in model.named_parameters():
            digest.update(name.encode());digest.update(str(tuple(param.shape)).encode())
            sample=param.detach().reshape(-1)[:16].float().cpu().contiguous().numpy()
            digest.update(sample.tobytes())
        (out/f'initial-weights-{rank:02}.json').write_text(json.dumps(dict(initialization='random',seed=20261001,model=a.model,config=model_config,sampled_weights_sha256=digest.hexdigest(),scope='first16 elements per parameter, not full tensor hash')))
    return model
provider.model_provider=loaded_provider
(out/f'args-rank-{rank:02}.json').write_text(json.dumps(argv,indent=2))
sys.argv=argv
print('PROGRESS training_entry',flush=True)
runpy.run_path(str(M/'pretrain_gpt.py'),run_name='__main__')
if backend is None or backend.calls==0:raise RuntimeError('no custom parameter AllGather observed')
if len(rows)!=a.warmup+a.iterations:raise RuntimeError('incomplete training steps')
if a.variant:
    roles={ctx.role for ctx in gb.contexts if isinstance(ctx,gb.CocclBackend) and not isinstance(ctx,gb.ExternalBackend) and ctx.calls>0}
    if not {'dp','ag','tp'}<=roles:
        raise RuntimeError('Incomplete multi-domain ablation roles: '+str(sorted(roles)))
    if a.codec=='sdp4bit' and set(ablation_checks)!={'dp','ag','tp'}:
        raise RuntimeError('Incomplete SDP4Bit numerical checks')
if a.controlled and not any(kind=='SDP4Bit DP RS' for kind,_,_ in scope):
    raise RuntimeError('Controlled training did not execute its compressed DP ReduceScatter')
result=dict(compute_only=os.environ.get('SUITE_COMPUTE_ONLY')=='1',mock_data=a.mock_data,shape_sequence=shape_sequence,initialization=a.initialization,initialization_seed=20261001,model_variant=a.model,model_config=model_config,weights_source=str(model_dir) if a.initialization=='pretrained' else None,tokenizer_source=str(tokenizer_dir),native_flags={k:v for k,v in os.environ.items() if k.startswith(('NCCLZ_','UZIP_','COCCL_')) or k in ('NCCL_BUFFSIZE','NCCL_MIN_NCHANNELS','NCCL_MAX_NCHANNELS')},method=a.method,model=str(model_dir) if a.initialization=='pretrained' else 'random-Qwen3-'+a.model,rank=rank,world=world,seq=a.seq,micro_batch=a.micro_batch,
 global_batch=a.global_batch,warmup=a.warmup,iterations=a.iterations,steps=rows,
 buckets=list(buckets.values()),backend=backend.info(),gradient_path='FP32 native quantized/COCCL RS' if a.method in ('old','coccl','ncclz') else 'stock FP32 fallback',dp_backend=dp_backend.info() if dp_backend else None,tp_backend=tp_backend.info() if tp_backend else None,tp_fallback_calls=tp_fallback_calls,codec=a.codec if a.method in ('old','coccl') else 'native-specific',
 tp=a.tp,dp=world//a.tp,pp=1,scope='local-implementation capacity/performance scan; not author-artifact equivalence or convergence proof')
result['nvml']=sampled
result['ablation_checks']=ablation_checks
result['slicing']={'depth':a.depth,'auto':a.auto}
result['compression_scope']=('SDP4Bit FP32 DP RS and lossy BF16 AG/TP AR; short-run ablation only' if a.variant and a.codec=='sdp4bit' else 'matched SDP4Bit FP32 DP RS; native AG/TP' if a.controlled else 'backend-native supported operations; inspect per-role records')
result['nccl_policy']={key:os.environ.get(key) for key in ('NCCL_ALGO','NCCL_PROTO','NCCL_NVLS_ENABLE')}
result['scope_signature']=[list(key)+[count] for key,count in sorted(scope.items())]
(out/f'rank-{rank:02}.json').write_text(json.dumps(result,indent=2))
backend.close()
if pool_control:pool_control.clear()
if dp_backend:dp_backend.close()
if tp_backend:tp_backend.close()
if dist.is_initialized():dist.destroy_process_group()
