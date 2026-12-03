import os,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def codec_settings(codec, ablation=None):
    """Shared codec source for both microbenchmarks and training."""
    settings=(ROOT/'configs/codecs'/f'{codec}.toml').read_text()
    if ablation is None:ablation=os.environ.get('BENCH_FIG9')=='1'
    if ablation and codec=='sdp4bit':
        settings=settings.replace('hadamard = true','hadamard = false')
    return settings

def configure(output,codec='sdp4bit',depth=1,auto=False,method='runtime'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rank=os.environ.get('RANK','0')
    os.environ.setdefault('BENCH_POOL_BACKEND','vmm');os.environ.setdefault('NCCL_CUMEM_ENABLE','1')
    os.environ.setdefault('COCCL_STAGE_LIFETIME','1');os.environ.setdefault('COCCL_REUSE_PARENT_COMM','1')
    os.environ.setdefault('COCCL_STREAM_ORDERED_COALESCE','1')
    settings=codec_settings(codec)
    cfg='[runtime]\nmode="normal"\ncompression_threshold_bytes=0\n[compressor_plugins]\ncompressors=["'+codec+'"]\nlibrary_path="'+str(ROOT/'build/plugins')+'"\n'
    for op in ['all_reduce','reduce_scatter','all_gather','all_to_all']:
        for scope in ['default','intra','inter']:cfg+=f'\n[normal.{op}.{scope}]\ncompressor="{codec}"\n[normal.{op}.{scope}.config]\n'+settings+'\n'
    cfg+=f'\n[pipeline]\ndepth={depth}\n[autotune]\nenabled={str(auto).lower()}\n'
    path=output/f'codec-{rank}.toml';path.write_text(cfg);os.environ['COCCL_CONFIG_FILE']=str(path);os.environ['COCCL_ENABLE']='1'
    if method=='old':
        import shutil
        folder=output/f'legacy-{rank}'
        shutil.copytree(ROOT/'third_party_baselines/coccl_baseline/src/device/compress/configs',folder,dirs_exist_ok=True)
        if codec=='sdp4bit':
            for f in (folder/'sdp4bit').glob('*.config'):
                text=f.read_text()
                for key,value in [('groupCount','32'),('inGroupCount','32'),('outGroupCount','32'),('quantBits','4'),('inQuanBits','4'),('outQuanBits','4'),('hadamard','1'),('pipelineSize','1')]:text=re.sub(r'^'+key+r'\s*:.*$',key+': '+value,text,flags=re.M)
                f.write_text(text)
        legacy='cuzfp' if codec=='zfp' else codec
        os.environ.update(NCCL_ENABLE_COMPRESS='1',NCCL_COMPRESSORS=legacy,NCCL_COMPRESSORS_LIB_PATH=str(ROOT/'build/coccl_baseline/obj/device/compress/libcompress'),NCCL_COMPRESSORS_CONFIG_PATH=str(folder),NCCL_COMPRESS_ENABLE_THRESHOLD='0',NCCL_PIPELINE_DEPTH=str(depth),NCCL_ENABLE_REDUCESCATTER_COMPRESS='1',NCCL_REDUCESCATTER_COMPRESSORS=legacy)
    return settings
