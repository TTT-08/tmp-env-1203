import os
"""PP1 Qwen3 HF-to-MCore mapper with TP1/2/4 slicing and forward validation."""
import json,re
from pathlib import Path
import torch
from safetensors import safe_open

def load(model, folder, output, rank, verify=True):
    folder=Path(folder);cfg=json.loads((folder/'config.json').read_text())
    index=folder/'model.safetensors.index.json'
    if index.exists():files=json.loads(index.read_text())['weight_map']
    else:
        with safe_open(str(folder/'model.safetensors'),framework='pt',device='cpu') as f:
            files={k:'model.safetensors' for k in f.keys()}
    def get(k):
        with safe_open(str(folder/files[k]),framework='pt',device='cpu') as f:return f.get_tensor(k)
    from megatron.core import parallel_state as ps
    tp=ps.get_tensor_model_parallel_world_size();tr=ps.get_tensor_model_parallel_rank()
    mapped=[];params=dict(model.named_parameters());groups=cfg['num_key_value_heads']
    dim=cfg['head_dim'];qpg=cfg['num_attention_heads']//groups;hidden=cfg['hidden_size']
    with torch.no_grad():
        for name,p in params.items():
            if name=='embedding.word_embeddings.weight':value=get('model.embed_tokens.weight')
            elif name=='decoder.final_layernorm.weight':value=get('model.norm.weight')
            elif name=='output_layer.weight':value=get('model.embed_tokens.weight' if cfg.get('tie_word_embeddings') else 'lm_head.weight')
            else:
                match=re.fullmatch(r'decoder.layers.(\d+).(.*)',name)
                if not match:raise ValueError('unmapped parameter '+name)
                i,part=match.groups();prefix='model.layers.'+i+'.'
                keys={'self_attention.linear_qkv.layer_norm_weight':'input_layernorm.weight',
                      'input_layernorm.weight':'input_layernorm.weight',
                      'self_attention.linear_proj.weight':'self_attn.o_proj.weight',
                      'self_attention.q_layernorm.weight':'self_attn.q_norm.weight',
                      'self_attention.k_layernorm.weight':'self_attn.k_norm.weight',
                      'mlp.linear_fc1.layer_norm_weight':'post_attention_layernorm.weight',
                      'pre_mlp_layernorm.weight':'post_attention_layernorm.weight',
                      'mlp.linear_fc2.weight':'mlp.down_proj.weight'}
                if part in keys:value=get(prefix+keys[part])
                elif part=='self_attention.linear_qkv.weight':
                    q=get(prefix+'self_attn.q_proj.weight').reshape(groups,qpg*dim,hidden)
                    k=get(prefix+'self_attn.k_proj.weight').reshape(groups,dim,hidden)
                    v=get(prefix+'self_attn.v_proj.weight').reshape(groups,dim,hidden)
                    value=torch.cat((q,k,v),dim=1).reshape(-1,hidden)
                    del q,k,v
                elif part=='mlp.linear_fc1.weight':
                    value=torch.cat((get(prefix+'mlp.gate_proj.weight'),get(prefix+'mlp.up_proj.weight')),dim=0)
                else:raise ValueError('unmapped layer parameter '+name)
            if tp>1 and p.shape!=value.shape:
                if name in ('embedding.word_embeddings.weight','output_layer.weight') or name.endswith('self_attention.linear_qkv.weight'):
                    value=value.chunk(tp,dim=0)[tr].contiguous()
                elif name.endswith('mlp.linear_fc1.weight'):
                    gate,up=value.chunk(2,dim=0);value=torch.cat((gate.chunk(tp,dim=0)[tr],up.chunk(tp,dim=0)[tr]),dim=0)
                elif name.endswith('self_attention.linear_proj.weight') or name.endswith('mlp.linear_fc2.weight'):
                    value=value.chunk(tp,dim=1)[tr].contiguous()
                else:raise ValueError('unhandled TP parameter '+name)
            if p.shape!=value.shape:raise ValueError(f'{name}: {tuple(p.shape)} != {tuple(value.shape)}')
            p.copy_(value);mapped.append(dict(name=name,shape=list(p.shape)));del value
    result=dict(mapped_parameters=mapped,source=str(folder),config=cfg,alignment=None)
    if verify:
        from transformers import AutoModelForCausalLM
        was_training=model.training;model.eval()
        device=torch.cuda.current_device()
        tokens=(torch.arange(17,device=device).view(1,-1)+1000).long()
        positions=torch.arange(16,device=device).view(1,-1)
        with torch.inference_mode():
            loss=model(tokens[:,:-1].contiguous(),positions,None,labels=tokens[:,1:].contiguous()).float().mean().item()
        hf=AutoModelForCausalLM.from_pretrained(str(folder),local_files_only=True,torch_dtype=torch.bfloat16,
             attn_implementation='sdpa',low_cpu_mem_usage=True).to(device).eval()
        with torch.inference_mode():
            logits=hf(input_ids=tokens[:,:-1],use_cache=False).logits
            reference=torch.nn.functional.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),tokens[:,1:].reshape(-1)).item()
        del hf,logits;torch.cuda.empty_cache();model.train(was_training)
        result['alignment']=dict(mcore_loss=loss,hf_loss=reference,absolute_error=abs(loss-reference),limit=0.02)
        if not abs(loss-reference)<=.02:raise RuntimeError('HF/MCore forward alignment failed: '+repr(result['alignment']))
    Path(output,f'weight-mapping-rank-{rank:02}.json').write_text(json.dumps(result,indent=2))
    print('PROGRESS weight_mapping '+json.dumps(dict(rank=rank,parameters=len(mapped),alignment=result['alignment'])),flush=True)


