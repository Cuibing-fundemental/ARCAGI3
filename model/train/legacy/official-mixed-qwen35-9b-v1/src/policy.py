if __name__=='__main__':
    from preset_entry import dispatch
    dispatch(__file__)

import time
import torch
from peft import LoraConfig,PeftModel,get_peft_model
from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration,GenerationConfig
from mixed_env import *

MODEL=ROOT/'models/modelscope/Qwen3.5-9B'
ADAPTER=dict(r=16,lora_alpha=32,lora_dropout=0.,bias='none',task_type='CAUSAL_LM',
    target_modules=r'model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|out_proj))')
def load(stage):
    torch.manual_seed(1209)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,device_map={'':'cuda:0'},dtype=torch.bfloat16,
                                                         attn_implementation='sdpa',local_files_only=True)
    if stage=='new':model=get_peft_model(model,LoraConfig(**ADAPTER))
    elif stage!='base':
        model=PeftModel.from_pretrained(model,RUN/'results'/f'{stage}_adapter',is_trainable=stage=='sft_train') if stage!='sft_train' else PeftModel.from_pretrained(model,RUN/'results/sft_adapter',is_trainable=True)
    model.eval()
    return tokenizer,model

def prompt(tok,text):
    p=tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':text}],
                               tokenize=True,return_dict=False,enable_thinking=False,add_generation_prompt=True)
    assert len(p)+128<=6144,len(p)
    return p

@torch.inference_mode()
def rollout(tok,model,episodes,sample=False,turns=12):
    for step in range(turns):
        active=[e for e in episodes if e.state=='NOT_FINISHED']
        if not active:break
        pre=[prompt(tok,e.observation()) for e in active]
        width=max(map(len,pre));ids=[[tok.pad_token_id]*(width-len(p))+p for p in pre]
        mask=[[0]*(width-len(p))+[1]*len(p) for p in pre]
        config=GenerationConfig(do_sample=sample,top_k=0 if sample else 50,temperature=1.,top_p=1.,
                max_new_tokens=128,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,use_cache=True,
                return_dict_in_generate=True,output_scores=sample)
        res=model.generate(input_ids=torch.tensor(ids,device='cuda'),attention_mask=torch.tensor(mask,device='cuda'),generation_config=config)
        generated=res.sequences[:,width:]
        if sample:
            lp=torch.stack([s.float().log_softmax(-1).gather(1,generated[:,i:i+1]).squeeze(1)
                            for i,s in enumerate(res.scores)],dim=1).cpu().tolist()
        for j,(ep,p,out) in enumerate(zip(active,pre,generated.tolist(),strict=True)):
            if tok.eos_token_id in out:out=out[:out.index(tok.eos_token_id)+1]
            code=tok.decode(out,skip_special_tokens=True);off=len(ep.actions);initial=hx(ep.grid)
            feedback=ep.tool(code)
            record=dict(code=code,actions=ep.actions[off:],feedback=feedback,before=initial,after=hx(ep.grid),tokens=len(out))
            if sample:record.update(context=p,generated=out,old_logp=lp[j][:len(out)])
            ep.turns.append(record)
        del res,generated
    return [e.record() for e in episodes]

def evaluated(tok,model,label):
    name=f'results/{label}_test.jsonl'
    keys=list(read_json(RUN/'data/coverage.json')['test_ids']);random.Random(12091).shuffle(keys)
    seen={r['key'] for r in rows(name)} if (RUN/name).exists() else set()
    keys=[k for k in keys if k not in seen]
    import gc
    batch=int(os.environ.get('EVAL_BATCH','12'))
    i=0
    while i<len(keys):
        group=keys[i:i+batch]
        envs=[Play(k,*start_test(k)) for k in group]
        try:
            outcomes=rollout(tok,model,envs)
        except torch.OutOfMemoryError:
            if batch<=1:raise
            outcomes=None
        if outcomes is None:
            del envs
            gc.collect();torch.cuda.empty_cache()
            batch=max(1,batch//2)
            print('Reduced evaluation batch',label,batch,flush=True)
            continue
        for row in outcomes:append(name,row)
        append(f'results/{label}_eval_batches.jsonl',dict(batch=len(group),keys=group))
        i+=len(group)
        print('Evaluated',label,len(seen)+i,flush=True)
def stats(label,start):
    torch.cuda.synchronize()
    save(f'results/{label}_resources.json',dict(seconds=time.time()-start,allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                                              reserved_mib=torch.cuda.max_memory_reserved()/2**20))
if __name__=='__main__':
    label=sys.argv[1];t=time.time()
    tok,model=load(label)
    evaluated(tok,model,label)
    stats(label+'_test',t)
