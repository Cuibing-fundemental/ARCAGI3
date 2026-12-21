import contextlib
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import sys
sys.path.insert(0,str(Path(os.environ["ROOT"])/"kernel"))

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer, GenerationConfig

from game_env import ROOT, Episode, SYSTEM, read_json

OUT=ROOT/"results"
MODEL=ROOT/"models/modelscope/Qwen3.5-4B"
CONFIG=dict(seed=1209, lora_rank=16, lora_alpha=32, lora_dropout=0, sft_epochs=2,
            sft_lr=1e-4, sft_accumulation=4, grpo_lr=1e-5, group_size=4, groups_per_update=2,
            clip_epsilon=0.2, kl_beta=0, temperature=1.0, response_limit=128,
            context_limit=4096, turn_limit=12, eval_batch=4, device="cuda:0",dtype="bfloat16")

def write(name, value):
    dest=OUT/name
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=True))
    tmp.replace(dest)

def append(name,value):
    with (OUT/name).open("a") as fout:
        fout.write(json.dumps(value,separators=(",",":"))+"\n")

@contextlib.contextmanager
def phase(name):
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.time()
    print("Starting",name,flush=True)
    yield
    torch.cuda.synchronize()
    end=time.time()
    record=dict(phase=name,start=start,end=end,seconds=end-start,
                allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    append("phases.jsonl",record)
    print("Finished",name,record,flush=True)

def prompt(observation):
    ids=tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":observation}],
                                tokenize=True,return_dict=False,enable_thinking=False,add_generation_prompt=True)
    if len(ids)+CONFIG["response_limit"]>CONFIG["context_limit"]:
        raise ValueError(f"Observation exceeds context limit: {len(ids)}")
    return ids

def logprobs(prefix,generated):
    ids=torch.tensor([prefix+generated],device="cuda")
    logits=model(ids,use_cache=False,logits_to_keep=len(generated)+1).logits[0,:-1].float()
    target=ids[0,-len(generated):]
    return torch.log_softmax(logits,-1).gather(-1,target[:,None]).squeeze(-1)

def train_sft():
    rows=[json.loads(s) for s in (ROOT/"data/sft.jsonl").read_text().splitlines()]
    samples=[(prompt(r["observation"]),tok.encode(r["code"],add_special_tokens=False)+[tok.eos_token_id]) for r in rows]
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=CONFIG["sft_lr"],weight_decay=0)
    model.train()
    for epoch in range(CONFIG["sft_epochs"]):
        random.shuffle(samples)
        total=0
        for start in range(0,len(samples),CONFIG["sft_accumulation"]):
            chunk=samples[start:start+CONFIG["sft_accumulation"]]
            optimizer.zero_grad()
            for prefix,output in chunk:
                loss=-logprobs(prefix,output).mean()
                total+=loss.item()
                (loss/len(chunk)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        append("sft_epochs.jsonl",dict(epoch=epoch+1,mean_loss=total/len(samples),examples=len(samples)))
    model.save_pretrained(OUT/"sft_adapter")
    model.eval()

@torch.inference_mode()
def rollout(keys,sample=False):
    envs=[Episode(key) for key in keys]
    for _ in range(CONFIG["turn_limit"]):
        active=[e for e in envs if e.state=="NOT_FINISHED"]
        if not active: break
        prefixes=[prompt(e.observation()) for e in active]
        width=max(map(len,prefixes))
        pads=[[tok.pad_token_id]*(width-len(p))+p for p in prefixes]
        mask=[[0]*(width-len(p))+[1]*len(p) for p in prefixes]
        config=GenerationConfig(do_sample=sample,top_k=0 if sample else 50,temperature=1.,top_p=1.,
                                max_new_tokens=CONFIG["response_limit"],eos_token_id=tok.eos_token_id,
                                pad_token_id=tok.pad_token_id,use_cache=True,return_dict_in_generate=True,
                                output_scores=sample)
        result=model.generate(input_ids=torch.tensor(pads,device="cuda"),attention_mask=torch.tensor(mask,device="cuda"),
                              generation_config=config)
        responses=result.sequences[:,width:]
        if sample:
            lp=torch.stack([torch.log_softmax(s.float(),-1).gather(1,responses[:,i:i+1]).squeeze(1)
                            for i,s in enumerate(result.scores)],dim=1).cpu().tolist()
        for i,(ep,prefix,out) in enumerate(zip(active,prefixes,responses.tolist(),strict=True)):
            if tok.eos_token_id in out: out=out[:out.index(tok.eos_token_id)+1]
            code=tok.decode(out,skip_special_tokens=True)
            feedback=ep.tool(code)
            ep.turns.append(dict(context=prefix,generated=out,old_logp=lp[i][:len(out)] if sample else None,
                                 code=code,feedback=feedback))
        del result,responses
    return [ep.record() for ep in envs]

def evaluate(name):
    all_rows=[]
    for i in range(0,len(split["test"]),CONFIG["eval_batch"]):
        rows=rollout(split["test"][i:i+CONFIG["eval_batch"]])
        for row in rows: append(name+".jsonl",row)
        all_rows.extend(rows)
    print("Greedy holdout",name,sum(r["reward"] for r in all_rows),len(all_rows),flush=True)

def adapter_digest():
    h=hashlib.sha256()
    for name,p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()

def train_grpo():
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=CONFIG["grpo_lr"],weight_decay=0.)
    groups=split["groups"]
    step=0
    for start in range(0,len(groups),CONFIG["groups_per_update"]):
        # Freeze policy while sampling both groups in this batch.
        model.eval()
        samples=[]
        rewards_by_group=[]
        before=adapter_digest()
        for gi,key in enumerate(groups[start:start+CONFIG["groups_per_update"]],start=start):
            rows=rollout([key]*CONFIG["group_size"],sample=True)
            rewards=[r["reward"] for r in rows]
            rewards_by_group.append(rewards)
            mean=sum(rewards)/len(rows)
            sd=math.sqrt(sum((r-mean)**2 for r in rewards)/len(rows))
            for j,row in enumerate(rows):
                row.update(group=gi,index=j,policy_step=step,advantage=(row["reward"]-mean)/(sd+1e-6))
                append("grpo_rollouts.jsonl",row)
                samples.append(row)
        optimizer.zero_grad()
        model.train()
        nonzero=[r for r in samples if r["advantage"]!=0]
        ratios=[]
        for row in nonzero:
            n=sum(len(t["generated"]) for t in row["turns"])
            advantage=row["advantage"]
            for t in row["turns"]:
                logp=logprobs(t["context"],t["generated"])
                old=torch.tensor(t["old_logp"],device="cuda",dtype=torch.float32)
                ratio=(logp-old).exp()
                ratios.append(ratio.detach().mean().item())
                clipped=ratio.clamp(1-CONFIG["clip_epsilon"],1+CONFIG["clip_epsilon"])
                loss=-torch.minimum(advantage*ratio,advantage*clipped).sum()/(n*len(samples))
                loss.backward()
        grad=0.
        if nonzero:
            grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
            assert math.isfinite(grad) and grad>0
            optimizer.step()
            step+=1
        after=adapter_digest()
        assert (after!=before)==bool(nonzero)
        model.eval()
        record=dict(groups=[start,start+1],rewards=rewards_by_group,step=step,gradient_norm=grad,
                    nonzero=len(nonzero),mean_ratio=sum(ratios)/len(ratios) if ratios else None,
                    adapter_before=before,adapter_after=after)
        append("grpo_updates.jsonl",record)
        print("GRPO batch",start,rewards_by_group,"updates",step,flush=True)
    model.save_pretrained(OUT/"grpo_adapter")

if __name__=="__main__":
    if any((OUT/name).exists() for name in ["completed.json","phases.jsonl","grpo_rollouts.jsonl"]):
        raise FileExistsError("Existing run output; inspect it before starting a new run")
    t0=time.time()
    torch.manual_seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])
    write("config.json",CONFIG)
    split=read_json(ROOT/"data/split.json")
    with phase("model_load"):
        tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        model=Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
            device_map={"":"cuda:0"},attn_implementation="sdpa",local_files_only=True)
        model=get_peft_model(model,LoraConfig(r=CONFIG["lora_rank"],lora_alpha=CONFIG["lora_alpha"],lora_dropout=0.,
            target_modules=r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|out_proj))",task_type="CAUSAL_LM",bias="none"))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        model.eval()
        write("adapter_parameters.json",[n for n,p in sorted(model.named_parameters()) if p.requires_grad])
        write("hardware.json",dict(model_id="Qwen/Qwen3.5-4B",source="ModelScope",name=torch.cuda.get_device_name(),torch=torch.__version__,
              cuda=torch.version.cuda,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
              all_params=sum(p.numel() for p in model.parameters()),pid=os.getpid(),visible=os.environ["CUDA_VISIBLE_DEVICES"]))
    with phase("base_eval"): evaluate("base_eval")
    with phase("sft"): train_sft()
    with phase("sft_eval"): evaluate("sft_eval")
    torch.manual_seed(CONFIG["seed"]+1)
    with phase("grpo"): train_grpo()
    with phase("grpo_eval"): evaluate("grpo_eval")
    write("completed.json",dict(start=t0,end=time.time(),final_adapter_sha256=adapter_digest()))
    print("Completed experiment",flush=True)
