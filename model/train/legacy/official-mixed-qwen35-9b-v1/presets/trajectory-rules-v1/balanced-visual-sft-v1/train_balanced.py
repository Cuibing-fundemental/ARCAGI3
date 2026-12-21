"""Balanced next-action imitation with symmetric within-level board contrasts."""
import math
import random
import time
from balanced_data import ROOT, PRESET, digest, native_code, read, records, write
from train_pairs import loss_for_response
from policy import load, torch
from two_stage import ACT_SYSTEM, RULE_SYSTEM, actor_text, chat
from torch.nn import functional as F

def board_gap(tok,model,note,row,prefix,other,repeat):
    context=chat(tok,ACT_SYSTEM,actor_text(note,row["controlled"]))+prefix
    assert len(context)<6144
    ids=torch.tensor([context],device="cuda")
    logits=model(ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
    return logits[other]-logits[repeat]

def contrast(tok,model,note,group):
    choices=[tok.encode(native_code(group[k]["action"]),add_special_tokens=False)+[tok.eos_token_id]
             for k in ("switch","repeat")]
    i=next(i for i,(b,a) in enumerate(zip(*choices)) if b!=a)
    pref=choices[0][:i]
    b,a=choices[0][i],choices[1][i]
    pos,neg=[board_gap(tok,model,note,group[k],pref,b,a) for k in ("switch","repeat")]
    # Compare B vs A on each board and require that changing the board changes their relative preference.
    return 0.5*(F.softplus(-pos)+F.softplus(neg)) + 0.5*F.softplus(1-(pos-neg))

def train():
    start=time.monotonic()
    assert torch.cuda.device_count()==1 and "5090" in torch.cuda.get_device_name(0)
    groups=read(ROOT/"matched.json")
    info=read(ROOT/"data-info.json")
    assert info["data_sha"]==digest(ROOT/"matched.json") and len(groups)==info["switch"]==info["repeat"]
    notes={r["key"]:r for r in records(PRESET/"data/rule_targets.jsonl")}
    units=[(k,None) for k in info["train_levels"]]+[(g["key"],g) for g in groups]
    random.Random(1209).shuffle(units)
    batches=[]
    batch=[]
    weight=0
    for k,g in units:
        n=1 if g is None else 2
        if weight+n>8:
            batches.append((batch,weight))
            batch=[];weight=0
        batch.append((k,g));weight+=n
    if batch:batches.append((batch,weight))
    tok,model=load("new")
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
    logs=[]
    for i,(batch,total) in enumerate(batches,1):
        opt.zero_grad()
        value=0.
        for k,g in batch:
            note=notes[k]["rule"]
            if g is None:
                loss=loss_for_response(tok,model,RULE_SYSTEM,notes[k]["probe"]["evidence"],note)/total
                loss.backward();value+=float(loss.detach())
                continue
            for side in ("switch","repeat"):
                r=g[side]
                loss=loss_for_response(tok,model,ACT_SYSTEM,actor_text(note,r["obs"]),native_code(r["action"]))/total
                loss.backward();value+=float(loss.detach())
            loss=contrast(tok,model,note,g)/total
            loss.backward();value+=float(loss.detach())
        norm=float(torch.nn.utils.clip_grad_norm_(params,1.0))
        assert math.isfinite(value) and math.isfinite(norm)
        opt.step()
        logs.append(dict(update=i,examples=total,loss=value,grad_norm=norm))
        if i==1 or i%20==0:print("Updated",i,"of",len(batches),flush=True)
    adapter=ROOT/"sft_balanced_adapter"
    model.save_pretrained(adapter)
    torch.cuda.synchronize()
    write(ROOT/"training.json",dict(seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
          device=torch.cuda.get_device_name(0),groups=len(groups),rules=len(info["train_levels"]),updates=logs,
          trainable=sum(p.numel() for p in params),adapter_sha=digest(adapter/"adapter_model.safetensors")))
    print("Training complete",flush=True)

if __name__=="__main__":train()

