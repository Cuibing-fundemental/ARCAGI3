"""Matched suffix SFT, optionally adding verified full teacher continuations."""
import argparse
import hashlib
import math
import random
import shutil
import time

from common9 import (OUT, DS, HOME, LEVELS, HASHES, SUFFIX, SEED, keys, check, sha, save, read_json,
                     initial, student, provenance, write_once)
from evaluate9 import evaluate
from reach4_metric import score
from reach4_history import LETTERS
from network import info
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import get_cosine_schedule_with_warmup

BATCH = 20
LR = 2.5e-5
EPOCHS = 2
TOKEN_CAP = 1728
SUFFIX_SHA = "cd5a1c6a86d067547bba1af6b17c2be375d1a151c3e6f991bd9cf5111ac80467"

def demonstration(p, row, teacher):
    tok = p.tok
    assert hashlib.sha256(row["text"].encode()).hexdigest() == teacher["prompt_sha"]
    assert teacher["answer"] in row["target"] and len(teacher["answer"])==1
    assert teacher["reasoning"].strip() and "<|" not in teacher["reasoning"]
    prompt = tok.apply_chat_template([dict(role="user",content=row["text"])],
        tokenize=False, enable_thinking=True, add_generation_prompt=True)
    assert prompt.endswith("<think>\n")
    encode = lambda s: tok.encode(s,add_special_tokens=False)
    x = encode(prompt)
    reasoning = encode(teacher["reasoning"]+"\n")
    closure = encode("</think>\n\n")
    answer = encode(teacher["answer"])
    assert len(answer)==1 and len(closure)==2 and len(reasoning)>1
    # Explicit boundaries match generation with a constrained final action.
    ids = x + reasoning + closure + answer + [tok.convert_tokens_to_ids("<|im_end|>")]
    assert len(ids) < 4096 and tok.decode(ids).endswith("</think>\n\n"+teacher["answer"]+"<|im_end|>")
    return ids, len(x), len(reasoning)

def examples(p,pairs):
    assert sha(OUT/"suffix.json")==SUFFIX_SHA
    rows=read_json(OUT/"suffix.json")
    assert len(rows)==2303
    data=[]
    seen=set()
    for r in rows:
        k=r["k"]
        m=len(LEVELS[r["key"]]["path"])
        ident=r["key"],r["t"]
        assert LEVELS[r["key"]]["split"]=="train" and k==m-r["t"] and 0<k<=SUFFIX
        assert ident not in seen
        seen.add(ident)
        if r["rule_target"]:
            data.append((p.encode(r["rule_prompt"],r["rule_choices"]),r["rule_target"],.5,[0.]*26,None))
        cost=[0.]*26
        for letter,v in zip(r["choices"],r["penalty"],strict=True):
            cost[LETTERS.index(letter)]=v
        gain=(score(m,k)-score(m,k-1))/10
        w=1.+min(gain,2.)+int(k<=5)+int(k==1)+.5*int(r["switch"])
        thought=demonstration(p,r,pairs[ident]) if ident in pairs else None
        data.append((p.encode(r["text"],r["choices"]),r["target"],w,cost,thought))
    assert pairs.keys()<=seen
    return data

def micro(rows,length):
    pending=[]
    for row in sorted(rows,key=length,reverse=True):
        if pending and (len(pending)>=5 or (len(pending)+1)*length(pending[0])>TOKEN_CAP):
            yield pending
            pending=[]
        pending.append(row)
    if pending:yield pending

def direct_loss(p,batch):
    x,target,w,cost,_=zip(*batch)
    logits=p.logits(x)-torch.tensor(cost,device="cuda")
    valid=torch.tensor([[c in a for c in LETTERS] for a in target],dtype=torch.bool,device="cuda")
    nll=logits.logsumexp(-1)-logits.masked_fill(~valid,-1e8).logsumexp(-1)
    return (nll*torch.tensor(w,device="cuda")).sum()

def teacher_loss(p,batch):
    width=max(len(row[4][0]) for row in batch)
    ids=[]
    pos=[]
    targets=[]
    weights=[]
    for i,(_,_,w,_,(tokens,prefix,n)) in enumerate(batch):
        ids.append(tokens+[p.tok.pad_token_id]*(width-len(tokens)))
        pos.extend(range(i*width+prefix-1,i*width+len(tokens)-1))
        targets.extend(tokens[prefix:])
        # Total weight of the reasoning is independent of its length.
        weights.extend([.70*w/n]*n+[.06*w,.02*w,.20*w,.02*w])
    assert len(pos)==len(targets)==len(weights)
    h=p.net.model(input_ids=torch.tensor(ids,device="cuda"),use_cache=False).last_hidden_state
    selected=h.flatten(0,1)[torch.tensor(pos,device="cuda")]
    y=torch.tensor(targets,device="cuda")
    factors=torch.tensor(weights,device="cuda",dtype=torch.float32)
    def loss_chunk(hidden,labels,mask):
        logits=F.linear(hidden,p.net.lm_head.weight)
        return (F.cross_entropy(logits.float(),labels,reduction="none")*mask).sum()
    return sum(checkpoint(loss_chunk,s,t,w,use_reentrant=False) for s,t,w in
               zip(selected.split(128),y.split(128),factors.split(128),strict=True))

def schedule(data):
    order=sorted(range(len(data)),key=lambda j:len(data[j][0][0]))
    rng=random.Random(SEED)
    for epoch in range(EPOCHS):
        bins=[order[i:i+80] for i in range(0,len(order),80)]
        for b in bins:rng.shuffle(b)
        groups=[b[i:i+BATCH] for b in bins for i in range(0,len(b),BATCH)]
        rng.shuffle(groups)
        assert sorted(sum(groups,[]))==list(range(len(data)))
        yield groups

def train(args):
    check()
    source=initial()
    label=args.arm
    out=OUT/"train"/label
    pairs={}
    if label=="cot":
        verified=read_json(OUT/"verified.json")
        pairs={(r["key"],r["t"]):r for r in verified}
        summary=read_json(OUT/"teacher_summary.json")
        assert len(pairs)==len(verified)==summary["accepted"] and summary["total"]==2303
        assert summary["model"]=="deepseek-v4.1-flash"
    p=student(source,True)
    data=examples(p,pairs)
    plan=list(schedule(data))
    n=sum(map(len,plan))
    assert all(not v.requires_grad for v in p.net.lm_head.parameters())
    assert all("lora_" in k for k,v in p.model.named_parameters() if v.requires_grad)
    thought_sizes=[len(r[4][0]) for r in data if r[4]]
    print("Training rows",len(data),"reasoning rows",len(thought_sizes),"longest",max(thought_sizes,default=0),flush=True)
    meta=dict(model="Qwen3.5-9B",source=sha(source/"adapter_model.safetensors"),lr=LR,epochs=EPOCHS,
              arm=label,seed=SEED,steps=n,batch=BATCH,cap=TOKEN_CAP,rows=len(data),manifest=HASHES,
              plan=hashlib.sha256(str(plan).encode()).hexdigest(),suffix=sha(OUT/"suffix.json"),
              teacher=sha(OUT/"verified.json") if pairs else None,reasoning_examples=len(pairs),
              reasoning_tokens=sum(r[4][2] for r in data if r[4]),train=keys("train"),dev=keys("dev"),
              selection="max dev adaptive mean, wins, full, earliest",runtime=info(),
              scripts=provenance()|{"train9.py":sha(__file__),"prepare9.py":sha(HOME/"prepare9.py")})
    write_once(out/"protocol.json",meta)
    opt=torch.optim.AdamW(p.params,lr=LR,weight_decay=.01,fused=True)
    sched=get_cosine_schedule_with_warmup(opt,max(1,int(.07*n)),n)
    log=[]
    candidates=[]
    step=0
    start=time.monotonic()
    for epoch,groups in enumerate(plan,1):
        folder=out/f"epoch{epoch}"
        p.model.train()
        for ids in groups:
            step+=1
            work=[data[j] for j in ids]
            total=sum(row[2] for row in work)
            opt.zero_grad(set_to_none=True)
            direct=0.
            aux=0.
            for batch in micro(work,lambda r:len(r[0][0])):
                val=direct_loss(p,batch)/total
                val.backward()
                direct+=float(val.detach())
            thoughts=[row for row in work if row[4]]
            for batch in micro(thoughts,lambda r:len(r[4][0])):
                val=teacher_loss(p,batch)/total
                val.backward()
                aux+=float(val.detach())
            norm=float(torch.nn.utils.clip_grad_norm_(p.params,1.,error_if_nonfinite=True))
            opt.step()
            sched.step()
            entry=dict(step=step,epoch=epoch,direct=direct,aux=aux,chains=len(thoughts),norm=norm,
                       lr=sched.get_last_lr()[0],seconds=round(time.monotonic()-start,2),
                       peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2))
            log.append(entry)
            if step%10==0 or step<=2:
                save(out/"log.json",log)
                print("Update",step,n,entry,flush=True)
        save(out/"log.json",log)
        assert sum(e["chains"] for e in log if e["epoch"]==epoch)==len(pairs)
        p.model.save_pretrained(folder)
        p.model.eval()
        result=evaluate(p,folder,label+f"-epoch{epoch}","dev",folder/"dev")
        candidates.append(dict(epoch=epoch,sha=sha(folder/"adapter_model.safetensors"),
                               validation=[result["mean"],result["wins"],result["full"]]))
        save(out/"candidates.json",candidates)
    chosen=max(candidates,key=lambda c:(c["validation"],-c["epoch"]))
    final=out/"final"
    final.mkdir(exist_ok=True)
    for name in ("adapter_model.safetensors","adapter_config.json"):
        shutil.copyfile(out/f"epoch{chosen['epoch']}"/name,final/name)
    assert sha(final/"adapter_model.safetensors")==chosen["sha"]
    save(out/"selection.json",dict(chosen=chosen,candidates=candidates))
    print("Selected",label,chosen,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=("actions","cot"))
    train(parser.parse_args())
