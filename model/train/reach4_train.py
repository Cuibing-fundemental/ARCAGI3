"""Fit an additional 4B LoRA SFT, then one pass of native group-based policy gradients."""
import argparse
import json
import gc
import os
import shutil
import time
import math
from collections import defaultdict,Counter
from random import Random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from network import Policy,info,seed_all
from reach4_infer import Driver,model_config
from reach4_core import (ROOT,SEED,SFT,proof,weight,sha,save,read_json,dump,load,reference,
                         blank_bases,schedule,compute_layer,source_signature,keys,LEVELS,DS,digest)
from reach4_history import LETTERS,sha_text
from reach4_learning import (TRAIN,MAX_K,REPLICAS,GROUPS,TEMPERATURE,RULE_TEMP,demonstrations,
                            curriculum,credit,from_start,score)

RULE_GRAD=.20
SFT_LR=2.5e-5
RL_LR=8.e-6
EPOCHS=2


def load_train(path):
    p=Policy(model_config())
    p.adapt(path,train=True)
    p.model.eval()
    assert sum(x.numel() for x in p.params)==10469376
    return p


def protocol(stage,folder,source):
    cfg=dict(stage=stage,scripts=proof()|source_signature(("reach4_learning","reach4_train")),
             start=sha(source/"adapter_model.safetensors"),seed=SEED,runtime=info(),size="4B",
             sft_lr=SFT_LR,rl_lr=RL_LR,epochs=EPOCHS,max_k=MAX_K,replicas=REPLICAS,
             width=GROUPS,temperature=TEMPERATURE,rule_temp=RULE_TEMP,rule_grad=RULE_GRAD,
             train=keys("train"),development=keys("dev"),selection="dev max k up to 10",
             actions=sha(DS/"labels_train.json"))
    target=folder/"protocol.json"
    if target.is_file():assert read_json(target)==cfg
    else:save(target,cfg)


def checkpoint(p,folder):
    folder.mkdir(exist_ok=True,parents=True)
    p.model.save_pretrained(folder)
    value=sha(folder/"adapter_model.safetensors")
    assert (folder/"adapter_config.json").is_file()
    return value


def evaluate_dev(p,dest):
    # This is a declared validation proxy. The separate test uses every k up to m.
    p.model.eval()
    driver=Driver(p)
    data,idx=reference(keys("dev"))
    bases=blank_bases(data)
    best={name:0 for name in bases}
    previous=None
    decisions=0
    starts=0
    outcomes=[]
    for k,pairs in enumerate(schedule(bases)[:MAX_K],1):
        table=compute_layer(driver,bases,idx,pairs,k,previous)
        previous=table
        decisions+=len(pairs)+sum(len(b["events"])-1 for b in table["trials"])
        for name,(status,n,_t) in table["results"].items():
            if status=="advance":
                best[name]=k
                starts+=1
        outcomes.append(table["results"])
    points=sum(score(len(LEVELS[name]["path"]),b) for name,b in best.items())/len(best)
    wins=sum(best[name]==len(LEVELS[name]["path"]) for name in best)
    result=dict(best=best,mean=points,positive=sum(k>0 for k in best.values()),full=wins,successes=starts,
                outcomes=outcomes,decisions=decisions)
    save(dest/"development.json",result)
    print("Validation",dest.name,round(points,4),starts,wins,flush=True)
    return [points,starts,wins]


def choose(out,table):
    index=max(range(len(table)),key=lambda i:(table[i]["validation"],-i))
    winner=out/table[index]["tag"]
    assert sha(winner/"adapter_model.safetensors")==table[index]["sha256"]
    final=out/"final"
    final.mkdir(exist_ok=True,parents=True)
    for fn in ("adapter_config.json","adapter_model.safetensors"):
        shutil.copyfile(winner/fn,final/fn)
    assert sha(final/"adapter_model.safetensors")==table[index]["sha256"]
    save(out/"selection.json",dict(choice=index,tag=winner.name,candidates=table,sha256=table[index]["sha256"]))
    print("Selected checkpoint",out.name,winner.name,table[index]["validation"],flush=True)


def blocks(rows,cap=2304,maximum=5):
    pending=[]
    for item in sorted(rows,key=lambda z:len(z[0][0]),reverse=True):
        if pending and (len(pending)+1>maximum or (len(pending)+1)*len(pending[0][0][0])>cap):
            yield pending
            pending=[]
        pending.append(item)
    if pending:yield pending


def vector(choices,scores):
    out=[0.]*26
    for c,v in zip(choices,scores,strict=True):out[LETTERS.index(c)]=v
    return out


def sft(p,out,pilot):
    t0=time.monotonic()
    dataset,counts=demonstrations()
    dump(out/"examples.json.gz",dataset)
    print("Supervision",counts,flush=True)
    data=[]
    for row in dataset:
        x=p.encode(row["question"],row["choices"])
        data.append((x,[c in row["target"] for c in LETTERS],row["weight"],
                     vector(row["choices"],row["penalty"])))
    optimizer=torch.optim.AdamW(p.params,lr=SFT_LR,weight_decay=.01,fused=True)
    n=math.ceil(len(data)/20)*EPOCHS
    scheduler=transformers.get_cosine_schedule_with_warmup(optimizer,max(1,int(.07*n)),n)
    order=sorted(range(len(data)),key=lambda i:len(data[i][0][0]))
    rng=Random(SEED)
    log=[]
    table=[]
    for epoch in range(1,EPOCHS+1):
        bins=[order[i:i+80] for i in range(0,len(order),80)]
        for group in bins:rng.shuffle(group)
        work=[g[i:i+20] for g in bins for i in range(0,len(g),20)]
        rng.shuffle(work)
        p.model.train()
        for ids in work:
            optimizer.zero_grad(set_to_none=True)
            train=[data[i] for i in ids]
            overall=sum(i[2] for i in train)
            loss=0.
            for batch in blocks(train):
                x,y,w,penalty=zip(*batch)
                logits=p.logits(x)-torch.tensor(penalty,device="cuda")
                valid=torch.tensor(y,dtype=torch.bool,device="cuda")
                weight=torch.tensor(w,dtype=torch.float32,device="cuda")
                ce=logits.logsumexp(-1)-logits.masked_fill(~valid,-1e8).logsumexp(-1)
                l=(ce*weight).sum()/overall
                l.backward()
                loss+=float(l.detach())
            norm=float(torch.nn.utils.clip_grad_norm_(p.params,1.,error_if_nonfinite=True))
            optimizer.step()
            scheduler.step()
            row=dict(epoch=epoch,index=len(log)+1,samples=ids,norm=norm,loss=loss,
                     lr=scheduler.get_last_lr()[0],elapsed=round(time.monotonic()-t0,2))
            log.append(row)
            if len(log)%25==0 or len(log)<=2:
                save(out/"log.json",log)
                print("SFT",len(log),n,round(loss,5),round(norm,4),row["elapsed"],flush=True)
            if pilot and len(log)==2:return
        save(out/"log.json",log)
        place=out/f"epoch{epoch}"
        signature=checkpoint(p,place)
        table.append(dict(tag=place.name,sha256=signature,validation=evaluate_dev(p,place)))
    choose(out,table)


def sample(scores,costs,temperature,rng):
    values=(np.asarray(scores,dtype=float)-np.asarray(costs,dtype=float))/temperature
    values-=values.max()
    lp=values-math.log(sum(np.exp(values)))
    j=max(range(len(values)),key=lambda i:values[i]-math.log(-math.log(max(rng.random(),1e-18))))
    return j,float(lp[j])


def collection(p,k,names,iteration):
    live=[]
    traces=[]
    raw=[]
    for j,key in enumerate(names):
        assert LEVELS[key]["split"]=="train"
        for rep in range(REPLICAS):
            seed=SEED+iteration*10000+j*100+rep
            player=from_start(key,k)
            t=dict(key=key,k=k,seed=seed,initial=digest(player.e.grid),status="running",events=[])
            row=[]
            live.append((player,t,row,Random(seed)))
            traces.append(t)
            raw.append(row)
    engine=Driver(p)
    for _ in range(k):
        if not live:break
        state=[actor.ask() for actor,_,__,___ in live]
        rq=[(q.rule_prompt,LETTERS[:len(q.rules)]) for q in state if len(q.rules)>1]
        returned=iter(engine.predict_text(rq,engine.rules))
        scores=[next(returned) if len(q.rules)>1 else [0.] for q in state]
        rules=[sample(v,[0]*len(v),RULE_TEMP,rng) for v,(_,__,___,rng) in zip(scores,live,strict=True)]
        mq=[(q.decision(r),"".join(q.options)) for q,(r,_) in zip(state,rules,strict=True)]
        scores2=engine.predict_text(mq,engine.actions)
        after=[]
        for item,q,(ri,rlp),rr,req,logits in zip(live,state,rules,scores,mq,scores2,strict=True):
            actor,t,rows,rng=item
            ai,alp=sample(logits,q.penalty,TEMPERATURE,rng)
            move=list(q.options.values())[ai]
            if len(rr)>1:
                rows.append((q.rule_prompt,LETTERS[:len(rr)],ri,[0.]*len(rr),RULE_TEMP,rlp,RULE_GRAD))
            rows.append((*req,ai,q.penalty,TEMPERATURE,alp,1.))
            status=actor.play(move)
            t["events"].append([move,q.rules[ri],sha_text(q.rule_prompt),sha_text(req[0]),ri,rr,logits,
                                rlp,alp,digest(actor.e.grid)])
            t["status"]=status
            if status=="running":after.append(item)
        live=after
    for trace in traces:
        if trace["status"]=="running":trace["status"]="cutoff"
    return traces,raw

def update(p,rows,optimizer):
    # Pool identical requests only within THIS on-policy batch; the per-choice coefficients add.
    grouped={}
    for (text,choices,idx,pen,temp,lp,factor),amount in rows:
        key=(text,choices,tuple(pen),temp)
        if key not in grouped:grouped[key]=([0.]*26,{})
        values,old=grouped[key]
        token=LETTERS.index(choices[idx])
        values[token]+=amount*factor
        old[token]=lp
    prepared=[]
    for (text,choices,pen,temp),(coeff,old) in grouped.items():
        if max(map(abs,coeff))<1.e-12:continue
        prepared.append((p.encode(text,choices),vector(choices,pen),temp,coeff,old))
    if not prepared:return dict(examples=0,norm=0.,loss=0.,drift=0.)
    optimizer.zero_grad(set_to_none=True)
    avg=[]
    total=0.
    for batch in blocks(prepared):
        x,penalty,temps,coeff,old=zip(*batch)
        scores=(p.logits(x)-torch.tensor(penalty,device="cuda"))/torch.tensor(temps,device="cuda")[:,None]
        logp=F.log_softmax(scores,dim=-1)
        loss=-(torch.tensor(coeff,dtype=torch.float32,device="cuda")*logp).sum()
        loss.backward()
        total+=float(loss.detach())
        values=logp.detach().cpu().numpy()
        for j,data in enumerate(old):
            for t,prev in data.items():avg.append(abs(float(values[j,t])-prev))
    norm=float(torch.nn.utils.clip_grad_norm_(p.params,1.,error_if_nonfinite=True))
    optimizer.step()
    return dict(examples=len(prepared),norm=norm,loss=total,drift=sum(avg)/len(avg))


def rl(p,out,pilot):
    t0=time.monotonic()
    p.model.eval()
    optimizer=torch.optim.AdamW(p.params,lr=RL_LR,weight_decay=0.,fused=True)
    log=[]
    best=Counter()
    schedule=curriculum()
    table=[]
    prev=out/"resume.json"
    if prev.is_file():
        state=read_json(prev)
        log=state["log"]
        best.update(state["best"])
        table=state["table"]
        optimizer.load_state_dict(torch.load(out/state["folder"]/"optim.pt",map_location="cuda",weights_only=True))
    for i,(k,names) in enumerate(schedule,1):
        if i<=len(log):continue
        seed_all(SEED+i*17)
        traces,raw=collection(p,k,names,i)
        rows=[]
        details=[]
        for j,name in enumerate(names):
            section=slice(j*REPLICAS,(j+1)*REPLICAS)
            wins=[int(r["status"]=="advance") for r in traces[section]]
            prior=best[name]
            m=len(LEVELS[name]["path"])
            extra,advantages=credit(m,k,prior,wins)
            details.append(dict(key=name,k=k,prior=prior,extra=extra,wins=sum(wins),advantages=advantages))
            if any(wins):best[name]=k
            for samples,amount in zip(raw[section],advantages,strict=True):
                if not amount:continue
                coefficient=amount/(len(names)*REPLICAS*math.sqrt(k))
                rows.extend((r,coefficient) for r in samples)
        stats=update(p,rows,optimizer)
        dump(out/"rollouts"/f"{i:03}.json.gz",dict(groups=details,traces=traces))
        item=dict(index=i,k=k,names=names,wins=sum(t["status"]=="advance" for t in traces),
                  mixed=sum(0<d["wins"]<REPLICAS for d in details),episodes=len(traces),
                  actions=sum(len(t["events"]) for t in traces),elapsed=round(time.monotonic()-t0,2),**stats)
        log.append(item)
        save(out/"log.json",log)
        print("RL",i,len(schedule),k,item["wins"],item["mixed"],stats["examples"],round(stats["norm"],5),
              round(stats["drift"],5),item["elapsed"],flush=True)
        if pilot and i>=2 and (any(m["norm"]>0 for m in log) or i>=5):return
        last=i==len(schedule) or schedule[i][0]!=k
        if last or i%15==0:
            place=out/("through-"+str(k) if last else f"step-{i}")
            sig=checkpoint(p,place)
            torch.save(optimizer.state_dict(),place/"optim.pt")
            if last and k in (2,5,10):
                table.append(dict(tag=place.name,sha256=sig,validation=evaluate_dev(p,place)))
            save(prev,dict(folder=place.name,sha=sig,log=log,best=dict(best),table=table))
    assert len(log)==len(schedule) and len(table)==3
    choose(out,table)


def train(stage,pilot):
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
    seed_all(SEED)
    out=TRAIN/(("pilot-" if pilot else "")+stage)
    if os.environ.get("ARC_ADAPTERS"):
        raise ValueError("Unset ARC_ADAPTERS for training")
    source=weight("sft" if pilot or stage=="tuned" else "tuned")
    protocol(stage,out,source)
    if (out/"selection.json").is_file():
        assert read_json(out/"selection.json")["sha256"]==sha(out/"final/adapter_model.safetensors")
        print("Completed model already present",stage,flush=True)
        return
    start=source
    if stage=="rl" and (out/"resume.json").is_file():
        progress=read_json(out/"resume.json")
        start=out/progress["folder"]
        assert sha(start/"adapter_model.safetensors")==progress["sha"]
    p=load_train(start)
    (sft if stage=="tuned" else rl)(p,out,pilot)
    print("Training done",stage,"pilot",pilot,"peak GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("tuned","rl"))
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    train(args.stage,args.pilot)
