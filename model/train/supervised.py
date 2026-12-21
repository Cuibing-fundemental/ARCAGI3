"""Shared action and induction LoRA. Validation uses independent complete levels."""
import argparse, math, time, hashlib, json, gc, random
from pathlib import Path
from collections import Counter
import torch
import torch.nn.functional as F
import transformers
from network import ABC, Policy, config, info, seed_all
from perception import prompt
from world import group, DS, HERE, save, read_json
from evaluate import run_stage, get_manual, diagnostics
from play import evaluate

def prepare(policy,args):
    demos=read_json(DS/"actions_train.json")
    labels=read_json(DS/"labels_train.json")
    data=[]
    counts=Counter()
    if args.objective!="rule":
        for r,lab in zip(demos,labels,strict=True):
            assert (lab["key"],lab["t"])==(r["key"],r["t"]) and r["split"]=="train"
            if not lab["same"]:
                counts["not_representable"]+=1
                continue
            manual=policy.reference[group(r["key"])] if args.objective!="action" else ""
            sample=policy.encode(prompt(r,manual),r["options"])
            blank=policy.encode(prompt(r,""),r["options"]) if manual else sample
            weight=2. if r["last"] else 1.4 if r["switch"] else 1.
            data.append((sample,blank,[ABC.index(c) for c in lab["same"]],weight))
            counts["action"]+=1
    if args.objective!="action":
        for r in read_json(DS/"rule_train.json"):
            x=policy.encode(r["question"],"ABCDEF")
            data.append((x,x,[r["y"]],1.))
            counts[r["kind"]]+=1
    print("Samples",dict(counts),"tokens",sum(len(r[0][0]) for r in data),"longest",max(len(r[0][0]) for r in data),flush=True)
    return data,counts

def validation(policy,out,args):
    answers,manuals=get_manual(policy,out)
    if args.objective=="action": manuals={k:"" for k in manuals}
    full=evaluate(policy,manuals,out,split="dev")
    tail=evaluate(policy,manuals,out,split="dev",tail=3)
    diagnostics(policy,out,"dev",manuals)
    a=read_json(out/"dev-actions.json")
    r=read_json(out/"dev-rules.json")
    score=[full["all"]["wins"],tail["all"]["wins"],sum(m["correct"] for m in a),sum(m["choice"]==m["truth"] for m in r)]
    print("Dev selection",score,flush=True)
    save(out/"dev.json",score)
    return score

def make_batches(data,rng,bs):
    # The ordering and effective batches do not depend on microbatch size.
    order=sorted(range(len(data)),key=lambda i:len(data[i][0][0]))
    parts=[order[j:j+64] for j in range(0,len(order),64)]
    for part in parts: rng.shuffle(part)
    order=sum(parts,[])
    batches=[order[i:i+16] for i in range(0,len(order),16)]
    rng.shuffle(batches)
    return batches

def train(policy,args):
    seed_all(args.seed)
    rng=random.Random(args.seed)
    out=HERE/args.out
    out.mkdir(exist_ok=True,parents=True)
    data,counts=prepare(policy,args)
    save(out/"sft-config.json",dict(args=vars(args),runtime=info(),counts=counts))
    policy.adapt()
    opt=torch.optim.AdamW(policy.params,lr=args.lr,weight_decay=0.01,fused=True)
    num=math.ceil(len(data)/16)*args.epochs
    sched=transformers.get_cosine_schedule_with_warmup(opt,max(1,int(.06*num)),num)
    trace=[]
    choices=[]
    start=time.time()
    for epoch in range(1,args.epochs+1):
        folder=out/f"epoch{epoch}"
        policy.model.train()
        for ids in make_batches(data,rng,args.batch):
            samples=[(x if rng.random()>=.15 else empty,target,w) for x,empty,target,w in (data[i] for i in ids)]
            norm=sum(w for x,y,w in samples)
            opt.zero_grad(set_to_none=True)
            total=0.
            for i in range(0,len(ids),args.batch):
                piece=samples[i:i+args.batch]
                logits=policy.logits([x for x,y,w in piece])
                correct=torch.tensor([[k in y for k in range(26)] for x,y,w in piece],device="cuda")
                weights=torch.tensor([w for x,y,w in piece],device="cuda")
                # Maximize total probability of actions with an equivalent observed transition.
                nll=logits.logsumexp(-1)-logits.masked_fill(~correct,-1e8).logsumexp(-1)
                loss=(nll*weights).sum()/norm
                loss.backward()
                total+=float(loss.detach())
            grad=torch.nn.utils.clip_grad_norm_(policy.params,1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            trace.append(dict(epoch=epoch,step=len(trace)+1,total=num,loss=total,norm=float(grad),
                    lr=float(sched.get_last_lr()[0]),seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()/2**30))
            if len(trace)%20==0 or len(trace)<4:
                print(json.dumps(trace[-1]),flush=True)
                save(out/"sft-log.json",trace)
        save(out/"sft-log.json",trace)
        policy.model.save_pretrained(folder)
        score=validation(policy,folder,args)
        choices.append((score,-epoch))
        save(out/"selection.json",dict(scores=[s for s,_ in choices],epoch=-max(choices)[1]))
    return out/f"epoch{-max(choices)[1]}"

def main():
    p=config(argparse.ArgumentParser())
    p.add_argument("--objective",choices=["joint","action","rule"],default="joint")
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--lr",type=float,default=8e-5)
    p.add_argument("--skip-test",action="store_true")
    args=p.parse_args()
    policy=Policy(args)
    selected=train(policy,args)
    print("Selected",selected,flush=True)
    if args.skip_test: return
    # Load the saved adapter afresh to verify it actually reproduces the policy.
    del policy
    gc.collect()
    torch.cuda.empty_cache()
    policy=Policy(args)
    policy.adapt(selected,train=False)
    out=HERE/args.out/"sft"
    answers,manuals=get_manual(policy,out)
    old=read_json(selected/"manual.json")["answers"]
    print("Reloaded manual agreement",sum(v==old[k] for k,v in answers.items()),len(old),flush=True)
    run_stage(policy,out,parts=["full","probes","tails","train"],mode="blank" if args.objective=="action" else "predicted")
if __name__=="__main__":
    main()
