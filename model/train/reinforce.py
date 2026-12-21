"""One on-policy RLOO round using only native level completion as reward."""
from pathlib import Path
import argparse, random, time, json, gc, statistics, math
import torch
import torch.nn.functional as F
import numpy as np
from world import HERE, DS, LEVELS, group, keys, save, read_json
from perception import prompt
from play import Game, run
from network import ABC, config, Policy, info
from evaluate import run_stage, get_manual

def schedule(seed):
    rng=random.Random(seed)
    jobs=[]
    for phase,width in [("suffix",6),("reset",18)]:
        samples=keys("train")
        rng.shuffle(samples)
        work=[(k,rng.choice([2,3,5]) if phase=="suffix" else 0) for k in samples]
        jobs.extend((phase,work[i:i+width]) for i in range(0,len(work),width))
    return jobs

def collect(policy,block,manuals,args,iteration):
    games=[]
    for key,tail in block:
        assert LEVELS[key]["split"]=="train"
        for replica in range(args.replicas):
            seed=args.seed+10000*iteration+replica
            games.append(Game(key,tail,seed))
    run(policy,games,manuals,temperature=args.temperature,keep=True)
    return games

def gradient_examples(games,manuals,args,policy):
    dataset=[]
    rewards=[]
    eligible=[]
    for j in range(0,len(games),args.replicas):
        batch=games[j:j+args.replicas]
        assert len({(g.key,g.start,g.prefix,g.limit) for g in batch})==1
        wins=sum(g.status=="advance" for g in batch)
        rewards.append(wins)
        if wins in (0,len(batch)): continue
        eligible.append(batch[0].key)
        for g in batch:
            r=float(g.status=="advance")
            advantage=r-(wins-r)/(len(batch)-1)
            # A scale fixed before the rollout, identical for all trajectories of a level.
            weight=advantage/(len(batch)*math.sqrt(g.limit))
            for row,c,penalty,old in g.rows:
                ids=policy.encode(prompt(row,manuals[g.name]),row["options"])
                idx=ABC.index(c)
                penalty_all=[0.]*26
                for k,p in zip(ids[1],penalty,strict=True): penalty_all[k]=p
                dataset.append((ids,idx,penalty_all,weight,old[ids[1].index(idx)]))
    return dataset,rewards,eligible

def update(policy,samples,optimizer,args,num_groups):
    policy.model.train()
    optimizer.zero_grad(set_to_none=True)
    samples.sort(key=lambda r:len(r[0][0]))
    values=[]
    for start in range(0,len(samples),args.batch):
        batch=samples[start:start+args.batch]
        scores=policy.logits([r[0] for r in batch])
        penalty=torch.tensor([r[2] for r in batch],device="cuda")
        logprobs=F.log_softmax((scores-penalty)/args.temperature,dim=-1)
        idx=torch.tensor([r[1] for r in batch],device="cuda")
        chosen=logprobs[torch.arange(len(batch),device="cuda"),idx]
        weight=torch.tensor([r[3] for r in batch],device="cuda")
        old=torch.tensor([r[4] for r in batch],device="cuda")
        loss=-(chosen*weight).sum()/num_groups
        loss.backward()
        values.append(torch.stack([loss.detach(),(chosen.detach()-old).abs().sum(),(chosen.detach()-old).abs().max()]))
    grad=torch.nn.utils.clip_grad_norm_(policy.params,1.,error_if_nonfinite=True)
    optimizer.step()
    policy.model.eval()
    arr=torch.stack(values)
    return dict(loss=float(arr[:,0].sum()),norm=float(grad),mean_logp_drift=float(arr[:,1].sum()/len(samples)),
                max_logp_drift=float(arr[:,2].max()))

def train(args):
    root=HERE/args.out
    stage=root/"rl"
    stage.mkdir(exist_ok=True,parents=True)
    folder=root/f"epoch{read_json(root/'selection.json')['epoch']}"
    assert (root/"sft/test-full.json").exists()
    assert (root/"sft/test-actions.json").exists()
    policy=Policy(args)
    policy.adapt(folder,train=True)
    policy.model.eval()
    manuals=read_json(root/"sft/manual.json")["text"]
    jobs=schedule(args.seed)
    if args.smoke:
        stage=root/"rl-smoke"
        jobs=[("suffix",[(k,2) for k in keys("train") if LEVELS[k]["source"]=="custom" and LEVELS[k]["index"]==0][:10])]
    save(stage/"args.json",dict(runtime=info(),args=vars(args),from_epoch=folder.name,jobs=jobs))
    opt=torch.optim.AdamW(policy.params,lr=args.lr,weight_decay=0.,fused=True)
    log=[]
    start=time.time()
    for i,(phase,block) in enumerate(jobs,1):
        print("Batch",i,len(jobs),phase,len(block),"levels",flush=True)
        games=collect(policy,block,manuals,args,i)
        data,wins,groups=gradient_examples(games,manuals,args,policy)
        save(stage/f"rollouts/{i:03}.json",[g.record() for g in games])
        stats=dict(index=i,phase=phase,trajectories=len(games),success=sum(wins),per_group=wins,
                  moves=sum(len(g.steps) for g in games),effective=groups,grad_moves=len(data))
        del games
        if data:
            stats.update(update(policy,data,opt,args,len(block)))
        stats.update(seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()/2**30)
        log.append(stats)
        save(stage/"training.json",log)
        print(json.dumps(stats),flush=True)
        if i==len(jobs) or jobs[i][0]!=phase:
            policy.model.save_pretrained(stage/phase)
        del data
        gc.collect()
    print("RLOO complete",sum(bool(s["effective"]) for s in log),"updates",flush=True)
    if args.smoke: return
    del policy,opt
    gc.collect()
    torch.cuda.empty_cache()
    policy=Policy(args)
    policy.adapt(stage/"reset",train=False)
    run_stage(policy,stage,parts=["full","probes","tails","train"])

if __name__=="__main__":
    p=config(argparse.ArgumentParser())
    p.add_argument("--replicas",type=int,default=6)
    p.add_argument("--temperature",type=float,default=1.15)
    p.add_argument("--lr",type=float,default=6e-6)
    p.add_argument("--smoke",action="store_true")
    train(p.parse_args())
