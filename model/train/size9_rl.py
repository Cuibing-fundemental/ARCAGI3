"""One pass of on-policy leave-one-out RL on the last 5 through 10 steps of certified solutions."""
import argparse
import json
import math
import gc
import time
import os
from pathlib import Path

import torch
from world import HERE, LEVELS, keys, save, read_json
from network import Policy, ABC, config, info, seed_all
from play import Game
from size9_plan import check_inputs, schedule, verify_bfs, MANIFEST, SFT_SHA, SFT, EVAL, WINDOWS, sha
from last_agent import Agent, record, evaluate, language_loss, move_loss


def collect(agent, keys_in_batch, horizon, iteration):
    args=agent.args
    assert horizon in WINDOWS
    seed_all(args.seed+iteration*173)
    games=[]
    for level in keys_in_batch:
        r=LEVELS[level]
        assert r["source"]=="custom" and r["split"]=="train" and len(r["path"])>horizon
        for replica in range(args.replicas):
            g=Game(level,horizon,args.seed+10000*iteration+replica)
            assert g.limit==horizon and g.prefix>0 and g.e.history==r["path"][:-horizon]
            games.append(g)
    return agent.play(games,train=True)


def advantages(games,args):
    rows,totals,mixed=[],[],[]
    count=len(games)//args.replicas
    for i in range(0,len(games),args.replicas):
        group=games[i:i+args.replicas]
        assert len(group)==args.replicas and len({(g.key,g.prefix,g.start,g.limit) for g in group})==1
        n=len(group)
        wins=[int(g.status=="advance") for g in group]
        successes=sum(wins)
        totals.append(successes)
        if 0<successes<n:
            mixed.append(group[0].key)
        k=group[0].limit
        # At a given step the sentence is already generated before the move.
        # Only future sentences can depend on that move. Use return-to-go accordingly.
        returns=[]
        for won,g in zip(wins,group,strict=True):
            rt=[float(won)]*(k+1)
            for t in range(len(g.notes)-1,-1,-1):
                rt[t]=rt[t+1]+args.bonus*g.notes[t]["assessment"]["reward"]/k
            assert won<=rt[0]<=won+args.bonus+1e-7
            returns.append(rt)
        sums=[sum(rt[t] for rt in returns) for t in range(k+1)]
        for g,rt in zip(group,returns,strict=True):
            for t,((row,c,cost,old),(prefix,ids,probs,encoded)) in enumerate(zip(g.rows,g.raw,strict=True)):
                # A different episode from the same initial state is independent of this action.
                ar=(n*rt[t]-sums[t])/(n-1)
                am=(n*rt[t+1]-sums[t+1])/(n-1)
                g.notes[t].update(rule_adv=ar,action_adv=am)
                if abs(ar)+abs(am)<1e-10:continue
                scale=n*math.sqrt(k)*count
                letters=encoded[1]
                penalty=[0.]*26
                for ind,value in zip(letters,cost,strict=True):
                    penalty[ind]=value
                act=ABC.index(c)
                rows.append(dict(prefix=prefix,ids=ids,old_rule=probs,encoded=encoded,
                                 target=act,penalty=penalty,old_action=old[letters.index(act)],
                                 rule_weight=ar/scale,action_weight=am/scale))
    return rows,totals,mixed


def update(policy,rows,opt,args):
    # Keep the sampling and scoring modes identical. The LoRA has zero dropout.
    policy.model.eval()
    opt.zero_grad(set_to_none=True)
    stats={}
    for label,score,sort_key in [("language",language_loss,lambda x: len(x["prefix"])+len(x["ids"])),
                                 ("decision",move_loss,lambda x: len(x["encoded"][0]))]:
        rows.sort(key=sort_key)
        losses=[]
        delta=[]
        for start in range(0,len(rows),args.batch):
            batch=rows[start:start+args.batch]
            loss,drift=score(policy,batch,args)
            loss.backward()
            losses.append(loss.detach())
            delta.append(drift)
        drift=torch.cat(delta,0)
        stats[label]=dict(loss=float(sum(losses)),token_count=drift.numel(),
                          mean_drift=float(drift.mean()),max_drift=float(drift.max()),
                          p99_drift=float(drift.quantile(0.99)))
        assert math.isfinite(stats[label]["mean_drift"])
        if label=="language":
            grad=torch.stack([x.grad.detach().float().square().sum() for x in policy.params if x.grad is not None])
            stats["language_grad_norm"]=float(grad.sum().sqrt())
            assert math.isfinite(stats["language_grad_norm"])
    stats["combined_grad_norm"]=float(torch.nn.utils.clip_grad_norm_(policy.params,1.,error_if_nonfinite=True))
    opt.step()
    return stats


def scripts():
    return {n:sha(HERE/n) for n in ("size9_rl.py","last_agent.py","last_history.py","size9_plan.py","last_reward.py","network.py","play.py","perception.py","world.py")}


def load_policy(args,adapter,train):
    policy=Policy(args)
    policy.adapt(adapter,train=train)
    policy.model.eval()
    if train:
        assert sum(p.numel() for p in policy.params)==13860864
    return policy


def train(args):
    out=HERE/args.out
    run=out/"rl"
    cert=verify_bfs()
    jobs=schedule(args.seed,args.width)
    if args.smoke:
        jobs=[(5,["ls20-a-01","ls20-a-07","ls20-b-06","sk48-a-08","lp85-b-06","sk48-b-04"])]
    run.mkdir(parents=True,exist_ok=True)
    meta=dict(args=vars(args),sft_sha256=SFT_SHA,manifest_sha256=MANIFEST,scripts=scripts(),
              jobs=jobs,checkpoints=cert,env=info())
    if (out/"protocol.json").exists():
        old=read_json(out/"protocol.json")
        assert args.resume and old["scripts"]==meta["scripts"]
        assert all(old["args"][k]==v for k,v in vars(args).items() if k!="resume")
    else:
        save(out/"protocol.json",meta)
    log=[]
    origin=SFT
    if args.resume:
        checkpoint=run/"latest.json"
        if checkpoint.exists():
            state=read_json(checkpoint)
            origin=run/state["adapter"]
            assert sha(origin/"adapter_model.safetensors")==state["sha"]
            log=state["log"]
    policy=load_policy(args,origin,True)
    agent=Agent(policy,args)
    opt=torch.optim.AdamW(policy.params,lr=args.lr,weight_decay=0.,fused=True)
    if log:
        opt.load_state_dict(torch.load(origin/"optimizer.pt",map_location="cuda",weights_only=True))
    start=time.time()
    past=log[-1]["elapsed"] if log else 0.
    for i,(n,levels) in enumerate(jobs,1):
        if i<=len(log):
            continue
        print("Collect",i,"of",len(jobs),"window",n,"groups",len(levels),flush=True)
        games=collect(agent,levels,n,i)
        data,wins,mixed=advantages(games,args)
        rows=[record(g) for g in games]
        save(run/f"rollouts/{i:03}.json",rows)
        notes=[note for g in games for note in g.notes]
        stats=dict(index=i,k=n,levels=levels,wins=wins,trajectories=len(games),success=sum(wins),
                   moves=len(notes),mixed=mixed,grad_moves=len(data),
                   grad_groups=sum(any(abs(note["rule_adv"])+abs(note["action_adv"])>1e-10 for g in games if g.key==key for note in g.notes) for key in levels),
                   parsed=sum(x["assessment"]["parsed"] for x in notes),
                   supported=sum(x["assessment"]["reward"]>0 for x in notes),
                   rule_total=sum(x["assessment"]["reward"] for x in notes),
                   truncated=sum(not r["stop"] for r in notes),empty=sum(not r["rule"] for r in notes))
        if args.smoke:
            for rec in rows[::args.replicas]:
                print("Sample",rec["key"],rec["status"],[(a[0],e["rule"]) for a,e in zip(rec["steps"][:2],rec["notes"])],flush=True)
        del games,rows,notes
        if data:
            stats.update(update(policy,data,opt,args))
            assert stats["combined_grad_norm"]>0
        elif args.smoke:
            print("This pilot group had no reward variance.",flush=True)
        stats.update(elapsed=round(past+time.time()-start,2),peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
        log.append(stats)
        save(run/"log.json",log)
        print("Result",json.dumps(stats),flush=True)
        if i==len(jobs) or jobs[i][0]!=n or i%6==0:
            name="final" if i==len(jobs) else f"check-{i:03}"
            stage=run/name
            policy.model.save_pretrained(stage)
            if i!=len(jobs):
                torch.save(opt.state_dict(),stage/"optimizer.pt")
            save(run/"latest.json",dict(adapter=name,sha=sha(stage/"adapter_model.safetensors"),log=log))
        del data
        gc.collect()
    print("Training complete",sum(bool(x["grad_moves"]) for x in log),"updates",sum(x["success"] for x in log),"wins",flush=True)


def evaluate_model(args,stage):
    root=HERE/args.out
    adapter=SFT if stage=="sft" else root/"rl/final"
    out=root/"evaluation"/stage
    settings=dict(sha=sha(adapter/"adapter_model.safetensors"),args={k:getattr(args,k) for k in ("rule_tokens","size","seed","inference","precision")},scripts=scripts())
    if (out/"config.json").exists():
        assert read_json(out/"config.json")==settings
    else:
        save(out/"config.json",settings)
    policy=load_policy(args,adapter,False)
    agent=Agent(policy,args)
    for k in args.windows:
        evaluate(agent,out,"test",k)
    if args.blind:
        for k in (5,7,10):
            evaluate(agent,out,"test",k,blank=True)
    print("Evaluation complete",stage,args.windows,flush=True)


def arguments():
    p=config(argparse.ArgumentParser())
    p.set_defaults(size="9B",batch=2,inference=48,out="runs/last-rule9")
    p.add_argument("--width",type=int,default=6)
    p.add_argument("--replicas",type=int,default=8)
    p.add_argument("--rule-tokens",type=int,default=24)
    p.add_argument("--rule-temp",type=float,default=.8)
    p.add_argument("--rule-weight",type=float,default=.35)
    p.add_argument("--temperature",type=float,default=1.15)
    p.add_argument("--bonus",type=float,choices=(0.,0.25),default=0.)
    p.add_argument("--lr",type=float,default=6.0e-6)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--eval",choices=["sft","rl"])
    p.add_argument("--windows",nargs="+",type=int,default=list(EVAL))
    p.add_argument("--blind",action="store_true")
    return p.parse_args()


if __name__=="__main__":
    args=arguments()
    check_inputs()
    assert args.size=="9B" and args.precision=="bf16" and torch.cuda.device_count()==1
    assert not args.smoke or "smoke" in args.out
    if args.eval:
        evaluate_model(args,args.eval)
    else:
        train(args)
