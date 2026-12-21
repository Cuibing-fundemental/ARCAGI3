"""Diagnostics fixed independently from primary model selection."""
import argparse, gc, torch, json
from network import Policy, config, info
from world import HERE, read_json, save, group
from evaluate import actions, get_manual
from play import evaluate

def load_checkpoint(args,stage):
    path=HERE/args.out
    policy=Policy(args)
    if stage=="sft":
        epoch=read_json(path/"selection.json")["epoch"]
        policy.adapt(path/("epoch"+str(epoch)),train=False)
    elif stage=="rl":
        policy.adapt(path/"rl/reset",train=False)
    elif stage=="suffix":
        policy.adapt(path/"rl/suffix",train=False)
    elif stage!="base":
        raise ValueError(stage)
    return policy

def evaluate_one(args,stage):
    root=HERE/args.out
    policy=load_checkpoint(args,stage)
    _,manuals=get_manual(policy,root/stage)
    out=root/"checks"/stage
    save(out/"config.json",dict(args=vars(args),runtime=info(),stage=stage))
    for mode in args.conditions:
        if mode=="train":
            if not (out/"train-actions.json").exists(): actions(policy,manuals,"train",out)
        elif mode=="sample":
            for seed in args.seeds:
                evaluate(policy,manuals,out,label=f"sample-{seed}.json",seed=seed,temperature=1.15)
        elif mode=="no-rules":
            evaluate(policy,{k:"" for k in manuals},out,label="no-rules.json")
        elif mode=="no-repeat-penalty":
            evaluate(policy,manuals,out,label="no-repeat-penalty.json",avoid=False)
        elif mode=="statistics":
            evaluate(policy,policy.reference,out,label="statistics.json")
        elif mode=="own":
            evaluate(policy,manuals,out,label="own.json")
        elif mode=="sft-rules" and stage=="rl":
            fixed=read_json(root/"sft/manual.json")["text"]
            evaluate(policy,fixed,out,label="sft-rules.json")
        elif mode=="sft-rules": continue
        else: raise ValueError(mode)
    print("Diagnostics complete",args.size,stage,flush=True)

if __name__=="__main__":
    p=config(argparse.ArgumentParser())
    p.add_argument("--stages",nargs="+",default=["sft","rl"])
    p.add_argument("--conditions",nargs="+",default=["train","no-rules","statistics","sft-rules","sample"])
    p.add_argument("--seeds",nargs="+",type=int,default=[8173,8174,8175])
    args=p.parse_args()
    for stage in args.stages:
        evaluate_one(args,stage)
        gc.collect()
        torch.cuda.empty_cache()
