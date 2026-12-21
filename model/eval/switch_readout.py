"""Compare flat greedy selection to a repeat-vs-change probability decision."""
import math, numpy as np
from world import HERE, DS, LEVELS, keys, save, read_json
from play import Game, run, ABC, summary, gridmask
from analyze import action_summary, OUT

def choose(scores,prev):
    if prev is None or prev not in scores or len(scores)==1:
        return max(scores,key=scores.get)
    others={k:v for k,v in scores.items() if k!=prev}
    other_best=max(others,key=others.get)
    if scores[prev]<others[other_best]: return other_best
    mass=sum(math.exp(v-scores[prev]) for v in others.values())
    return other_best if mass>1 else prev

def inspect(path,split="test"):
    rows=read_json(DS/f"actions_{split}.json")
    labs=read_json(DS/f"labels_{split}.json")
    base=read_json(path/f"{split}-actions.json")
    results=[]
    gate=[]
    on_switch=[]
    repeat_action=None
    for r,y,p in zip(rows,labs,base,strict=True):
        assert (r["key"],r["t"])==(p["key"],p["t"])
        rep=next((k for k,v in r["options"].items() if v==repeat_action),None) if r["t"] else None
        c=choose(p["options"],rep)
        z=r["options"][c]
        results.append(dict(p,correct=c in y["same"],clicked=z>=4096,exact=z==r["action"],picked=z))
        if rep and len(p["options"])>=2:
            gate.append((p["choice"]!=rep,c!=rep,r["switch"]))
            if r["switch"]:
                scores={k:v for k,v in p["options"].items() if k!=rep}
                on_switch.append(max(scores,key=scores.get) in y["same"])
        repeat_action=r["action"]
    x=np.array(gate)
    return dict(flat=action_summary(base),guided=action_summary(results),
        gate_n=len(gate),flat_gate=float((x[:,0]==x[:,2]).mean()),
        guided_gate=float((x[:,1]==x[:,2]).mean()),switch_prior=float(x[:,2].mean()),
        switch_oracle=float(np.mean(on_switch)),switch_oracle_n=len(on_switch))

class Hierarchy(Game):
    def move(self,r,logits,temperature,avoid=True,keep=False):
        assert temperature==0 and not keep and avoid
        if self.e.history:
            prev=self.e.history[-1]
            sig=gridmask(self.e.grid)
            scores={a:float(logits[ABC.index(c)])-2.5*self.counts[sig,a] for c,a in r["options"].items()}
            if prev in scores and choose(scores,prev)!=prev:
                logits=logits.copy()
                c=next(c for c,v in r["options"].items() if v==prev)
                logits[ABC.index(c)]=-1e7
        return super().move(r,logits,temperature,avoid,keep)

def native(args):
    from intervene import load_checkpoint
    for stage in args.stages:
        root=HERE/args.out
        manuals=read_json(root/stage/"manual.json")["text"]
        policy=load_checkpoint(args,stage)
        games=[Hierarchy(key) for key in keys("test")]
        run(policy,games,manuals,tick=2000)
        records=[g.record() for g in games]
        save(root/"checks"/stage/"hierarchy.json",records)
        print("Hierarchical selection",stage,summary(records),flush=True)
        del policy,games
        import gc,torch
        gc.collect()
        torch.cuda.empty_cache()

if __name__=="__main__":
    import sys
    if "--out" in sys.argv:
        import argparse
        from network import config
        p=config(argparse.ArgumentParser())
        p.add_argument("--stages",nargs="+",default=["sft","rl"])
        native(p.parse_args())
    else:
        out={}
        for path in sorted((HERE/"runs").glob("main*/*/test-actions.json")):
            k=path.parent.parent.name+"-"+path.parent.name
            out[k]=v=inspect(path.parent)
            print(k,[(field,round(v["flat"][field],4),round(v["guided"][field],4)) for field in ("accuracy","repeat","switch","pairs")],
                  {f:round(x,5) for f,x in v.items() if not isinstance(x,dict)})
        save(OUT/"switch.json",out)
