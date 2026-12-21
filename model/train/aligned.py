"""Supplementary, same-size intervention for pair orientation and action roles."""
import re, sys
from collections import Counter
from perception import action_text, candidate, KEYS
from world import DS, read_json, group
ABC="ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BY_NAME={v:k for k,v in KEYS.items()}

def move(s):
    if s in BY_NAME: return BY_NAME[s]
    if s=="none": return None
    x,y=map(int,s.strip("()").split(","))
    return 4096+x+y*64

def action_view(content,choices):
    # Only the visible prompt and offered legal actions enter this transformation.
    intro,obs=content.split("\nRecent: ")
    hist,rest=obs.split(". Change: ")
    change,rest=rest.split(".\nOther levels from similar screens: ")
    near,display=rest.split(".\nLegal: ")
    prev=move(hist.split()[-1])
    count=0
    for t in reversed(hist.split()):
        if move(t)!=prev or prev is None: break
        count+=1
    n=move(near.split()[0])
    if n>=4096 and max(choices.values())>=4096:
        suggested=candidate({"options":choices},n)
    elif n in choices.values():
        suggested=KEYS[n]
    else:
        suggested=None
    legend={}
    items=[]
    for c,z in choices.items():
        alias="V" if c==suggested else "W" if prev==z else c
        assert c not in "VW"
        legend[c]=alias
        text=next(w for w in display.splitlines()[0].split() if w[0]==c)
        items.append(alias+(text[1:] if text[1:] else "="+text))
    assert len(set(legend.values()))==len(legend)
    hint=f"V = similar example ({action_text(choices[suggested])}). " if suggested else ""
    if prev is not None:
        hint+=f"Last move {action_text(prev)} repeated {count} time(s). "
        if "W" in legend.values(): hint+="W = repeat. "
        elif suggested and choices[suggested]==prev: hint+="V also repeats. "
    text=(intro+f"\n{hint}Last effect: {change}.\n"
          +"The example can be wrong. Choose the next move.\nLegal: "+" ".join(items)+"\nMove:")
    return text,legend

def delta(x):
    if ">" in x:
        a,b=x.split(">")
        return int(b)-int(a)
    return int(x)

def rule_view(content):
    head,features,*rows=content.splitlines()
    a,b=re.search(r"column compare (.*?) to (.*?) in each pair",head).groups()
    history=[[] for _ in range(3)]
    for row in rows[:-1]:
        nums={}
        for part in row.split(" | "):
            label,values=part.split(": ")
            nums[label]=[delta(v) for v in values.split()]
        for j in range(3):
            u,v=nums[a][j],nums[b][j]
            history[j].append("up" if u>v else "down" if u<v else "tie")
    # Counts and the answer are not computed here. Keep every pair in original order.
    words=[f"{ABC[2*i]}/{ABC[2*i+1]} {name}: "+" ".join(history[i]) for i,name in enumerate(features.split(" | "))]
    return (f"Summarize the strongest rule comparing {a} against {b}. Each example is up, down or tie. "
            "Pick the feature with the greatest absolute count of up minus down. For its winning direction use one letter. "
            "A up, B down for row one. C up, D down for row two. E up, F down for row three.\n"
            +"\n".join(words)+"\nAnswer:")

class Options(list):
    def __init__(self,ids,legend):
        super().__init__(ids)
        self.recode=[ABC.index(legend.get(c,c)) if i in ids else -1 for i,c in enumerate(ABC)]

def validate():
    for split in ("train","dev","test"):
        for q in read_json(DS/f"rule_{split}.json"):
            text=rule_view(q["question"])
            rows=text.splitlines()[1:-1]
            assert [r.count(" up")-r.count(" down") for r in rows]==q["margins"]
        for row in read_json(DS/f"actions_{split}.json"):
            text,leg=action_view(row["obs"],row["options"])
            assert set(leg)==set(row["options"])
            assert len(leg)==len(set(leg.values()))
        print("Prompt integrity passed",split,flush=True)
    for items in read_json(DS/"manuals.json").values():
        for q in items:
            rows=rule_view(q["question"]).splitlines()[1:-1]
            assert [r.count(" up")-r.count(" down") for r in rows]==q["margins"]

def main():
    task=sys.argv.pop(1)
    if task=="validate":
        validate()
        return
    import torch
    import network, evaluate, supervised, reinforce
    class Aligned(network.Policy):
        def encode(self,content,choices):
            if not isinstance(choices,dict):
                return super().encode(rule_view(content),choices)
            text,legend=action_view(content,choices)
            x,ids=super().encode(text,choices)
            return x,Options(ids,legend)

        def logits(self,samples):
            maps=[allowed.recode if isinstance(allowed,Options) else
                    [i if i in allowed else -1 for i in range(26)] for x,allowed in samples]
            raw=super().logits([(x,[k for k in mapping if k>=0]) for (x,_),mapping in zip(samples,maps)])
            idx=torch.tensor(maps,device=raw.device)
            return raw.gather(1,idx.clamp_min(0)).masked_fill(idx<0,-1e8)
    original=supervised.prepare
    def prepare(policy,args):
        data,counts=original(policy,args)
        return [(x,b,y,3.0 if w==1.4 else w) for x,b,y,w in data],counts
    # Bind the existing training loops without editing the primary experiment.
    supervised.prepare=prepare
    for module in (evaluate,supervised,reinforce):
        module.Policy=Aligned
    if task=="base":
        evaluate.main()
    elif task=="sft":
        supervised.main()
    elif task=="rl":
        import argparse
        p=network.config(argparse.ArgumentParser())
        p.add_argument("--replicas",type=int,default=6)
        p.add_argument("--temperature",type=float,default=1.15)
        p.add_argument("--lr",type=float,default=6e-6)
        p.add_argument("--smoke",action="store_true")
        reinforce.train(p.parse_args())
    else: raise ValueError(task)

if __name__=="__main__":
    main()
