"""Frozen-policy diagnostics. Do not use the counterfactual prompts for any update."""
import argparse
import hashlib
import json
import time
import gc
import re
from collections import Counter
from pathlib import Path

from size9_plan import check_inputs, SFT, sha, WINDOWS
from last_reward import parse
from last_history import action_prompt, snapshot, sha as text_sha
from world import HERE, DS, LEVELS, keys, Episode, read_json, save, digest
from perception import gridmask

ROOT=HERE/"runs/last-rule9"
ARMS=("sft","terminal","bonus")
OPPOSITE={"moves left":"moves right","moves right":"moves left","moves up":"moves down",
          "moves down":"moves up","gains pixels":"loses pixels","loses pixels":"gains pixels"}


def inverse(sentence):
    spec=parse(sentence)
    if spec is None:return None
    pred=spec[2]
    pattern=r"\s+".join(pred.split())
    changed,n=re.subn(pattern,OPPOSITE[pred],sentence,count=1,flags=re.I)
    assert n==1 and parse(changed)==(spec[0],spec[1],OPPOSITE[pred])
    return changed


def base(arm):
    return ROOT if arm=="sft" else ROOT/arm


def adapter(arm):
    return SFT if arm=="sft" else base(arm)/"rl/final"


def records(arm,k):
    path=base(arm)/"evaluation"/("sft" if arm=="sft" else "rl")/"language"
    rows=read_json(path/(f"test-tail{k}.json" if k else "test-full.json"))
    assert [r["key"] for r in rows]==keys("test")
    return rows


def variants(notes,row):
    labels={arm:note["rule"] for arm,note in notes.items()}
    labels.update(opposite=inverse(labels["bonus"]),blank="")
    text={name:action_prompt(row,sentence) for name,sentence in labels.items() if sentence is not None}
    for arm,note in notes.items():
        assert text_sha(text[arm])==note["decision"]
    return text


def build_cases(windows):
    initial={(r["key"],r["t"]):r for r in read_json(DS/"actions_test.json")}
    first=[]
    pivotal=[]
    for k in windows:
        data={a:records(a,k) for a in ARMS}
        for i,key in enumerate(keys("test")):
            group={a:data[a][i] for a in ARMS}
            ref=group["bonus"]
            prefix=ref["prefix"]
            assert len({(r["key"],r["prefix"],r["start"],r["limit"]) for r in group.values()})==1
            if k in WINDOWS and prefix:
                row=initial[key,prefix]
                notes={a:r["notes"][0] for a,r in group.items()}
                assert len({n["history"] for n in notes.values()})==1
                first.append(dict(key=key,k=k,turn=0,start=ref["start"],
                    options=row["options"],penalty=[0.]*len(row["options"]),
                    prompts=variants(notes,row),observed={a:g["steps"][0][0] for a,g in group.items()}))
            before=group["terminal"]
            if (ref["status"]=="advance")==(before["status"]=="advance"):continue
            # Matched at the first move where paths diverge. Never search for
            # a favorable token, marginal state or threshold among later moves.
            x=[s[0] for s in ref["steps"]]
            y=[s[0] for s in before["steps"]]
            t=next(j for j,(a,b) in enumerate(zip(x,y)) if a!=b)
            assert x[:t]==y[:t] and x[t]!=y[t]
            e=Episode(key).prefix(prefix)
            counts=Counter()
            for j,a in enumerate(x[:t]):
                counts[gridmask(e.grid),a]+=1
                e.play(a)
                assert digest(e.grid)==ref["steps"][j][1]==before["steps"][j][1]
            row,prompt=snapshot(e)
            notes={a:group[a]["notes"][t] for a in ("terminal","bonus")}
            assert all(n["history"]==text_sha(prompt) for n in notes.values())
            pivotal.append(dict(key=key,k=k,turn=t,start=digest(e.grid),
                options=row["options"],penalty=[2.5*counts[gridmask(e.grid),a] for a in row["options"].values()],
                prompts=variants(notes,row),observed={"bonus":x[t],"terminal":y[t]},
                improved=ref["status"]=="advance",same_sentence=notes["bonus"]["rule"]==notes["terminal"]["rule"]))
    return dict(first=first,pivotal=pivotal)


def stamp(context):
    return hashlib.sha256(json.dumps(context,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def evaluate(arm,args,cases):
    from network import ABC, Policy
    import torch
    policy=Policy(args)
    policy.adapt(adapter(arm),train=False)
    policy.model.eval()
    outputs={}
    for key,data in cases.items():
        start=time.time()
        codes=[]
        values=[]
        for row in data:
            ids={}
            for prompt in row["prompts"].values():
                if prompt not in ids:
                    ids[prompt]=len(values)
                    values.append(policy.encode(prompt,row["options"]))
            codes.append({name:ids[text] for name,text in row["prompts"].items()})
        scores=policy.predict(values,batch=1 if key=="pivotal" else 48)
        result=[]
        for row,idx in zip(data,codes,strict=True):
            lets=[ABC.index(c) for c in row["options"]]
            item={name:scores[i,lets].tolist() for name,i in idx.items()}
            result.append(item)
        outputs[key]=result
        print("Evaluated",arm,key,len(data),"cases",len(values),"distinct inputs",round(time.time()-start,2),"s",flush=True)
    del policy
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


def main():
    import torch
    from network import config
    args=config(argparse.ArgumentParser()).parse_args()
    check_inputs()
    assert torch.cuda.device_count()==1 and args.size=="9B" and args.precision=="bf16"
    cases=build_cases([*WINDOWS,3,0])
    assert len(cases["first"])==755
    folder=ROOT/"frozen"
    signature=stamp(cases)
    for arm in ARMS:
        out=folder/(arm+".json")
        meta=dict(inputs=signature,script=sha(Path(__file__)),weights=sha(adapter(arm)/"adapter_model.safetensors"))
        if out.exists():
            assert read_json(out)["meta"]==meta
            continue
        result=evaluate(arm,args,cases)
        save(out,dict(meta=meta,logits=result))
    print("Frozen checks complete",signature,flush=True)


if __name__=="__main__":
    main()
