"""Cross the selected 4B rule and action policies over a fixed, ascending ten-window diagnostic."""
import argparse
import time
import os
from collections import Counter
from pathlib import Path
from reach4_core import (HERE,ROOT,MANIFEST,LEVELS,keys,proof,sha,weight,dump,load,read_json,save,
                         encode_event,digest,schedule,source_signature)
from reach4_history import Player,LETTERS,pick,sha_text

ORDER=("tuned","rl")
CROSS=(("tuned","rl"),("rl","tuned"))
DEST=ROOT/"swap"
LIMIT=10


def directory(s):
    assert s in ORDER
    return ROOT/s/"test"


def pairs(s):
    """Expose one more window at a time, caching no reference successes as policy input."""
    loc=directory(s)
    prefix=load(loc/"prefixes.json.gz")
    bases=prefix["bases"]
    assert list(bases)==keys("test")
    previous={}
    for k,group in enumerate(schedule(bases)[:LIMIT],1):
        d=load(loc/"parts"/f"{k:03}.json.gz")
        assert d["k"]==k
        trials={item["key"]:item for item in d["trials"]}
        current={}
        for (key,t),pred in zip(group,d["predictions"],strict=True):
            b=bases[key]
            if key in trials:
                trial=trials[key]
                events=trial["events"]
                frames=trial["frames"]
                assert events[0]==pred and b["actions"][t]!=pred[0]
            else:
                assert b["actions"][t]==pred[0]
                events=[pred]+(previous[key]["events"] if k>1 else [])
                frames=[b["frames"][t+1]]+(previous[key]["frames"] if k>1 else [])
            status,n,offset=d["results"][key]
            assert n==len(events)==len(frames)
            current[key]=dict(events=events,frames=frames,status=status)
        yield k,current
        previous=current


def commitments():
    files={}
    for s in ORDER:
        path=directory(s)
        cfg=read_json(path/"protocol.json")
        assert cfg["stage"]==s and cfg["model"]=="Qwen3.5-4B" and cfg["scripts"]==proof()
        assert cfg["keys"]==keys("test") and cfg["order"]=="ascending"
        assert cfg["weights"]==sha(weight(s)/"adapter_model.safetensors")
        files[s]=dict(adapter=cfg["weights"],reference=sha(path/"prefixes.json.gz"),
            parts={str(k):sha(path/"parts"/f"{k:03}.json.gz") for k in range(1,LIMIT+1)})
    assert files["tuned"]["reference"]==files["rl"]["reference"]
    return dict(scripts=proof()|source_signature(("reach4_swap",)),files=files,limit=LIMIT,
        order="ascending",manifest=MANIFEST,model="Qwen3.5-4B",
        cache="Only recorded logits for identical full action histories and identical prompt digests")


class Attempt:
    def __init__(self,key,k):
        self.name=key
        self.k=k
        self.agent=Player(key)
        for move in LEVELS[key]["path"][:-k]:assert self.agent.play(move)=="running"
        self.begin=digest(self.agent.e.grid)
        self.same={s:True for s in ORDER}
        self.status="running"
        self.events=[]
        self.frames=[]
        self.flags=[]

    def recorded(self,arm,table,index):
        if not self.same[arm]:return None
        row=table[arm][self.name]
        return row["events"][index]

    def advance(self,event,flags,table):
        self.flags.append(flags)
        step=len(self.events)
        self.events.append(event)
        self.status=self.agent.play(event[0])
        after=digest(self.agent.e.grid)
        self.frames.append(after)
        for arm in ORDER:
            src=self.recorded(arm,table,step)
            if src is not None:
                if src[0]!=event[0]:self.same[arm]=False
                else:assert table[arm][self.name]["frames"][step]==after
        if self.status=="running" and len(self.events)>=self.k:self.status="cutoff"

    def output(self):
        return dict(initial=self.begin,events=self.events,frames=self.frames,reused=self.flags,status=self.status)


def ask(driver,queue,kind):
    if not queue:return []
    assert driver is not None, "Diagonal replay requested a previously unobserved prompt"
    return driver.predict_text(queue,getattr(driver,kind))


def run_window(k,tables,rule,move,drivers):
    """Never infer a new action from a previous outcome. Only a fixed policy's logits can be reused."""
    assert list(tables["tuned"])==list(tables["rl"])
    slots=[Attempt(n,k) for n in tables["tuned"]]
    live=slots[:]
    for j in range(k):
        if not live:break
        questions=[d.agent.ask() for d in live]
        rq=[]
        rule_cache=[]
        for actor,q in zip(live,questions,strict=True):
            event=actor.recorded(rule,tables,j)
            if event is not None:
                assert sha_text(q.rule_prompt)==event[2] and len(event[4])==len(q.rules)
                rule_cache.append(event[4])
            elif len(q.rules)==1:rule_cache.append([0.])
            else:
                rule_cache.append(None)
                rq.append((q.rule_prompt,LETTERS[:len(q.rules)]))
        computed=iter(ask(drivers.get(rule),rq,"rules"))
        rules=[next(computed) if r is None else r for r in rule_cache]
        mq=[]
        move_cache=[]
        for actor,q,rv in zip(live,questions,rules,strict=True):
            event=actor.recorded(move,tables,j)
            text=q.decision(pick(rv))
            if event is not None and event[3]==sha_text(text):
                assert len(q.options)==len(event[5])
                move_cache.append(event[5])
            else:
                move_cache.append(None)
                mq.append((text,"".join(q.options)))
        computed=iter(ask(drivers.get(move),mq,"actions"))
        moves=[next(computed) if r is None else r for r in move_cache]
        for i,actor in enumerate(live):
            event=encode_event(questions[i],rules[i],moves[i])
            known_rule=actor.recorded(rule,tables,j) is not None
            flags=[int(known_rule),int(move_cache[i] is not None)]
            actor.advance(event,flags,tables)
        live=[d for d in live if d.status=="running"]
    assert not live
    return {d.name:d.output() for d in slots}


def run(diagonal=False):
    t0=time.monotonic()
    models={}
    policy=commitments()
    if not diagonal:
        import torch
        from network import info
        from reach4_infer import Driver,load_policy
        assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
        policy["runtime"]=info()
        proto=DEST/"protocol.json"
        if proto.exists():assert read_json(proto)==policy
        else:save(proto,policy)
        models={s:Driver(load_policy(s)) for s in ORDER}
    combos=tuple(zip(ORDER,ORDER)) if diagonal else CROSS
    total=Counter()
    for k,(one,two) in enumerate(zip(*(pairs(s) for s in ORDER),strict=True),1):
        assert k==one[0]==two[0]
        table=dict(tuned=one[1],rl=two[1])
        for a,b in combos:
            file=DEST/(a+"-"+b)/f"{k:03}.json.gz"
            if not diagonal and file.is_file():
                result=load(file)
                assert list(result)==list(table[a])
            else:
                result=run_window(k,table,a,b,models)
                if not diagonal:dump(file,result)
            if diagonal:
                for name,d in result.items():
                    prior=table[a][name]
                    assert all(prior[q]==d[q] for q in ("events","frames","status"))
                    assert all(p==[1,1] for p in d["reused"])
            total[a]+=len(result)
            print("Swap",a,b,k,len(result),sum(x["status"]=="advance" for x in result.values()),
                "steps",sum(len(x["events"]) for x in result.values()),"elapsed",round(time.monotonic()-t0,1),flush=True)
    assert all(total[a]==1496 for a in ORDER)
    if not diagonal:
        details={s:d.info() for s,d in models.items()}
        save(DEST/"inference.json",details)
        print("Network use",details,flush=True)
    print("Finished crossed policies",dict(total),"diagonal",diagonal,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--diagonal",action="store_true")
    run(parser.parse_args().diagonal)
