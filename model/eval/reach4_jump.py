"""Start at k=1, jump by five, then fill the last open interval up to its first failure."""
from collections import Counter
from dataclasses import dataclass,field
from statistics import mean
from pathlib import Path
import argparse
import time
import gc
import os
from reach4_core import (ROOT,HERE,SEED,MANIFEST,LEVELS,DS,Player,Frames,digest,encode_event,
                         source_signature,weight as reference_weight,proof,keys,sha,save,
                         read_json,dump,load,LETTERS,pick)
from reach4_metric import score

OUT=ROOT/"jump"
MAIN=("base","sft","old","tuned","rl")
EXTRA=("bonus","credit","seedb","seedc")
CROSSED={"rl_rule":("rl","tuned"),"rl_move":("tuned","rl")}
ARMS=("repeat",*MAIN,*CROSSED,*EXTRA)
STEP=5


@dataclass
class Search:
    m:int
    k:int=1
    best:int=0
    high:int=0
    phase:str="initial"
    trace:list=field(default_factory=list)

    def record(self,ok):
        """Receive one binary decision before scheduling the next query on this level."""
        assert 1<=self.k<=self.m and self.k>self.best
        k=self.k
        self.trace.append([k,self.phase,int(ok)])
        if ok:
            self.best=k
            if k==self.m or self.high==k+1:
                self.k=0
            elif self.high:
                self.phase="linear"
                self.k=k+1
            else:
                self.phase="jump"
                self.k=min(k+STEP,self.m)
        elif self.phase=="jump" and k>self.best+1:
            self.high=k
            self.k=self.best+1
            self.phase="linear"
        else:
            self.k=0
        assert self.high==0 or self.k<self.high


def weight(tag):
    if tag in EXTRA:return ROOT/"training"/tag/"final"
    if tag in ("repeat","base"):return None
    return reference_weight(tag)


def specification(tag,split):
    assert tag in ARMS and split in ("dev","test")
    pair=CROSSED.get(tag,(tag,tag))
    return dict(arm=tag,split=split,ids=keys(split),stride=5,first=1,clamp=True,
        assumption="Success at k implies success below k; stop at the first failed unit increment.",
        budget="at most k native actions",model="Qwen3.5-4B" if tag!="repeat" else "repeat",
        actors=pair,manifest=MANIFEST,scripts=proof()|source_signature(("reach4_jump","reach4_test")),
        weights=[sha(weight(s)/"adapter_model.safetensors") if weight(s) else None for s in pair])


def process(driver,ids,label):
    started=time.monotonic()
    trials=[]
    rounds=[]
    states={key:Search(len(LEVELS[key]["path"])) for key in ids}
    manifest=read_json(DS/"manifest.json")
    memory=Frames()
    bases={}
    while True:
        todo=[key for key,s in states.items() if s.k]
        if not todo:break
        live=[]
        round_id=len(rounds)+1
        begin=len(trials)
        for key in todo:
            state=states[key]
            k=state.k
            t=state.m-k
            if round_id==1:assert k==1
            p=Player(key)
            path=LEVELS[key]["path"]
            for move in path[:t]:assert p.play(move)=="running"
            past=[memory.add(g) for g in p.e.frames]
            assert len(past)==t+1 and past==manifest[key]["frames"][:t+1]
            if key not in bases:
                assert k==1
                bases[key]=dict(frames=past,actions=path[:-1],m=state.m,source=LEVELS[key]["source"],
                                family=LEVELS[key]["game"])
            else:
                assert bases[key]["frames"][:t+1]==past
            trial=dict(key=key,k=k,prefix=t,phase=state.phase,round=round_id,
                       initial=past[-1],events=[],status="running")
            live.append((p,trial))
            trials.append(trial)
        while live:
            observations=[p.ask() for p,d in live]
            actions=driver.predict(observations)
            remaining=[]
            for (p,trial),item in zip(live,actions,strict=True):
                status=p.play(item[0])
                trial["events"].append([*item,memory.add(p.e.grid)])
                if status=="running" and len(trial["events"])==trial["k"]:status="cutoff"
                trial["status"]=status
                if status=="running":remaining.append((p,trial))
            live=remaining
        batch=trials[begin:]
        for attempt in batch:
            s=states[attempt["key"]]
            assert s.k==attempt["k"] and attempt["status"]!="running"
            s.record(attempt["status"]=="advance")
        result=dict(round=round_id,queries=len(batch),steps=sum(len(x["events"]) for x in batch),
                    wins=sum(x["status"]=="advance" for x in batch),probes=[x["k"] for x in batch],
                    seconds=round(time.monotonic()-started,3))
        rounds.append(result)
        print("Search",label,round_id,"queries",result["queries"],"wins",result["wins"],
              "steps",result["steps"],"k",dict(sorted(Counter(result["probes"]).items())),
              "elapsed",result["seconds"],flush=True)
    records=[]
    for key,s in states.items():
        assert not s.k
        observed=[n for n,_,ok in s.trace if ok]
        assert s.best==max(observed,default=0)
        records.append(dict(key=key,m=s.m,k=s.best,points=score(s.m,s.best),trace=s.trace,
                            tested_wins=observed,source=LEVELS[key]["source"],family=LEVELS[key]["game"]))
    result=dict(mean=mean(x["points"] for x in records),avg_k=mean(x["k"] for x in records),
                positive=sum(x["k"]>0 for x in records),full=sum(x["k"]==x["m"] for x in records),
                starts=len(trials),wins=sum(x["status"]=="advance" for x in trials),
                steps=sum(len(x["events"]) for x in trials),levels=len(records),records=records,
                rounds=rounds,driver=driver.info() if hasattr(driver,"info") else None)
    print("Finished search",label,round(result["mean"],6),"positive",result["positive"],
          "full",result["full"],"queries",result["starts"],"steps",result["steps"],flush=True)
    return result,dict(bases=bases,trials=trials,images=memory.values)


class Cross:
    def __init__(self,a,b):
        self.sentence=a
        self.action=b

    def predict(self,states):
        req=[(s.rule_prompt,LETTERS[:len(s.rules)]) for s in states if len(s.rules)>1]
        src=iter(self.sentence.predict_text(req,self.sentence.rules))
        rules=[next(src) if len(q.rules)>1 else [0.] for q in states]
        prompts=[(q.decision(pick(r)),"".join(q.options)) for q,r in zip(states,rules,strict=True)]
        actions=self.action.predict_text(prompts,self.action.actions)
        return [encode_event(q,r,a) for q,r,a in zip(states,rules,actions,strict=True)]

    def info(self):return dict(sentence=self.sentence.info(),action=self.action.info())


def policy(stage):
    if stage=="repeat":
        from reach4_test import Repeat
        return Repeat()
    import torch
    import reach4_infer as infer
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
    assert infer.weight in (reference_weight,weight)
    infer.weight=weight
    def driver(tag):
        return infer.Driver(infer.load_policy(tag))
    return Cross(*[driver(t) for t in CROSSED[stage]]) if stage in CROSSED else driver(stage)


def run(tag,split="test"):
    folder=OUT/tag/split
    cfg=specification(tag,split)
    cfg["actors"]=list(cfg["actors"])
    if tag!="repeat":
        from network import info
        cfg["runtime"]=info()
    fp=folder/"protocol.json"
    if fp.is_file():assert read_json(fp)==cfg
    else:save(fp,cfg)
    summary=folder/"summary.json"
    trace=folder/"rollouts.json.gz"
    if summary.is_file():
        assert read_json(summary)["rollouts"]==sha(trace)
        print("Existing search",tag,split,flush=True)
        return
    driver=policy(tag)
    results,observed=process(driver,cfg["ids"],tag+"/"+split)
    dump(trace,observed)
    save(summary,results|dict(rollouts=sha(trace),protocol=sha(fp)))


def dev(driver,place):
    """Use the same adaptive procedure for new development decisions."""
    result,observed=process(driver,keys("dev"),place.parent.name+"/"+place.name)
    trace=place/"validation.json.gz"
    dump(trace,observed)
    save(place/"development.json",result|dict(rollouts=sha(trace),strategy="1,+5,+1"))
    return [result["mean"],result["wins"],result["full"]]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stages",nargs="+",choices=ARMS)
    parser.add_argument("--split",choices=("test","dev"),default="test")
    opt=parser.parse_args()
    for arm in opt.stages:
        run(arm,opt.split)
        gc.collect()
        if arm!="repeat":
            import torch
            torch.cuda.empty_cache()
