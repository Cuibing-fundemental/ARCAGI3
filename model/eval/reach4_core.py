"""Exact, deterministic maximum-handoff experiment. The agent can only see past actions and frames."""
import os
import base64
import gzip
import hashlib
import json
import zlib
from pathlib import Path
from collections import Counter
from reach4_history import Player,greedy,pick,sha_text,LETTERS
from reach4_metric import level_summary,aggregate
from world import HERE,DS,LEVELS,keys,read_json,save,digest

ROOT=HERE/"runs"/"reach4"
SFT=HERE/"runs/main4/epoch3"
OLD=HERE/"runs/last-rule4/bonus/rl/final"
PREVIOUS=("base","sft","old")
STAGES=PREVIOUS+("tuned","rl")
SEED=4711
ORIGINAL="e54b32f800d67523b9f188dec3a24940703894e887718f61343fda41ea580da7"
MANIFEST="948cddfcd670d886da41098271b559ab3e6393f12d8f89440cdc10cd78784cb3"


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def weight(stage):
    assert stage in STAGES
    if stage=="base":return None
    if stage=="sft":
        selected = read_json(HERE/"runs/main4/selection.json")["epoch"]
        return HERE/"runs/main4"/f"epoch{selected}"
    if stage=="old":return OLD
    if os.environ.get("ARC_ADAPTERS"):
        return Path(os.environ["ARC_ADAPTERS"])/("sft" if stage=="tuned" else "rl")
    return ROOT/"training"/stage/"final"


def source_signature(names):
    return {name:sha(HERE/(name+".py")) for name in names}


def proof():
    assert sha(DS/"manifest.json")==MANIFEST
    if os.environ.get("ARC_PIN_ORIGINAL") == "1":
        assert sha(SFT/"adapter_model.safetensors")==ORIGINAL
        assert read_json(HERE/"runs/main4/selection.json")["epoch"]==3
    assert len(keys("test"))==177
    assert sum(len(LEVELS[k]["path"]) for k in keys("test"))==5863
    assert all(0<len(r["path"])<=r["budget"] for r in LEVELS.values())
    return source_signature(("reach4_metric","reach4_core","reach4_history","reach4_infer","reach4_eval","reach4_packing","reach4_graph",
                             "world","perception","last_history","last_reward","network"))


def dump(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(".part")
    raw=json.dumps(obj,ensure_ascii=True,allow_nan=False,separators=(",",":")).encode()
    tmp.write_bytes(gzip.compress(raw,compresslevel=3,mtime=0))
    tmp.replace(p)


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()))


class Frames:
    def __init__(self):
        self.values={}

    def add(self,g):
        h=digest(g)
        if h not in self.values:
            assert tuple(g.shape)==(64,64) and g.dtype.name=="uint8"
            self.values[h]=base64.b64encode(zlib.compress(g.tobytes(),3)).decode("ascii")
        return h


def encode_event(question,rule_logits,move_logits):
    assert len(rule_logits)==len(question.rules) and len(move_logits)==len(question.options)
    a,rule=greedy(question,rule_logits,move_logits)
    return [a,rule,sha_text(question.rule_prompt),sha_text(question.decision(pick(rule_logits))),
            rule_logits,move_logits]


def all_reference_states(ids):
    """Materialize observable inputs before each recorded action, then advance the reference environment."""
    frames=Frames()
    bases={}
    questions=[]
    manifest=read_json(DS/"manifest.json")
    for name in ids:
        sim=Player(name)
        path=LEVELS[name]["path"]
        ids_before=[frames.add(sim.e.grid)]
        for i,v in enumerate(path):
            assert ids_before[-1]==manifest[name]["frames"][i]
            questions.append(sim.ask())
            status=sim.play(v)
            assert status==("advance" if i==len(path)-1 else "running")
            ids_before.append(frames.add(sim.e.grid))
        bases[name]=dict(actions=path,frames=ids_before)
    return frames,bases,questions


def reference(ids):
    # Build only observed environment histories. No model decision is made during replay.
    frames,bases,questions=all_reference_states(ids)
    index={}
    pos=0
    for key,b in bases.items():
        n=len(b["actions"])
        for t in range(n):index[key,t]=questions[pos+t]
        pos+=n
    assert pos==len(questions)
    return dict(bases=bases,images=frames.values),index


def schedule(bases):
    max_k=max(len(b["actions"]) for b in bases.values())
    return [[(name,len(b["actions"])-k) for name,b in bases.items() if len(b["actions"])>=k]
            for k in range(1,max_k+1)]


def blank_bases(data):
    return {key:dict(b,predictions=[None]*len(b["actions"])) for key,b in data["bases"].items()}


class Divergence:
    def __init__(self,bases,key,t,frames):
        b=bases[key]
        path=b["actions"]
        self.player=Player(key)
        for v in path[:t]:self.player.play(v)
        assert digest(self.player.e.grid)==b["frames"][t]
        self.first=t
        self.k=len(path)-t
        self.events=[]
        self.frames=[]
        self.status="running"
        pred=b["predictions"][t]
        assert pred[0]!=path[t]
        initial=self.player.ask()
        assert encode_event(initial,*pred[4:])==pred
        self.step(pred,frames)

    def step(self,event,frames):
        self.events.append(event)
        self.status=self.player.play(event[0])
        self.frames.append(frames.add(self.player.e.grid))
        if self.status=="running" and len(self.events)>=self.k:self.status="cutoff"

    def record(self):
        assert self.status!="running"
        return dict(key=self.player.e.key,offset=self.first,k=self.k,events=self.events,
                    frames=self.frames,status=self.status)


def rollouts(driver,bases,jobs):
    frames=Frames()
    batch=[Divergence(bases,key,t,frames) for key,t in jobs]
    active=[s for s in batch if s.status=="running"]
    while active:
        events=driver.predict([s.player.ask() for s in active])
        for state,pred in zip(active,events,strict=True):state.step(pred,frames)
        active=[s for s in active if s.status=="running"]
    return dict(trials=[b.record() for b in batch],images=frames.values)


def reconstruct(bases,branches):
    """Dynamic programming over exact action histories. Equality of a screen alone never permits reuse."""
    all_rows=[]
    for name,b in bases.items():
        m=len(b["actions"])
        winners=[]
        chain=[]
        result=["advance",0,m]
        for t in reversed(range(m)):
            event=b["predictions"][t]
            if event[0]==b["actions"][t]:
                assert (name,t) not in branches
                status,steps,first=result
                result=[status,steps+1,first]
            else:
                node=branches[name,t]
                assert node["events"][0]==event and node["k"]==m-t
                result=[node["status"],len(node["events"]),t]
            status,steps,first=result
            assert 1<=steps<=m-t
            if status=="advance":winners.append(m-t)
            chain.append([m-t,status,steps,first])
        row=level_summary(name,LEVELS[name]["source"],m,winners)
        row["attempts"]=chain
        all_rows.append(row)
    return all_rows


def compute_layer(driver,bases,idx,group,k,previous):
    assert k==1 or previous and previous["k"]==k-1
    # The first requests for this window are issued only after the previous window closed.
    preds=driver.predict([idx[key,t] for key,t in group])
    pairs=[]
    for (name,t),event in zip(group,preds,strict=True):
        b=bases[name]
        assert t==len(b["actions"])-k and b["predictions"][t] is None
        b["predictions"][t]=event
        if b["actions"][t]!=event[0]:pairs.append([name,t])
    section=rollouts(driver,bases,pairs)
    raw={r["key"]:r for r in section["trials"]}
    results={}
    for name,t in group:
        if name in raw:
            node=raw[name]
            results[name]=[node["status"],len(node["events"]),t]
        elif k==1:
            results[name]=["advance",1,t+1]
        else:
            # Same action, state, full past and repetition counters as the measured k-1 case.
            status,length,first=previous["results"][name]
            results[name]=[status,length+1,first]
    return dict(k=k,predictions=preds,results=results,**section)


def restore_layer(bases,group,layer,k):
    assert layer["k"]==k and [n for n,t in group]==list(layer["results"])
    for (name,t),pred in zip(group,layer["predictions"],strict=True):
        assert bases[name]["predictions"][t] is None
        bases[name]["predictions"][t]=pred


def assemble(directory):
    start=load(directory/"prefixes.json.gz")
    bases=blank_bases(start)
    work=schedule(bases)
    branches={}
    moved=0
    reports=[]
    for k,group in enumerate(work,1):
        layer=load(directory/"parts"/f"{k:03}.json.gz")
        restore_layer(bases,group,layer,k)
        reports.append(layer["results"])
        expected=[(n,t) for n,t in group if bases[n]["actions"][t]!=bases[n]["predictions"][t][0]]
        assert [(r["key"],r["offset"]) for r in layer["trials"]]==expected
        for r in layer["trials"]:
            branches[r["key"],r["offset"]]=dict(status=r["status"],events=r["events"],k=r["k"])
            moved+=len(r["events"])-1
    records=reconstruct(bases,branches)
    for r in records:
        for k,status,n,t in r["attempts"]:assert reports[k-1][r["key"]]==[status,n,t]
    logical=sum(n for row in records for _,_,n,_ in row["attempts"])
    physical=moved+sum(r["m"] for r in records)
    assert 0<physical<=logical
    return dict(summary=aggregate(records),records=records,distinct_decisions=physical,
                logical_decisions=logical,divergent=len(branches),parts=len(work))


def trajectories(directory,record):
    """Expand the results in order k=1..m, excluding the given reference prefix."""
    name=record["key"]
    starts=load(directory/"prefixes.json.gz")
    b=starts["bases"][name]
    work=schedule(starts["bases"])
    prior_events=[]
    prior_frames=[b["frames"][-1]]
    for k,status,steps,first in record["attempts"]:
        t=record["m"]-k
        layer=load(directory/"parts"/f"{k:03}.json.gz")
        pos=work[k-1].index((name,t))
        event=layer["predictions"][pos]
        if first==t:
            node=next(r for r in layer["trials"] if r["key"]==name)
            events=node["events"]
            frames=[b["frames"][t]]+node["frames"]
        else:
            assert event[0]==b["actions"][t] and prior_frames[0]==b["frames"][t+1]
            events=[event]+prior_events
            frames=[b["frames"][t]]+prior_frames
        assert len(events)==steps==len(frames)-1
        yield k,status,events,frames
        prior_events,prior_frames=events,frames
