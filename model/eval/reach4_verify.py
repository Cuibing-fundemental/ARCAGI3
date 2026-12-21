"""Replay native games independently, rebuild observable inputs and recheck all handoff scores."""
import argparse
from collections import Counter
from multiprocessing import get_context
from math import isfinite,isclose
from reach4_core import *
from reach4_history import History,Question
from world import Episode
from perception import gridmask

OUT=HERE/"reach4-study"
BASES=None
CONTROL=False


def images(raw):
    for signature,value in raw.items():
        buf=zlib.decompress(base64.b64decode(value,validate=True))
        assert len(buf)==4096 and hashlib.sha256(buf).hexdigest()==signature
    return len(raw)


def check_action(e,h,event,count):
    q=Question(e.key,e.frames,e.history,e.legal(),h)
    if CONTROL:
        from reach4_test import Repeat
        assert Repeat().predict([q])[0]==event
    a,rule,query,choice,rv,av=event
    assert all(map(isfinite,rv+av)) and len(rv)==len(q.rules) and len(av)==len(q.options)
    assert query==sha_text(q.rule_prompt)
    i=rv.index(max(rv))
    assert rule==q.rules[i] and choice==sha_text(q.decision(i))
    actions=list(q.options.values())
    sig=gridmask(e.grid)
    scores=[v-2.5*count[sig,x] for x,v in zip(actions,av,strict=True)]
    assert a==actions[scores.index(max(scores))]
    assert q.penalty==[2.5*count[sig,x] for x in actions]
    assert len(h.changes)==len(e.history)==sum(c for _,c in h.events)==len(e.frames)-1
    return a


def advance(e,h,counter,a):
    before=e.grid
    counter[gridmask(before),a]+=1
    e.play(a)
    h.update(before,a,e.grid)
    return digest(e.grid)


def prefix(name):
    b=BASES[name]
    e=Episode(name)
    h=History()
    counts=Counter()
    assert e.history==[] and digest(e.grid)==b["frames"][0] and LEVELS[name]["path"]==b["actions"]
    assert len(b["frames"])==len(b["predictions"])+1==len(b["actions"])+1
    for i,act in enumerate(b["actions"]):
        check_action(e,h,b["predictions"][i],counts)
        assert advance(e,h,counts,act)==b["frames"][i+1]
    assert e.status=="advance"
    return len(b["actions"])


def branch(r):
    name=r["key"]
    b=BASES[name]
    t=r["offset"]
    e=Episode(name)
    h=History()
    counts=Counter()
    assert r["k"]==len(b["actions"])-t and 0<=t<len(b["actions"])
    for j,a in enumerate(b["actions"][:t]):
        assert advance(e,h,counts,a)==b["frames"][j+1]
    assert r["events"][0]==b["predictions"][t] and r["events"][0][0]!=b["actions"][t]
    for event,observed in zip(r["events"],r["frames"],strict=True):
        a=check_action(e,h,event,counts)
        assert advance(e,h,counts,a)==observed
    steps=len(r["events"])
    assert 1<=steps<=r["k"]
    if e.status=="running":assert steps==r["k"] and r["status"]=="cutoff"
    else:assert r["status"]==e.status
    return steps-1


def recheck_summary(bases,index,summary):
    """Forward scan from every k. No monotonicity assumption or recurrence from the evaluator."""
    assert list(bases)==[r["key"] for r in summary["records"]]
    total=0
    for r in summary["records"]:
        name=r["key"]
        b=bases[name]
        m=len(b["actions"])
        assert r["m"]==m and len(r["attempts"])==m
        solved=[]
        for k in range(1,m+1):
            j=m-k
            while j<m and b["predictions"][j][0]==b["actions"][j]:j+=1
            if j==m:status,steps="advance",k
            else:
                node=index[name,j]
                status,steps=node["status"],len(node["events"])+j-(m-k)
            assert [k,status,steps,j]==r["attempts"][k-1]
            total+=steps
            if status=="advance":solved.append(k)
        k=max(solved,default=0)
        points=100*k/m if m<=5 else (10*k if k<5 else 100-50*(m-k)/(m-5))
        assert r["won"]==solved and r["k"]==k and isclose(r["points"],points,abs_tol=1e-9)
        assert r["contiguous"]==next((i-1 for i in range(1,m+1) if i not in solved),m)
        assert r["full"]==int(k==m) and r["nonmonotone"]==int(len(solved)!=k)
    assert total==summary["logical_decisions"]
    for src,d in summary["summary"].items():
        rows=[r for r in summary["records"] if src=="all" or r["source"]==src]
        assert d["n"]==len(rows)
        assert isclose(d["mean"],sum(r["points"] for r in rows)/len(rows),abs_tol=1e-10)
        assert d["full"]==sum(r["k"]==r["m"] for r in rows)
        assert d["starts"]==sum(r["m"] for r in rows)
        assert d["positive"]==sum(r["k"]>0 for r in rows)
    return total


def verify(stage,split,workers,pilot=False):
    global BASES,CONTROL
    CONTROL=stage=="repeat"
    path=(ROOT/"pilot"/stage) if pilot else ROOT/stage/split
    if CONTROL:
        assert not pilot and split=="test"
        path=HERE/"artifacts/reach4-study/repeat-ascending"
        cfg=dict(keys=keys(split),order="ascending",model="repeat",stage=stage,split=split,
                 scripts=proof()|source_signature(("reach4_test","reach4_repeat")))
        save(path/"protocol.json",cfg)
        summary=assemble(path)
        assert summary==read_json(OUT/"checked/repeat.json")
        save(path/"summary.json",summary)
    else:
        cfg=read_json(path/"protocol.json")
        assert cfg["stage"]==stage and cfg["split"]==split and cfg["model"]=="Qwen3.5-4B"
        assert cfg["scripts"]==proof()
        assert cfg["manifest"]==MANIFEST and cfg["trace"]=="entire" and cfg["seed"]==4711
        if stage!="base":assert sha(weight(stage)/"adapter_model.safetensors")==cfg["weights"]
        if not pilot:assert cfg["keys"]==keys(split)
    item=load(path/"prefixes.json.gz")
    BASES=blank_bases(item)
    assert cfg["order"]=="ascending"
    assert list(BASES)==cfg["keys"]
    frame_count=images(item["images"])
    assert set(item["images"])==set(h for b in BASES.values() for h in b["frames"])
    manifest={p.name:sha(p) for p in (path/"protocol.json",path/"prefixes.json.gz",path/"summary.json")}
    work=schedule(BASES)
    for k,group in enumerate(work,1):
        restore_layer(BASES,group,load(path/"parts"/f"{k:03}.json.gz"),k)
    index={}
    with get_context("fork").Pool(workers,maxtasksperchild=32) as pool:
        decisions=sum(pool.imap_unordered(prefix,BASES,chunksize=2))
        print("Checked prefix histories",stage,decisions,flush=True)
        for i,group in enumerate(work,1):
            pairs=[[n,t] for n,t in group if BASES[n]["actions"][t]!=BASES[n]["predictions"][t][0]]
            file=path/"parts"/f"{i:03}.json.gz"
            manifest["parts/"+file.name]=sha(file)
            chunk=load(file)
            frame_count+=images(chunk["images"])
            rows=chunk["trials"]
            assert chunk["k"]==i
            assert pairs==[[r["key"],r["offset"]] for r in rows]
            assert set(chunk["images"])==set(h for r in rows for h in r["frames"])
            for row in rows:index[row["key"],row["offset"]]=row
            decisions+=sum(pool.imap_unordered(branch,rows,chunksize=3))
            if i%10==0 or i==len(work):print("Verified native branches",stage,i,len(work),decisions,flush=True)
    result=read_json(path/"summary.json")
    for i,group in enumerate(work,1):
        layer=load(path/"parts"/f"{i:03}.json.gz")
        assert layer["results"]=={r["key"]:r["attempts"][i-1][1:] for r in result["records"] if r["m"]>=i}
    assert result["distinct_decisions"]==decisions and result["divergent"]==len(index)
    logical=recheck_summary(BASES,index,result)
    doc=dict(stage=stage,split=split,pilot=pilot,hashes=manifest,summary=result["summary"],
             verifier=sha(Path(__file__)),decisions=decisions,logical=logical,images=frame_count)
    save(OUT/"checked"/(("pilot-" if pilot else "")+stage+"-"+split+".json"),doc)
    print("Verified",stage,split,decisions,logical,frame_count,
          [(src,round(g["mean"],5),g["full"]) for src,g in result["summary"].items()],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("repeat",*STAGES))
    parser.add_argument("--split",choices=("test","dev"),default="test")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    cfg=parser.parse_args()
    verify(cfg.stage,cfg.split,cfg.workers,cfg.pilot)
