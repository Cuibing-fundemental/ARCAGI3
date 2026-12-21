"""Independently replay sampled actions, re-score color predicates, and check RLOO records."""
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache
from multiprocessing import get_context
import argparse
import hashlib
import math
import json
import time
import numpy as np

from world import HERE, LEVELS, DS, Episode, digest, save, read_json, keys, cache_group, group
from size9_plan import check_inputs, sha, SFT, SFT_SHA, MANIFEST, WINDOWS, EVAL, schedule
from last_history import snapshot, action_prompt, sha as text_hash
from last_reward import parse, evidence
from perception import gridmask, action_text
from weights import read as read_tensors

ROOT=HERE/"runs/last-rule9"
OUT=HERE/"size9-study"
ARMS=("sft","terminal","bonus")
EFFECTS=("moves left","moves right","moves up","moves down","gains pixels","loses pixels")
BFS_FILE=HERE/"last-study/bfs.json"


def tag(a):
    return "sft" if a=="sft" else "rl"


def folder(a):
    return ROOT if a=="sft" else ROOT/a


def evaluation(a):
    return folder(a)/"evaluation"/tag(a)


def model_path(a):
    return SFT if a=="sft" else folder(a)/"rl/final"


def file_name(n):
    return f"test-tail{n}.json" if n else "test-full.json"


def action_condition(frame,act):
    if act<4096:
        return {1:"U",2:"D",3:"L",4:"R",5:"S",7:"Z"}[act]
    y,x=divmod(act-4096,64)
    return f"click-{int(frame[y,x])}"


def holds(before,after,c,predicate):
    # Independent of the array implementation used during optimization.
    py,px=np.where(before==c)
    qy,qx=np.where(after==c)
    if predicate=="gains pixels":return len(qx)>len(px)
    if predicate=="loses pixels":return len(qx)<len(px)
    if not len(px) or not len(qx):return False
    dx=round(float(qx.mean()))-round(float(px.mean()))
    dy=round(float(qy.mean()))-round(float(py.mean()))
    return {"moves left":dx<0,"moves right":dx>0,"moves up":dy<0,"moves down":dy>0}[predicate]


@lru_cache(maxsize=48)
def others(game,split):
    frames,meta=cache_group(game)
    rows=defaultdict(list)
    for i,(k,part,t,a,_,status,_) in enumerate(meta):
        if split!=part or status!="running":continue
        assert LEVELS[k]["split"]==part and group(k)==game
        assert meta[i+1][0]==k and meta[i+1][2]==t+1
        rows[action_condition(frames[i],a)].append((k,frames[i],frames[i+1]))
    return rows


@lru_cache(maxsize=30000)
def external(key,cond,c,d):
    candidates=others(group(key),LEVELS[key]["split"])[cond]
    results=[holds(a,b,c,d) for k,a,b in candidates if k!=key]
    return sum(results),len(results)


def recompute(key,frames,history,text):
    spec=parse(text)
    if spec is None:
        return dict(parsed=False,local=[0,0],external=[0,0],reward=0.)
    cond,c,d=spec
    hit=[holds(frames[i],frames[i+1],c,d) for i in range(max(0,len(history)-9),len(history))
         if action_condition(frames[i],history[i])==cond]
    u,v=external(key,cond,c,d)
    value=(sum(hit)/len(hit))*(u/v) if hit and v>=2 else 0.
    return dict(parsed=True,local=[sum(hit),len(hit)],external=[u,v],reward=value)


def check_episode(job):
    r,split,blind=job
    key=r["key"]
    ref=LEVELS[key]
    assert ref["split"]==split
    k=r["tail"]
    expected=max(0,len(ref["path"])-k) if k else 0
    assert r["prefix"]==expected
    if split=="train":
        assert k in WINDOWS and ref["source"]=="custom" and expected>0 and not blind
    else:
        assert r["seed"]==4711 and k in EVAL
    assert r["limit"]==min(ref["budget"]-expected,k or ref["budget"])
    e=Episode(key).prefix(expected)
    assert digest(e.grid)==r["start"] and e.history==ref["path"][:expected]
    assert 0<len(r["steps"])<=r["limit"] and len(r["steps"])==len(r["notes"])
    stats=Counter()
    first=None
    for index,((a,h,raw,changed),note) in enumerate(zip(r["steps"],r["notes"],strict=True)):
        row,request=snapshot(e)
        assert text_hash(request)==note["history"]
        assert text_hash(action_prompt(row,note["rule"]))==note["decision"]
        assert a in row["options"].values() and raw in row["options"].values()
        if blind:
            assert note["rule"]=="" and note["n"]==0 and not note["stop"]
        else:
            assert 1<=note["n"]<=24
            stats["tokens"]+=note["n"]
            stats["empty"]+=int(not note["rule"])
            stats["truncated"]+=int(not note["stop"])
            grade=recompute(key,e.frames,e.history,note["rule"])
            stats["parsed"]+=int(grade["parsed"])
            stats["supported"]+=int(grade["reward"]>0)
            stats["sum_score"]+=grade["reward"]
            if split=="train":
                assert row["options"][note["letter"]]==a
                assert note["assessment"]==grade
                assert note["n"]==len(note["token_ids"])==len(note["old_rule_logp"])
                assert all(math.isfinite(p) and p<=1e-5 for p in note["old_rule_logp"]+[note["old_action_logp"]])
                assert note["token_ids"][-1] in (248046,248044) if note["stop"] else note["n"]==24
            else:
                assert "assessment" not in note and "old_action_logp" not in note
                if index==0:
                    first=grade
                    assert first==evidence(key,e.frames,e.history,note["rule"],split)
        prev=gridmask(e.grid)
        e.play(a)
        assert digest(e.grid)==h and (prev!=gridmask(e.grid))==bool(changed)
    if r["status"]=="cutoff":
        assert e.status=="running" and len(r["steps"])==r["limit"]
    else:
        assert r["status"]==e.status and e.status!="running"
    stats.update(episodes=1,steps=len(r["steps"]),wins=int(e.status=="advance"))
    return stats,first


def pool_verify(tasks,workers):
    total=Counter()
    first=[]
    with get_context("fork").Pool(workers,maxtasksperchild=36) as work:
        for s,initial in work.imap(check_episode,tasks,chunksize=5):
            total.update(s)
            first.append(initial)
    assert len(tasks)==total["episodes"]
    return dict(stats=dict(total),first=first)


def check_model(arm):
    current=model_path(arm)/"adapter_model.safetensors"
    selected=SFT/"adapter_model.safetensors"
    result=dict(sha256=sha(current))
    if arm=="sft":
        assert result["sha256"]==SFT_SHA
        return result
    last=read_json(folder(arm)/"rl/latest.json")
    assert last["adapter"]=="final" and last["sha"]==result["sha256"]
    before,after=read_tensors(selected),read_tensors(current)
    assert set(before)==set(after) and sum(v.size for v in before.values())==13860864
    diff={k:a-after[k] for k,a in before.items()}
    result.update(tensors=len(diff),changed=sum(bool(x.any()) for x in diff.values()),
                  relative_delta=math.sqrt(sum(float(v@v) for v in diff.values())/sum(float(v@v) for v in before.values())))
    assert result["changed"]>0
    return result


def check_scripts(rec):
    for name,h in rec["scripts"].items():
        assert sha(HERE/name)==h,(name,sha(HERE/name),h)


def check_returns(records,beta,k):
    n=len(records)
    wins=[int(r["status"]=="advance") for r in records]
    q=[[s["assessment"]["reward"] for s in r["notes"]] for r in records]
    assert all(0<=x<=1 for row in q for x in row)
    ret=[[w+beta*sum(row[t:])/k for t in range(k+1)] for row,w in zip(q,wins,strict=True)]
    assert all(w<=row[0]<=w+beta+1e-6 for w,row in zip(wins,ret,strict=True))
    active=0
    for j,r in enumerate(records):
        for t,note in enumerate(r["notes"]):
            for name,pos in [("rule_adv",t),("action_adv",t+1)]:
                avg=sum(row[pos] for i,row in enumerate(ret) if i!=j)/(n-1)
                assert abs(ret[j][pos]-avg-note[name])<1e-8
            active+=int(abs(note["rule_adv"])+abs(note["action_adv"])>1e-10)
    return active,sum(wins)


def verify_train(arm,workers,partial=False):
    check_inputs()
    base=folder(arm)
    protocol=read_json(base/"protocol.json")
    check_scripts(protocol)
    assert protocol["sft_sha256"]==SFT_SHA and protocol["manifest_sha256"]==MANIFEST
    params=protocol["args"]
    beta=0.0 if arm=="terminal" else .25
    assert params["bonus"]==beta and not params["smoke"] and params["replicas"]==8
    assert params["size"]=="9B" and params["precision"]=="bf16"
    assert params["seed"]==4711 and params["rule_tokens"]==24
    expected=schedule(params["seed"],params["width"])
    assert protocol["jobs"]==[[k,b] for k,b in expected]
    cert=read_json(BFS_FILE)
    for name,item in protocol["checkpoints"].items():
        assert cert[name]["same_path"] and cert[name]["length"]==item["bfs_steps"]
        assert item["native_win"] and item["native_reset"]
    log=read_json(base/"rl/log.json")
    assert [e['index'] for e in log]==list(range(1,len(log)+1))
    if not partial:
        assert len(log)==len(expected)==59
        assert read_json(base/"rl/latest.json")["log"]==log
    tasks=[]
    by_n=defaultdict(Counter)
    dataset_hash=hashlib.sha256()
    for entry,(k,block) in zip(log,expected):
        index=entry["index"]
        assert entry["k"]==k and entry["levels"]==block
        path=base/f"rl/rollouts/{index:03d}.json"
        dataset_hash.update(path.read_bytes())
        data=read_json(path)
        n=params["replicas"]
        assert len(data)==len(block)*n==entry["trajectories"]
        mix=[]
        grad=groups=wins=0
        for i,key in enumerate(block):
            group_data=data[i*n:i*n+n]
            assert all(g["tail"]==k and g["key"]==key and g["limit"]==k for g in group_data)
            assert len({g["start"] for g in group_data})==1
            assert [r["seed"] for r in group_data]==[4711+10000*index+j for j in range(n)]
            active,w=check_returns(group_data,beta,k)
            assert entry["wins"][i]==w
            if 0<w<n:mix.append(key)
            grad+=active
            groups+=int(active>0)
            wins+=w
        assert entry["grad_moves"]==grad and entry["grad_groups"]==groups and entry["success"]==wins
        assert entry["mixed"]==mix and entry["moves"]==sum(len(r["steps"]) for r in data)
        if grad:
            assert entry["combined_grad_norm"]>0 and entry["language_grad_norm"]>0
            assert entry["decision"]["token_count"]==grad
        by_n[k].update(groups=len(block),trajectories=len(data),wins=wins,mixed=len(mix),informative=groups,
                       steps=entry["moves"],grad_steps=grad,updates=int(grad>0),score=entry["rule_total"])
        tasks.extend((r,"train",False) for r in data)
    print("Checking",arm,len(tasks),"training rollouts",flush=True)
    result=pool_verify(tasks,workers)["stats"]
    for field,stat in [("wins","success"),("steps","moves"),("parsed","parsed"),("supported","supported"),("empty","empty"),("truncated","truncated")]:
        assert result.get(field,0)==sum(r[stat] for r in log)
    assert abs(result["sum_score"]-sum(r["rule_total"] for r in log))<1e-5
    result.update(windows=by_n,sha256=dataset_hash.hexdigest(),batches=len(log))
    if not partial:
        assert result["episodes"]==2736
        result["adapter"]=check_model(arm)
    save(OUT/("partial" if partial else "checked")/f"train-{arm}.json",result)
    print("Training verified",arm, {k:v for k,v in result.items() if k!="windows"},flush=True)
    return result


def verify_eval(arm,n,blind,workers):
    check_inputs()
    base=evaluation(arm)
    config=read_json(base/"config.json")
    check_scripts(config)
    assert config["sha"]==check_model(arm)["sha256"]
    mode="blind" if blind else "language"
    path=base/mode/file_name(n)
    rows=read_json(path)
    assert [r["key"] for r in rows]==keys("test") and len(rows)==177
    assert all(r["tail"]==n for r in rows)
    dest=OUT/"checked"/arm/mode/path.name
    sentinel=dict(sha256=sha(path),verifier=sha(Path(__file__)))
    if dest.exists() and read_json(dest)["hashes"]==sentinel:
        return read_json(dest)
    checked=pool_verify([(r,"test",blind) for r in rows],workers)
    checked.update(hashes=sentinel)
    save(dest,checked)
    print("Evaluation verified",arm,n,mode,checked["stats"],flush=True)
    return checked


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--train",nargs="+",choices=["terminal","bonus"])
    p.add_argument("--partial",action="store_true")
    p.add_argument("--eval",nargs="+",choices=ARMS)
    p.add_argument("--windows",nargs="+",type=int,default=list(EVAL))
    p.add_argument("--blind",action="store_true")
    p.add_argument("--workers",type=int,default=5)
    cfg=p.parse_args()
    for arm in cfg.train or []:verify_train(arm,cfg.workers,cfg.partial)
    for arm in cfg.eval or []:
        for n in cfg.windows:verify_eval(arm,n,False,cfg.workers)
        if cfg.blind:
            for n in (5,7,10):verify_eval(arm,n,True,cfg.workers)
