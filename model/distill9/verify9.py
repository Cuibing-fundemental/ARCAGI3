"""Verify saved search decisions by replaying the native environments without a model."""
import argparse
import math
from statistics import mean
from common9 import OUT, LEVELS, DS, keys, check, sha, save, read_json, HASHES
from reach4_core import load, encode_event
from reach4_history import Player
from reach4_jump import Search
from reach4_metric import score
from world import digest

def replay(trial,manifest,generated=None):
    key,k=trial["key"],trial["k"]
    path=LEVELS[key]["path"]
    p=Player(key)
    for a in path[:-k]: assert p.play(a)=="running"
    assert digest(p.e.grid)==manifest[key]["frames"][len(path)-k]
    if "prefix" in trial:
        assert trial["prefix"]==len(path)-k and trial["initial"]==digest(p.e.grid)
    assert 1<=len(trial["events"])<=k
    for event in trial["events"]:
        q=p.ask()
        assert encode_event(q,*event[4:6])==event[:-1]
        if generated is not None: assert event[3] in generated
        status=p.play(event[0])
        assert digest(p.e.grid)==event[-1]
    if status=="running":
        assert len(trial["events"])==k
        status="cutoff"
    assert trial["status"]==status
    return status=="advance"

def verify(folder):
    cfg=read_json(folder/"protocol.json")
    result=read_json(folder/"summary.json")
    assert cfg["dataset"]==HASHES and cfg["ids"]==keys(cfg["split"])
    assert result["protocol"]==sha(folder/"protocol.json")
    manifest=read_json(DS/"manifest.json")
    if "windows" in cfg:
        for row in result["windows"]:
            log=folder/f"rollouts{row['cap']}.json.gz"
            assert row["rollouts"]==sha(log)
            trials=load(log)
            assert [t["key"] for t in trials]==cfg["ids"]
            assert all(t["k"]==min(row["cap"],t["m"]) and t["m"]==len(LEVELS[t["key"]]["path"]) for t in trials)
            assert sum(replay(t,manifest) for t in trials)==row["all_success"]
            assert sum(t["status"]=="advance" and t["k"]==row["cap"] for t in trials)==row["exact_success"]
            assert sum(t["k"]==row["cap"] for t in trials)==row["exact_n"]
    else:
        log=folder/"rollouts.json.gz"
        assert result["rollouts"]==sha(log)
        data=load(log)
        trials=data["trials"]
        generated=None
        if "generations" in result:
            assert result["generations"]==sha(folder/"generations.json.gz")
            if cfg["cap"]:
                generated=load(folder/"generations.json.gz")
                assert sum(len(entry[1]) for entry in generated.values())==result["driver"]["reasoning_tokens"]
                assert sum(entry[0] for entry in generated.values())==result["driver"].get("closed",0)
                assert len(generated)==result["driver"]["move_inputs"]
                assert sum(not entry[0] for entry in generated.values())==result["driver"].get("forced_close",0)
                assert all(len(entry[1])<=cfg["cap"] for entry in generated.values())
        searches={key:Search(len(LEVELS[key]["path"])) for key in cfg["ids"]}
        wins=0
        for t in trials:
            s=searches[t["key"]]
            assert (t["k"],t["phase"])==(s.k,s.phase)
            ok=replay(t,manifest,generated)
            wins+=int(ok)
            s.record(ok)
        rows=result["records"]
        assert [r["key"] for r in rows]==cfg["ids"]
        for r in rows:
            s=searches[r["key"]]
            assert not s.k and r["trace"]==s.trace and r["k"]==s.best and r["m"]==s.m
            assert r["tested_wins"]==[k for k,phase,ok in s.trace if ok]
            assert r["points"]==score(s.m,s.best)
        assert result["starts"]==len(trials) and result["wins"]==wins
        assert result["steps"]==sum(len(t["events"]) for t in trials)
        assert result["positive"]==sum(r["k"]>0 for r in rows)
        assert result["full"]==sum(r["k"]==r["m"] for r in rows)
        assert math.isclose(result["mean"],mean(r["points"] for r in rows))
    save(folder/"verified.json",dict(native=True,summary=sha(folder/"summary.json"),verifier=sha(__file__)))
    print("Verified",folder,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arms",nargs="+")
    parser.add_argument("--fixed",action="store_true")
    parser.add_argument("--split",choices=["dev","test"],default="test")
    opt=parser.parse_args()
    check()
    for arm in opt.arms:verify(OUT/("fixed" if opt.fixed else "eval")/arm/opt.split)
