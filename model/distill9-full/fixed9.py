"""Independent fixed-window probes. Only observed wins count. No search or interpolation."""
import argparse
import time
from collections import Counter

from common9 import (OUT, DS, HASHES, LEVELS, check, keys, student, sha, save, read_json, provenance, write_once)
from merge9 import adapter
from reach4_history import Player
from reach4_infer import Driver
from reach4_core import dump
from world import digest

def trial_group(driver,split,limit):
    manifest=read_json(DS/"manifest.json")
    live=[]
    tests=[]
    for key in keys(split):
        path=LEVELS[key]["path"]
        k=min(len(path),limit)
        p=Player(key)
        for a in path[:-k]:
            assert p.play(a)=="running"
        assert digest(p.e.grid)==manifest[key]["frames"][len(path)-k]
        rec=dict(key=key,m=len(path),k=k,source=LEVELS[key]["source"],events=[])
        live.append((p,rec))
        tests.append(rec)
    while live:
        states=[p.ask() for p,r in live]
        events=driver.predict(states)
        pending=[]
        for (player,rec),event in zip(live,events,strict=True):
            status=player.play(event[0])
            rec["events"].append([*event,digest(player.e.grid)])
            if status=="running" and len(rec["events"])==rec["k"]:
                status="cutoff"
            rec["status"]=status
            if status=="running":pending.append((player,rec))
        live=pending
    eligible=[t for t in tests if t["m"]>=limit]
    return dict(cap=limit,all_n=len(tests),all_success=sum(r["status"]=="advance" for r in tests),
                exact_n=len(eligible),exact_success=sum(r["status"]=="advance" for r in eligible),
                decisions=sum(len(t["events"]) for t in tests),status=dict(Counter(t["status"] for t in tests))),tests

def run(label,split="test"):
    check()
    path=adapter(label) if label!="base" else None
    folder=OUT/"fixed"/label/split
    cfg=dict(arm=label,split=split,ids=keys(split),dataset=HASHES,model="Qwen3.5-9B",windows=[1,5,10,20],
             adapter=sha(path/"adapter_model.safetensors") if path else None,
             sources=provenance()|{"fixed9.py":sha(__file__)})
    write_once(folder/"protocol.json",cfg)
    p=student(path)
    driver=Driver(p,cap=8192,batch=32)
    start=time.monotonic()
    aggregate=[]
    for window in cfg["windows"]:
        summary=folder/f"summary{window}.json"
        log=folder/f"rollouts{window}.json.gz"
        if summary.exists():
            stats=read_json(summary)
            assert stats["rollouts"]==sha(log)
        else:
            stats,tests=trial_group(driver,split,window)
            dump(log,tests)
            stats["rollouts"]=sha(log)
            save(summary,stats)
        aggregate.append(stats)
        print("Measured window",label,window,stats,"time",round(time.monotonic()-start,2),flush=True)
    save(folder/"summary.json",dict(arm=label,windows=aggregate,protocol=sha(folder/"protocol.json")))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm")
    run(parser.parse_args().arm)
