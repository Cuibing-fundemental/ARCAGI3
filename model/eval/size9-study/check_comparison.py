"""Portable checks of the six-policy comparison. Uses only the Python standard library."""
import csv
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from hashlib import sha256

NINE=Path(__file__).resolve().parent
FOUR=NINE.parent/"last-study"
SIZES=("4B","9B")
ARMS=("sft","terminal","bonus")
BUDGETS=(0,3,5,6,7,8,9,10)


def table(f):
    with f.open(encoding="utf-8-sig",newline="") as reader:
        rows=list(csv.DictReader(reader))
    index={(int(r["window"]),r["key"]):r for r in rows}
    assert len(index)==len(rows)
    return index


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_group(labeled,stats):
    assert len(labeled)==stats["n"] and labeled
    for arm in ARMS:
        sizes={}
        for size in SIZES:
            col=size+"_"+arm
            sizes[size]=sum(int(r[col+"_won"]) for r in labeled)
            assert sizes[size]==stats["totals"][col]
        difference=sizes["9B"]-sizes["4B"]
        assert math.isclose(stats["scale"][arm]["delta"],difference/len(labeled),abs_tol=1e-10)
        for label,d in (("gained",1),("lost",-1)):
            actual=[[r["key"],int(r["window"])] for r in labeled if int(r["9B_"+arm+"_won"])-int(r["4B_"+arm+"_won"])==d]
            assert sorted(stats["scale"][arm][label])==sorted(actual)
    for label,rec in stats["interactions"].items():
        x,y=label.split("-")
        moves=[]
        for size in SIZES:
            change=sum(int(r[size+"_"+x+"_won"])-int(r[size+"_"+y+"_won"]) for r in labeled)
            assert rec["gain_"+size]==change
            moves.append(change)
        assert moves[1]-moves[0]==rec["difference"]
        assert math.isclose(rec["difference"]/len(labeled),rec["delta"],abs_tol=1e-10)


def check_levels():
    reference=read(NINE/"scale.json")
    pairs=table(NINE/"paired-levels.csv")
    assert len(pairs)==1416
    for size,folder in zip(SIZES,(FOUR,NINE)):
        levels=table(folder/"levels.csv")
        assert set(levels)==set(pairs)
        for key,rec in pairs.items():
            item=levels[key]
            for f in ("source","start","length","limit","prefix","same_end"):assert item[f]==rec[f]
            for arm in ARMS:
                for field in ("won","steps","first_hit","first","first_rule","blank_won","blank_first"):
                    assert item[arm+"_"+field]==rec[size+"_"+arm+"_"+field]
    for k in BUDGETS:
        rows=[r for (n,_),r in pairs.items() if n==k]
        assert len(rows)==177
        section=reference["windows"][str(k)]
        scopes={"all":rows,"official":[r for r in rows if r["source"]=="official"],
                "custom":[r for r in rows if r["source"]=="custom"]}
        if k:
            scopes["prefix"]=[r for r in rows if int(r["prefix"])>0]
            scopes["fixed"]=[r for r in rows if int(r["length"])>10]
        for tag,data in scopes.items():check_group(data,section[tag])
    strict=[r for (k,_),r in pairs.items() if k>=5 and int(r["prefix"])>0]
    assert len(strict)==755
    check_group(strict,reference["pooled"]["all"])
    for group,part in (("official",[r for r in strict if r["source"]=="official"]),
                       ("custom",[r for r in strict if r["source"]=="custom"]),
                       ("constant",[r for r in strict if r["same_end"]=="1"]),
                       ("switching",[r for r in strict if r["same_end"]=="0"])):
        check_group(part,reference["pooled"][group])
    print("Matched level and window pairs",len(pairs),"nonempty training-range handoffs",len(strict))


def check_example():
    evidence=read(NINE/"checked/example.json")
    assert (evidence["key"],evidence["trial"])==("ar25-a-07",17)
    for d in evidence["groups"]:
        f=NINE.parent/d["source"]
        assert f.resolve().is_relative_to((NINE.parent/"runs/last-rule9").resolve())
        assert sha256(f.read_bytes()).hexdigest()==d["sha"]
        t=read(f)[evidence["trial"]-1]
        assert t["key"]==evidence["key"] and t["prefix"]==2
        assert t["start"]==d["start"]==evidence["frames"][-1]["frame"]
        assert t["status"]=="cutoff" and t["steps"][0][0]==5
        assert t["notes"][0]["assessment"]["reward"]==1
        assert t["notes"][0]["rule"]=="After D, color 11 loses pixels."
        assert d["actions"]==[s[0] for s in t["steps"]]
    for i,r in enumerate(evidence["frames"]):
        f=NINE/"tex/figures"/r["figure"]
        assert sha256(f.read_bytes()).hexdigest()==r["sha"]
        assert r["values"]==[136-i*4,64-i*4,72]
    assert all(evidence["counts_after_action"][str(k)]<128 for k in range(1,6))
    print("Presentation case checked",evidence["key"])


def check_handoff_notes():
    grouped={k:[] for k in ARMS}
    base=NINE.parent/"runs"/"last-rule9"
    for arm in ARMS:
        stage="sft" if arm=="sft" else "rl"
        root=base if arm=="sft" else base/arm
        folder=root/"evaluation"/stage
        for k in range(5,11):
            docs=read(folder/"language"/f"test-tail{k}.json")
            grouped[arm].extend((k,t["key"],t["status"]=="advance",len({s[0] for s in t["steps"]}))
                                 for t in docs if t["prefix"]>0)
            if k in (5,7,10) and arm=="bonus":
                blank=read(folder/"blind"/f"test-tail{k}.json")
                assert all((x["key"],x["status"]=="advance")==(y["key"],y["status"]=="advance")
                           for x,y in zip(docs,blank,strict=True))
        assert len(grouped[arm])==755
        wins=[r for r in grouped[arm] if r[2]]
        assert len(wins)==37 and len({r[1] for r in wins})==14 and all(r[3]==1 for r in wins)
        assert [r[:3] for r in grouped[arm]]==[r[:3] for r in grouped["sft"]]
    print("Identical 9B handoff wins, all single-action continuations",len(wins))
    counts=Counter()
    for index in range(1,60):
        left,right=[read(base/arm/"rl"/"rollouts"/("%03d.json"%index)) for arm in ARMS[1:]]
        for t,u in zip(left,right,strict=True):
            assert (t["key"],t["prefix"],t["seed"],t["start"])==(u["key"],u["prefix"],u["seed"],u["start"])
            assert t["notes"][0]["history"]==u["notes"][0]["history"]
            if index==1:
                assert u["steps"]==t["steps"] and [m["rule"] for m in t["notes"]]==[m["rule"] for m in u["notes"]]
            counts["episodes"]+=1
            counts["changed"]+=int([s[0] for s in t["steps"]]!=[s[0] for s in u["steps"]])
            counts["new"]+=int(t["status"]!="advance" and u["status"]=="advance")
            counts["lost"]+=int(u["status"]!="advance" and t["status"]=="advance")
    assert dict(counts)==dict(episodes=2736,changed=748,new=2,lost=1)
    print("Paired 9B training episodes",dict(counts))


def check_paths():
    proof=NINE/"checked/optimal-actions.json"
    inputs=read(proof)
    report=read(NINE/"paths.json")
    assert report["proof"]==sha256(proof.read_bytes()).hexdigest()
    assert inputs["proof"]==sha256((FOUR/"bfs.json").read_bytes()).hexdigest()
    cases={(r["window"],r["key"]):r for r in inputs["rows"]}
    paths=table(NINE/"paths.csv")
    levels=table(NINE/"paired-levels.csv")
    assert len(paths)==241 and set(cases)==set(paths)
    count=Counter()
    for p,r in paths.items():
        c=cases[p]
        assert int(r["prefix"])==c["prefix"]==int(levels[p]["prefix"])>0
        assert c["start"]==levels[p]["start"] and levels[p]["source"]=="custom"
        options={o["a"]:o for o in c["actions"]}
        count["total"]+=len(options)
        positives=sum(o["suffix"] is not None for o in options.values())
        assert all(o["suffix"] is None or len(o["suffix"])==p[0]-1 for o in options.values())
        count["alternative"]+=int(any(o["suffix"] is not None and not o["reference"] for o in options.values()))
        count["missing_optimal"]+=int(not positives)
        count["several"]+=int(positives>1)
        assert len(options)==int(r["n_options"]) and positives==int(r["n_optimal"])
    for f in ("total","missing_optimal","alternative","several"):
        assert count[f]==inputs["report"][f]
    assert sum(r["replayed"] for r in inputs["stats"].values())==sum(int(r["n_optimal"]) for r in paths.values())
    for size in SIZES:
        for arm in ARMS:
            name=size+"_"+arm
            directory=NINE.parent/"runs"/("last-rule"+size[0])
            stage="sft" if arm=="sft" else "rl"
            folder=(directory if arm=="sft" else directory/arm)/"evaluation"/stage/"language"
            first={}
            for k in range(5,11):
                for trace in read(folder/("test-tail%d.json"%k)):
                    if (k,trace["key"]) in paths:first[k,trace["key"]]=trace["steps"][0][0]
            for p,r in paths.items():
                get=lambda f:int(r[name+"_"+f])
                assert first[p]==get("action")
                action=next(o for o in cases[p]["actions"] if o["a"]==first[p])
                assert get("reference")==action["reference"]==int(levels[p][name+"_first_hit"])
                assert get("opt1")==int(action["suffix"] is not None)
                d=get("kept")
                assert 0<=d<=p[0] and len(r[name+"_witness"].split())==(p[0]-d if d else 0)
                for depth in (1,2,3):assert get("opt"+str(depth))==int(d>=depth)
                assert int(d==p[0])==get("won")==int(levels[p][name+"_won"])
            for tag,section in report["groups"].items():
                subset=[r for p,r in paths.items() if tag=="all" or str(p[0])==tag or
                        (tag=="multiple" and int(r["n_optimal"])>1) or
                        (tag=="single" and int(r["n_optimal"])==1) or
                        (tag=="none" and int(r["n_optimal"])==0)]
                assert len(subset)==section["n"]
                for f in ("reference","opt1","opt2","opt3","kept","won"):
                    assert sum(int(r[name+"_"+f]) for r in subset)==section["agents"][name][f]
    print("Independent custom path checks",len(paths),"per policy")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without optimization")
    for folder in (FOUR,NINE):
        subprocess.run([sys.executable,"-B",str(folder/"check_results.py")],check=True)
    check_levels()
    check_paths()
    check_example()
    check_handoff_notes()
    print("All six-policy comparison checks passed.")
