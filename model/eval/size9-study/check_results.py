"""Check the portable experiment results using only the Python standard library."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent/"runs/last-rule9"
ARMS=("sft","terminal","bonus")
BUDGETS=(3,5,6,7,8,9,10,0)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def load_csv(name):
    with (OUT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def signature(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verified(arm,k,mode):
    stage="sft" if arm=="sft" else "rl"
    parent=ROOT if arm=="sft" else ROOT/arm
    name=f"test-tail{k}.json" if k else "test-full.json"
    f=parent/"evaluation"/stage/mode/name
    evidence=read(OUT/"checked"/arm/mode/name)
    assert signature(f)==evidence["hashes"]["sha256"]
    assert signature(OUT.parent/"size9_verify.py")==evidence["hashes"]["verifier"]
    reports=read(f)
    assert sum(g["status"]=="advance" for g in reports)==evidence["stats"]["wins"]
    assert all(len(r["steps"])==len(r["notes"])<=r["limit"] for r in reports)
    assert len(reports)==len({r["key"] for r in reports})==177
    return reports


def check_evaluation(result,levels):
    decisions=examples=0
    for k in BUDGETS:
        window=result["windows"][str(k)]
        pairs=[r for r in levels if int(r["window"])==k]
        assert len(pairs)==177
        for arm in ARMS:
            traces=verified(arm,k,"language")
            for i,(r,g) in enumerate(zip(pairs,traces,strict=True)):
                assert r["key"]==g["key"] and r["start"]==g["start"] and int(r["prefix"])==g["prefix"]
                assert int(r[arm+"_won"])==int(g["status"]=="advance")
                assert r[arm+"_first_rule"]==g["notes"][0]["rule"]
                assert int(r[arm+"_steps"])==len(g["steps"])
                decisions+=len(g["steps"])
                examples+=1
            for source in ("all","custom","official"):
                use=[r for r in pairs if source=="all" or r["source"]==source]
                assert len(use)==window[source]["n"]
                assert sum(int(r[arm+"_won"]) for r in use)==window[source][arm]
            if k:
                real=[r for r in pairs if int(r["prefix"])>0]
                assert len(real)==window["prefix"]["all"]["n"]
                assert sum(int(r[arm+"_won"]) for r in real)==window["prefix"]["all"][arm]
            if k in (5,7,10):
                blank=verified(arm,k,"blind")
                assert all(g["start"]==r["start"] and int(g["status"]=="advance")==int(r[arm+"_blank_won"]) for r,g in zip(pairs,blank,strict=True))
                assert all(not s["rule"] for r in blank for s in r["notes"])
                assert sum(g["status"]=="advance" for g in blank)==window["blank"][arm]["without"]
                decisions+=sum(len(g["steps"]) for g in blank)
                examples+=len(blank)
        for lhs,rhs in (("bonus","terminal"),("bonus","sft"),("terminal","sft")):
            test=window[lhs+"-"+rhs]
            for key,sgn in (("new",1),("lost",-1)):
                names=[r["key"] for r in pairs if int(r[lhs+"_won"])-int(r[rhs+"_won"])==sgn]
                assert names==test[key]
    assert examples==5841
    print("Evaluation episodes",examples,"executed moves",decisions)


def check_training(result):
    for arm in ARMS[1:]:
        directory=ROOT/arm/"rl"
        entries=read(directory/"log.json")
        assert len(entries)==59
        st=result["training"][arm]
        stats=Counter()
        sha=hashlib.sha256()
        for i,entry in enumerate(entries,1):
            path=directory/"rollouts"/f"{i:03d}.json"
            sha.update(path.read_bytes())
            block=read(path)
            assert len(block)==8*len(entry["levels"])
            stats["episodes"]+=len(block)
            stats["wins"]+=sum(g["status"]=="advance" for g in block)
            stats["steps"]+=sum(len(g["steps"]) for g in block)
            stats["effective"]+=sum(any(abs(s["rule_adv"])+abs(s["action_adv"])>1e-10
                for g in block[j:j+8] for s in g["notes"]) for j in range(0,len(block),8))
            stats["updates"]+=int(entry.get("combined_grad_norm",0)>0)
        assert sha.hexdigest()==st["sha256"]
        assert all(st[k]==v for k,v in stats.items())
        print("Training",arm,dict(stats))


def check_rules(result,levels):
    table=load_csv("first-rules.csv")
    first={(row["key"],row["window"]):row for row in levels if 5<=int(row["window"])<=10 and int(row["prefix"])>0}
    assert len(first)==len(table)==755
    assert {(r["key"],r["window"]) for r in table}==set(first)
    for arm in ARMS:
        summary=result["rules"]["all"][arm]
        get=lambda r,key:int(r[arm+"_"+key])
        for row in table:
            assert row[arm+"_text"]==first[row["key"],row["window"]][arm+"_first_rule"]
            h,n,e,m=(get(row,key) for key in ("history_hit","history_n","other_hit","other_n"))
            q=(h/n)*(e/m) if n and m>=2 else 0
            assert abs(q-float(row[arm+"_score"]))<1e-10
            assert int(n>0 and m>=2 and h*2>n and e*2>m)==get(row,"confirmed")
            assert int(get(row,"probe_hit")*2>get(row,"probe_n"))==get(row,"probe_confirmed")
        for metric in ("first_hit","confirmed","parsed","testable","probe_confirmed","probe_testable","probe_specific"):
            assert summary[metric]==sum(get(row,metric) for row in table)
    print("Paired first-step checks",len(table),"per model")


def check_frozen():
    results=read(OUT/"frozen.json")
    rows=load_csv("paired-prompts.csv")
    focal=load_csv("divergences.csv")
    assert len(rows)==755 and len(focal)==results["pivotal"]["n"]
    assert sum(int(r["same_sentence"]) for r in focal)==results["pivotal"]["same"]
    assert sum(int(r["reproduced"]) for r in focal)==results["pivotal"]["matched"]
    assert len(set(r["same_input_id"] for r in focal))==results["pivotal"]["unique"]
    for a in ARMS:
        f=read(ROOT/"frozen"/(a+".json"))
        assert f["meta"]["script"]==signature(OUT.parent/"size9_flip.py")
        assert f["meta"]["inputs"]==results["inputs_sha256"]
        assert len(f["logits"]["first"])==len(rows)
        assert len(f["logits"]["pivotal"])==len(focal)
        subset=[r for r in rows if r["verified_variant"]]
        assert len(subset)==results["all"]["verified"]
        for r in subset:
            true=r["verified_variant"]
            false="opposite" if true=="bonus" else "bonus"
            assert r[a+"_confirmed_hit"]==r[a+"_"+true+"_hit"]
            assert r[a+"_refuted_hit"]==r[a+"_"+false+"_hit"]
            assert int(r[a+"_changed"])==int(r[a+"_"+true]!=r[a+"_"+false])
        for key in ("confirmed_hit","refuted_hit","changed","blank_hit"):
            assert sum(int(r[a+"_"+key]) for r in subset)==results["all"][a]["tested"][key]
    print("Frozen interventions",len(rows),"pivotal instances",len(focal))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Run without optimization")
    result=read(OUT/"summary.json")
    levels=load_csv("levels.csv")
    assert len(levels)==1416
    check_training(result)
    check_evaluation(result,levels)
    check_rules(result,levels)
    check_frozen()
    print("All portable result checks passed.")
