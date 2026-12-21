"""Check the adaptive search, actual histories, implicit successes and training evidence offline."""
import argparse
import csv
import zlib
from itertools import combinations
from collections import defaultdict
import json
import re
import struct
import sys
import runpy
import gzip
import hashlib
from base64 import b64decode
from collections import Counter
from math import isclose
from statistics import mean,stdev
from pathlib import Path

HERE=Path(__file__).resolve().parent


def compact(x):
    return json.dumps(x,ensure_ascii=True,separators=(",",":")).encode("ascii")


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as h:
        return list(csv.DictReader(h))


def points(m,k):
    assert 0<=k<=m and m>=1
    if min(5,m)==m:return 100*k/m
    return min(10*k,50)+max(0,k-5)*50/(m-5)


def same(a,b):
    assert isclose(float(a),float(b),rel_tol=0.,abs_tol=1.e-8),(a,b)


def unpack(text):
    raw=gzip.decompress(b64decode(text,validate=True))
    n=struct.unpack("<I",raw[:4])[0]
    content=json.loads(raw[4:4+n])
    start=4+n
    assert len(raw)-start==content["images"]*2048
    expand=[bytes((j>>4,j&15)) for j in range(256)]
    content["hashes"]=[digest(b"".join(expand[j] for j in raw[i:i+2048])) for i in range(start,len(raw),2048)]
    return content


ROOT=HERE.parent
RUNS=ROOT/"runs/reach4"
JUMP=RUNS/"jump"
CHECKS=HERE/"checked"


def order(m,events):
    """Reconstruct the requested list without invoking the scheduler under test."""
    table={r["k"]:r["status"]=="advance" for r in events}
    assert len(events)==len(table)
    probes=[]
    def test(k,phase):
        assert 1<=k<=m and k in table
        probes.append([k,phase,int(table[k])])
        return table[k]
    k=0
    if test(1,"initial"):
        k=1
        while k<m:
            next_k=min(k+5,m)
            if test(next_k,"jump"):
                k=next_k
            else:
                while k+1<next_k:
                    if not test(k+1,"linear"):break
                    k+=1
                break
    assert probes==[[r["k"],r["phase"],int(r["status"]=="advance")] for r in events]
    assert k==max([0]+[j for j,flag in table.items() if flag])
    assert [r["round"] for r in events]==list(range(1,len(events)+1))
    return k,probes


def raw(folder,summary,trace):
    data=read(folder/summary)
    assert data["rollouts"]==digest((folder/trace).read_bytes())
    archive=json.loads(gzip.decompress((folder/trace).read_bytes()))
    for h,encoded in archive["images"].items():
        grid=zlib.decompress(b64decode(encoded,validate=True))
        assert len(grid)==4096 and digest(grid)==h and max(grid)<16
    keys=list(archive["bases"])
    assert len(keys)==data["levels"]==len(data["records"])
    tasks=defaultdict(list)
    frames=set()
    by_round=defaultdict(list)
    for t in archive["trials"]:
        ref=archive["bases"][t["key"]]
        assert t["prefix"]==ref["m"]-t["k"] and 1<=len(t["events"])<=t["k"]
        assert t["initial"]==ref["frames"][t["prefix"]]
        assert t["status"] in ("cutoff","advance","lost","budget")
        if t["status"]=="cutoff":assert len(t["events"])==t["k"]
        for act,sentence,rule_input,action_input,rl,al,h in t["events"]:
            assert 1<=act<=8191 and len(rl)<=3 and len(al)>=1 and sentence
            assert len(rule_input)==len(action_input)==len(h)==64
            frames.add(h)
        tasks[t["key"]].append(t)
        by_round[t["round"]].append(t)
    assert list(tasks)==keys and list(by_round)==list(range(1,len(data["rounds"])+1))
    for row in data["rounds"]:
        li=by_round[row["round"]]
        assert [r["key"] for r in li]==[nm for nm in keys if len(tasks[nm])>=row["round"]]
        assert row["queries"]==len(li) and row["wins"]==sum(t["status"]=="advance" for t in li)
        assert row["steps"]==sum(len(t["events"]) for t in li)
        assert row["probes"]==[t["k"] for t in li]
    assert data["starts"]==len(archive["trials"])
    assert data["steps"]==sum(len(t["events"]) for t in archive["trials"])
    assert data["wins"]==sum(t["status"]=="advance" for t in archive["trials"])
    for key,row in zip(keys,data["records"],strict=True):
        ref=archive["bases"][key]
        m=ref["m"]
        frames.update(ref["frames"])
        assert key==row["key"] and row["m"]==len(ref["frames"])==m==len(ref["actions"])+1
        k,probes=order(m,tasks[key])
        assert row["trace"]==probes and row["k"]==k
        assert row["tested_wins"]==[v[0] for v in probes if v[2]]
        same(row["points"],points(m,k))
    assert set(archive["images"])==frames
    assert data["full"]==sum(r["k"]==r["m"] for r in data["records"])
    assert data["positive"]==sum(r["k"]>0 for r in data["records"])
    same(data["mean"],mean(r["points"] for r in data["records"]))
    same(data["avg_k"],mean(r["k"] for r in data["records"]))
    return data,archive,tasks


def validation(tag):
    folder=RUNS/"training"/tag
    d=read(CHECKS/f"{tag}-validation.json")
    test=read(JUMP/tag/"test/protocol.json")
    sel=read(folder/"selection.json")
    assert d["selection"]==sel and test["weights"]==[sel["sha256"]]*2
    assert d["verifier"]==digest((ROOT/"reach4_jump_training_check.py").read_bytes())
    assert d["protocol"]==read(folder/"jump.json")
    assert d["protocol"]["runner"]==digest((ROOT/"reach4_jump_train.py").read_bytes())
    assert d["protocol"]["search"]==digest((ROOT/"reach4_jump.py").read_bytes())
    for item in sel["candidates"]:
        place=folder/item["tag"]
        data,archive,contacts=raw(place,"development.json","validation.json.gz")
        assert data["strategy"]=="1,+5,+1" and data["levels"]==42
        assert list(contacts)==read(folder/"protocol.json")["development"]
        assert item["validation"]==[data["mean"],data["wins"],data["full"]]
        check=d["checks"][item["tag"]]
        assert check["summary"]==digest((place/"development.json").read_bytes())
        assert check["trace"]==data["rollouts"] and check["counts"]["trials"]==data["starts"]
    choice=max(range(len(sel["candidates"])),key=lambda i:(sel["candidates"][i]["validation"],-i))
    assert choice==sel["choice"] and sel["sha256"]==sel["candidates"][choice]["sha256"]
    print("Verified adaptive validation",tag,sel["tag"])


def viewer(results):
    html=(HERE/"review.html").read_text(encoding="utf-8")
    def part(name):
        return json.loads(html.split('id="'+name+'">',1)[1].split("</script>",1)[0])
    meta=part("header-data")
    packed=part("replays")
    assert meta["stages"]==results["stages"] and meta["groups"]==results["groups"]
    assert meta["extra"]==results["extra"] and meta["paired"]==results["comparisons"]
    levels={r["key"]:r for r in meta["levels"]}
    boards={key:unpack(blob) for key,blob in packed.items()}
    assert len(boards)==177 and list(boards)==list(levels)
    print("Decoded original viewer frames",sum(x["images"] for x in boards.values()))
    return levels,boards

def verify_queries(stage,tasks,archive,rows,labels):
    moves={1:"U",2:"D",3:"L",4:"R",5:"S",7:"Z"}
    def token(x):
        return moves[x] if x<4096 else f"({x%64},{x//64%64})"
    assert len(labels)==177
    assert len(rows)==len(archive["trials"])
    firsts={r["key"]:r for r in labels}
    assert list(firsts)==list(tasks)
    for number,(t,q) in enumerate(zip(archive["trials"],rows),1):
        key,k=t["key"],t["k"]
        ref=archive["bases"][key]
        events=t["events"]
        first=events[0]
        won=t["status"]=="advance"
        best=max((i["k"] for i in tasks[key] if i["status"]=="advance"),default=0)
        target=int(firsts[key]["target"]) if k==1 else ref["actions"][t["prefix"]]
        switch=int(ref["actions"][t["prefix"]-1]!=target) if t["prefix"] else ""
        fields=dict(stage=stage,key=key,m=ref["m"],source=ref["source"],family=ref["family"],
                    sequence=number,round=t["round"],phase=t["phase"],k=k,prefix=t["prefix"],
                    status=t["status"],won=int(won),steps=len(events),saved=k-len(events) if won else "",
                    best=int(k==best),first=first[0],target=target,exact=int(first[0]==target),switch=switch,
                    actions=" ".join(token(ev[0]) for ev in events),
                    sentence=first[1] if stage!="repeat" else "",choices=len(first[4]) if stage!="repeat" else 0)
        assert q=={n:str(v) for n,v in fields.items()},(q,fields)
        if k==1:
            r=firsts[key]
            assert all(q[x]==r[x] for x in ("stage","key","m","source","family","target","first","won","exact","switch","sentence"))
            assert r["count"]==q["choices"]
            assert r["previous"]==(str(ref["actions"][-1]) if ref["actions"] else "")
            if r["scored"]=="1":
                assert int(r["count"])>1 and 0<=float(r["support"])<=1
                assert r["best_supported"] in ("0","1")
            else:
                assert r["scored"]=="0" and r["best_supported"]==r["support"]==""
    return firsts


def verify_stage(tag,results,levels,boards,tab,queries,firsts,training):
    folder=JUMP/tag/"test"
    proof=CHECKS/f"{tag}-test.json"
    assert results["checks"][tag]==digest(proof.read_bytes())
    verified=read(proof)
    assert verified["stage"]==tag
    assert verified["verifier"]==digest((ROOT/"reach4_jump_check.py").read_bytes())
    for file,expected in verified["files"].items():
        assert digest((folder/file).read_bytes())==expected
    cfg=read(folder/"protocol.json")
    assert cfg["arm"]==tag and cfg["split"]=="test" and cfg["ids"]==list(levels)
    assert cfg["first"]==1 and cfg["stride"]==5 and cfg["clamp"]
    assert cfg["scripts"]["reach4_jump"]==digest((ROOT/"reach4_jump.py").read_bytes())
    assert cfg["model"]==("repeat" if tag=="repeat" else "Qwen3.5-4B")
    names={"rl_rule":["rl","tuned"],"rl_move":["tuned","rl"]}.get(tag,[tag,tag])
    assert cfg["actors"]==names
    for who,h in zip(names,cfg["weights"],strict=True):
        if who in ("repeat","base"):
            assert h is None
        elif who in ("old","sft"):
            assert h and len(h)==64
        else:
            assert h==read(RUNS/"training"/who/"selection.json")["sha256"]
    if tag in training:validation(tag)
    data,archive,tasks=raw(folder,"summary.json","rollouts.json.gz")
    assert data["protocol"]==verified["files"]["protocol.json"]
    assert list(tasks)==cfg["ids"]
    for a,b in (("trials","starts"),("steps","steps"),("wins","wins")):
        assert verified["counts"][a]==data[b]
    assert verified["counts"]["images"]==len(archive["images"])
    labels=verify_queries(tag,tasks,archive,queries,firsts)
    records={r["key"]:r for r in data["records"]}
    for key,r in records.items():
        ref=archive["bases"][key]
        brief=levels[key]
        row=tab[key]
        assert brief["m"]==ref["m"]==int(row["m"])
        assert brief["source"]==ref["source"]==row["source"]==r["source"]
        assert row["family"]==ref["family"]
        assert brief["models"][tag]==dict(k=r["k"],points=r["points"],full=int(r["k"]==r["m"]),
                                         trace=r["trace"],won=r["tested_wins"])
        same(row[tag+"_points"],r["points"])
        assert int(row[tag+"_k"])==r["k"]
        assert row[tag+"_trace"]==" ".join(str(k)+("+" if ok else "-") for k,phase,ok in r["trace"])
        expected=[i for i in range(1,r["k"]+1) if i not in r["tested_wins"]]
        assert list(map(int,row[tag+"_assumed"].split()))==expected
        bd=boards[key]
        assert ref["actions"]==bd["actions"] and [bd["hashes"][i] for i in bd["frames"]]==ref["frames"]
        episodes=bd["series"][tag]
        assert set(map(int,episodes))=={t["k"] for t in tasks[key]}
        for t in tasks[key]:
            status,events=episodes[str(t["k"])]
            assert status==t["status"]
            for child,ev in zip(events,t["events"],strict=True):
                a,i,j=child
                assert a==ev[0] and bd["hashes"][j]==ev[-1]
                if tag=="repeat":
                    assert i==-1
                else:
                    assert i>=0 and bd["rules"][i]==ev[1]
    print("Verified",tag,"episodes",data["starts"],"steps",data["steps"],"score",round(data["mean"],6))
    return records,labels

def verify_group(ledger,first,ids,rows,group,diag,tag,source):
    records=[ledger[key] for key in ids]
    k=[r["k"] for r in records]
    q=[first[key] for key in ids]
    same(group["mean"],mean(r["points"] for r in records))
    same(group["avg_k"],mean(k))
    full=[r["key"] for r in records if r["m"]==r["k"]]
    assert group["independent"]==full and group["full"]==len(full)
    assert group["n"]==len(ids) and group["positive"]==len(ids)-k.count(0)
    assert group["fifty"]==sum(r["points"]>=50 for r in records)
    assert group["max_k"]==max(k) and group["hist"]==dict(Counter(map(str,k)))
    assert group["max_probe"]==max(t[0] for r in records for t in r["trace"])
    assert group["eligible"]==sum(r["m"] for r in records)
    assert group["queries"]==sum(len(r["trace"]) for r in records)
    assert group["openings"]==sum(any(z[0]==r["m"] for z in r["trace"]) for r in records)
    assert group["observed_wins"]==sum(len(r["tested_wins"]) for r in records)
    assert group["implied_wins"]==sum(k)-group["observed_wins"]
    judged=[r for r in q if int(r["scored"])]
    assert diag["n"]==len(ids) and diag["rule_n"]==len(judged)
    assert diag["rule_hits"]==sum(int(r["best_supported"]) for r in judged)
    assert diag["won"]==group["positive"] and diag["exact"]==sum(int(r["exact"]) for r in q)
    if judged:
        same(diag["support"],mean(float(r["support"]) for r in judged))
    else:
        assert diag["support"] is None
    for label,flag in (("switch","1"),("stay","0")):
        part=[r for r in q if r["switch"]==flag]
        assert diag[label+"_n"]==len(part) and diag[label+"_wins"]==sum(int(r["won"]) for r in part)
    assert len(rows)==max(r["m"] for r in records)
    for j,row in enumerate(rows,1):
        assert row["stage"]==tag and row["group"]==source and int(row["k"])==j
        eligible=[r for r in records if r["m"]>=j]
        reached=[r["key"] for r in eligible if r["k"]>=j]
        measured=[r["key"] for r in eligible if j in r["tested_wins"]]
        failed=[r["key"] for r in eligible if any(z[0]==j and not z[2] for z in r["trace"])]
        implied=[n for n in reached if n not in measured]
        assert not set(reached)&set(failed)
        assert row["won_names"].split()==measured and row["assumed_names"].split()==implied
        assert row["failed_names"].split()==failed
        values=dict(n=len(eligible),reached=len(reached),queried=len(measured)+len(failed),
                    observed_wins=len(measured),assumed_wins=len(implied),observed_failures=len(failed),
                    untested_above=len(eligible)-len(reached)-len(failed))
        for x,v in values.items():assert int(row[x])==v


def verify_pairs(results,source,ids,books,levels):
    pairs=results["comparisons"][source]
    families=Counter(levels[x]["family"] for x in ids)
    assert len(pairs)==len(books)*(len(books)-1)//2
    for a,b in combinations(books,2):
        stats=pairs[b+"-"+a]
        assert stats["n"]==len(ids) and stats["families"]==len(families)
        val={n:books[b][n]["points"]-books[a][n]["points"] for n in ids}
        same(stats["delta"],mean(val.values()))
        assert stats["lo"]<=stats["hi"] and 0<=stats["p"]<=1
        effects=[sum(d for n,d in val.items() if levels[n]["family"]==fam) for fam in families]
        assert stats["up"]==sum(d>1.e-12 for d in effects)
        assert stats["down"]==sum(d< -1.e-12 for d in effects)
        assert stats["gain"]==[n for n in ids if val[n]>0]
        assert stats["loss"]==[n for n in ids if val[n]<0]
        assert stats["same"]==sum(v==0 for v in val.values())
        for tag,x,y in (("new_full",b,a),("lost_full",a,b)):
            assert stats[tag]==[n for n in ids if books[x][n]["k"]==levels[n]["m"]>books[y][n]["k"]]
        for j in (1,3,5,7,10):
            old={n for n in ids if books[a][n]["k"]>=j}
            new={n for n in ids if books[b][n]["k"]>=j}
            assert stats["by_window"][str(j)]==dict(gains=sorted(new-old),losses=sorted(old-new),shared=len(old&new))
        prev=0
        for j in (2,5,10,225):
            def total(stage):
                return mean(points(levels[n]["m"],min(j,books[stage][n]["k"])) for n in ids)
            now=total(b)-total(a)
            same(stats["contributions"][str(j)],now-prev)
            prev=now
        same(prev,stats["delta"])
    extra=results["extra"][source]
    if "cross" in extra:
        x=extra["cross"]
        d=lambda arm:results["groups"][source][arm]["mean"]
        start,rule,move,end=map(d,("tuned","rl_rule","rl_move","rl"))
        same(x["rule"]["delta"],((rule-start)+(end-move))/2)
        same(x["move"]["delta"],((move-start)+(end-rule))/2)
        same(x["joint"]["delta"],end-start)
        same(x["interaction"]["delta"],end+start-rule-move)
    if "streams" in extra:
        stream=extra["streams"]
        assert stream["arms"]==["rl","seedb","seedc"]
        values=[results["groups"][source][arm]["mean"] for arm in stream["arms"]]
        assert stream["scores"]==values
        same(stream["mean"],mean(values))
        same(stream["sd"],stdev(values))
        same(stream["paired"]["delta"],mean(values)-results["groups"][source]["tuned"]["mean"])
        changes=[[books[arm][n]["k"]-books["tuned"][n]["k"] for arm in stream["arms"]] for n in ids]
        assert stream["all_up"]==sum(min(t)>0 for t in changes)
        assert stream["all_down"]==sum(max(t)<0 for t in changes)

def check():
    if not __debug__:raise RuntimeError("Disable Python optimization to run assertions.")
    results=read(HERE/"results.json")
    stages=results["stages"]
    assert stages==["repeat","base","sft","old","tuned","rl","rl_rule","rl_move","bonus","credit","seedb","seedc"][:len(stages)]
    assert results["analyzer"]==digest((ROOT/"reach4_jump_report.py").read_bytes())
    for name,h in results["outputs"].items():assert h==digest((HERE/name).read_bytes())
    levels,boards=viewer(results)
    rows=read_rows(HERE/"levels.csv")
    tab={r["key"]:r for r in rows}
    assert len(rows)==len(tab)==177 and list(tab)==list(levels)
    labels=read_rows(HERE/"first.csv")
    queries=read_rows(HERE/"queries.csv")
    thresholds=read_rows(HERE/"windows.csv")
    assert all(set(r["stage"] for r in rows)==set(stages) for rows in (labels,queries,thresholds))
    assert {r["group"] for r in thresholds}=={"official","custom","all"}
    books={}
    firsts={}
    for tag in stages:
        trials=[r for r in queries if r["stage"]==tag]
        lab=[r for r in labels if r["stage"]==tag]
        books[tag],firsts[tag]=verify_stage(tag,results,levels,boards,tab,trials,lab,("bonus","credit","seedb","seedc"))
        assert [r["target"] for r in lab]==[firsts[stages[0]][n]["target"] for n in levels]
    for scope,expected in (("all",177),("official",87),("custom",90)):
        ids=[n for n,r in tab.items() if scope=="all" or r["source"]==scope]
        assert len(ids)==expected
        for tag in stages:
            group=results["groups"][scope][tag]
            window=[r for r in thresholds if r["stage"]==tag and r["group"]==scope]
            diag=results["diagnostics"][scope][tag]
            verify_group(books[tag],firsts[tag],ids,window,group,diag,tag,scope)
            subset=[r for r in queries if r["stage"]==tag and r["key"] in ids]
            assert group["steps"]==sum(int(r["steps"]) for r in subset)
        verify_pairs(results,scope,ids,books,{key:dict(item,m=int(item["m"])) for key,item in tab.items()})
    runpy.run_path(str(HERE/"verify_training.py"))["verify"]()
    runpy.run_path(str(HERE/"report_values.py"))["emit"](True)
    print("Verified offline",len(stages),"conditions",len(queries),"adaptive trials",
          sum(int(q["steps"]) for q in queries),"decisions")


if __name__=="__main__":check()
