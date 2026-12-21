"""Recompute maximum handoff results and replay signatures. Python standard library only."""
import argparse
import csv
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


def scope(row,tag):
    return (tag=="all" or row["source"]==tag or (tag=="short" and int(row["m"])<=5)
         or (tag=="medium" and 5<int(row["m"])<=10) or (tag=="long" and int(row["m"])>10))


def tables(folder,results):
    models=results["stages"]
    levels=read_rows(folder/"levels.csv")
    trials=read_rows(folder/"attempts.csv")
    windows=read_rows(folder/"windows.csv")
    assert len(levels)==177 and len(windows)==225 and len(trials)==5863
    ids=[r["key"] for r in levels]
    assert len(set(ids))==177 and Counter(r["source"] for r in levels)=={"official":87,"custom":90}
    sizes={r["key"]:int(r["m"]) for r in levels}
    assert sum(sizes.values())==5863 and max(sizes.values())==225
    expected=[(name,k) for k in range(1,226) for name in ids if sizes[name]>=k]
    assert [(r["key"],int(r["k"])) for r in trials]==expected
    mapping={key:r for key,r in zip(expected,trials)}
    best={a:Counter() for a in models}
    winlist={a:{name:[] for name in ids} for a in models}
    for k,w in enumerate(windows,1):
        ref=results["windows"][str(k)]
        assert int(w["k"])==k
        group=[(r,mapping[r["key"],k]) for r in levels if int(r["m"])>=k]
        assert len(group)==int(w["n"])
        for field,v in w.items():same(v,ref[field])
        for row,tr in group:
            assert tr["source"]==row["source"] and tr["m"]==row["m"]
            assert int(tr["prefix"])==int(row["m"])-k
        for a in models:
            winner=Counter()
            for row,tr in group:
                name=row["key"]
                status=tr[a+"_status"]
                assert status in {"advance","lost","cutoff","budget"} and 1<=int(tr[a+"_steps"])<=k
                assert int(tr[a+"_won"])==int(status=="advance")
                if status=="advance":
                    winlist[a][name].append(k)
                    best[a][name]=k
                    winner[row["source"]]+=1
            assert sum(winner.values())==int(w[a+"_wins"])
            for source in ("official","custom"):assert winner[source]==int(w[a+"_"+source])
            same(w[a+"_mean_through_k"],mean(points(sizes[n],best[a][n]) for n in ids))
    for row in levels:
        name=row["key"]
        m=sizes[name]
        for a in models:
            winners=winlist[a][name]
            longest=max(winners,default=0)
            cont=next((k-1 for k in range(1,m+1) if k not in winners),m)
            assert list(map(int,row[a+"_won"].split()))==winners
            assert longest==best[a][name]==int(row[a+"_k"])
            assert cont==int(row[a+"_contiguous"])
            assert int(row[a+"_full"])==int(m==longest)
            assert int(row[a+"_nonmonotone"])==int(longest!=cont)
            same(row[a+"_points"],points(m,longest))
            same(row[a+"_continuous_score"],points(m,cont))
    for tag,all_scores in results["groups"].items():
        sub=[r for r in levels if scope(r,tag)]
        for a,ref in all_scores.items():
            values=[int(r[a+"_k"]) for r in sub]
            assert ref["n"]==len(sub) and ref["positive"]==sum(v>0 for v in values)
            assert ref["full"]==sum(int(r[a+"_full"]) for r in sub)
            assert ref["starts"]==sum(int(r["m"]) for r in sub)
            assert ref["nonmonotone"]==sum(int(r[a+"_nonmonotone"]) for r in sub)
            assert ref["successful_starts"]==sum(len(winlist[a][r["key"]]) for r in sub)
            assert ref["first"]==sum(1 in winlist[a][r["key"]] for r in sub)
            assert ref["fifty"]==sum(float(r[a+"_points"])>=50 for r in sub)
            same(ref["mean"],mean(float(r[a+"_points"]) for r in sub))
            same(ref["continuous_mean"],mean(float(r[a+"_continuous_score"]) for r in sub))
            same(ref["avg_k"],mean(values))
        for pair,comp in results["comparisons"][tag].items():
            a,b=pair.split("-")
            same(comp["delta"],all_scores[a]["mean"]-all_scores[b]["mean"])
            assert comp["gain"]==[r["key"] for r in sub if int(r[a+"_k"])>int(r[b+"_k"])]
            assert comp["loss"]==[r["key"] for r in sub if int(r[a+"_k"])<int(r[b+"_k"])]
            assert comp["same"]==len(sub)-len(comp["gain"])-len(comp["loss"])
            assert comp["families"]==len(set(r["family"] for r in sub))
            assert 0<=comp["p"]<=1 and comp["lo"]<=comp["hi"]
    if (folder/"first10.json").is_file():
        short=read(folder/"first10.json")
        spreadsheet=read_rows(folder/"first10.csv")
        assert short["starts"]==1496==sum(min(10,x) for x in sizes.values())
        assert len(spreadsheet)==len(ids)
        for a in models:
            same(short["groups"][a]["all"]["mean"],windows[9][a+"_mean_through_k"])
            for item in spreadsheet:
                key=item["key"]
                allowed=[k for k in winlist[a][key] if k<=10]
                assert list(map(int,item[a+"_successes"].split()))==allowed
                assert int(item[a+"_max_through_10"])==max(allowed,default=0)
                same(item[a+"_points_through_10"],points(sizes[key],max(allowed,default=0)))
            for k,window in enumerate(short["windows"][a],1):
                assert window["k"]==k and window["n"]==int(windows[k-1]["n"])
                assert window["names"]==[name for name in ids if k in winlist[a][name]]
    print("Verified all tables",len(models),"conditions",len(mapping)*len(models),"trials")
    return levels,mapping,winlist

def unpack(text):
    raw=gzip.decompress(b64decode(text,validate=True))
    n=struct.unpack("<I",raw[:4])[0]
    content=json.loads(raw[4:4+n])
    start=4+n
    assert len(raw)-start==content["images"]*2048
    expand=[bytes((j>>4,j&15)) for j in range(256)]
    content["hashes"]=[digest(b"".join(expand[j] for j in raw[i:i+2048])) for i in range(start,len(raw),2048)]
    return content


def viewer(folder,results,levels,attempts,wins):
    html=(folder/"review.html").read_text(encoding="utf-8")
    def script(tag):
        block=html.split('id="'+tag+'">',1)[1].split("</script>",1)[0]
        return json.loads(block)
    top=script("header-data")
    payload=script("replays")
    del html
    diagnostic=read(folder/"diagnostics.json")
    order=list(payload)
    assert order==[r["key"] for r in levels]
    assert top["groups"]==results["groups"] and top["stages"]==results["stages"]==diagnostic["stages"]
    game={name:unpack(blob) for name,blob in payload.items()}
    prefix={}
    total_images=0
    for row,item in zip(levels,top["levels"]):
        key=item["key"]
        doc=game[key]
        assert row["key"]==key and row["source"]==item["source"] and row["family"]==item["game"]
        assert int(row["m"])==item["m"]==len(doc["actions"])==len(doc["frames"])-1
        prefix[key]=dict(actions=doc["actions"],frames=[doc["hashes"][i] for i in doc["frames"]])
        total_images+=doc["images"]
        for s in top["stages"]:
            assert item["models"][s]["won"]==wins[s][key]
            assert item["models"][s]["k"]==int(row[s+"_k"])
            same(item["models"][s]["points"],row[s+"_points"])
    paths=read_rows(folder/"paths.csv")
    summary=read(folder/"paths.json")
    raw=read(HERE/"checked/custom-options.json")
    oracle=read(HERE/"checked/custom-ceiling.json")
    assert oracle["source"]==digest((HERE/"checked/custom-options.json").read_bytes())
    assert len(paths)==len(raw["rows"])==787
    assert summary["menu"]==raw["counts"] and len(oracle["levels"])==90
    option={(r["key"],r["k"]):r for r in raw["rows"]}
    shortest={(r["key"],a["k"]):a for r in oracle["levels"] for a in r["records"]}
    assert len(shortest)==len(option)==787
    solution_count=0
    for row in paths:
        key,k=row["key"],int(row["k"])
        control=shortest[key,k]
        offers=option[key,k]
        doc=game[key]["analysis"][k-1]
        assert doc["size"]==len(offers["choices"])==int(row["options"])
        assert doc["viable"]==sum(r["path"] is not None for r in offers["choices"])==int(row["viable"])
        assert doc["example"]==control["solution"]
        if doc["example"] is not None:
            assert len(doc["example"])==k and len(control["observed"])==k+1
            solution_count+=1
        for s in top["stages"]:
            assert doc["kept"][s]==int(row[s+"_kept"])
            assert (doc["kept"][s]==k)==(k in wins[s][key])
            if doc["kept"][s]==k:assert doc["example"] is not None
    assert solution_count==oracle["counts"]["solvable"]
    print("Verified custom menu traces",len(paths),"feasible",solution_count)
    solved_records=read_rows(folder/"wins.csv")
    completed={(v["stage"],v["key"],int(v["k"])):v for v in solved_records}
    assert len(completed)==len(solved_records)==sum(results["groups"]["all"][s]["successful_starts"] for s in top["stages"])
    for s in top["stages"]:
        upstream={key:[] for key in order}
        sha=hashlib.sha256()
        sha.update(compact(prefix))
        counters=Counter()
        first_rows=read_rows(folder/"first"/(s+".csv"))
        assert len(first_rows)==len(attempts)
        for (key,k),first in zip(attempts,first_rows):
            doc=game[key]
            m=len(doc["actions"])
            status,n,h=doc["series"][s][k-1]
            assert status==attempts[key,k][s+"_status"]
            assert n==int(attempts[key,k][s+"_steps"])
            sentence=lambda index:doc["rules"][index] if index!=-1 else ""
            if isinstance(h,int):
                seq=[[doc["actions"][m-k],sentence(h),prefix[key]["frames"][m-k+1]]]+upstream[key]
            else:
                seq=[[a,sentence(r),doc["hashes"][f]] for a,r,f in h]
                assert seq[0][0]!=doc["actions"][m-k]
            assert len(seq)==n and first["key"]==key and int(first["k"])==k
            assert first["trace"]==digest(compact(seq)) and first["outcome"]==status
            assert first["sentence"]==seq[0][1] and int(first["first"])==seq[0][0]
            assert int(first["same"])==int(seq[0][2]==prefix[key]["frames"][m-k+1])
            assert int(first["exact"])==int(seq[0][0]==doc["actions"][m-k])
            if status=="advance":
                played=[entry[0] for entry in seq]
                solution=completed[s,key,k]
                assert int(solution["executed"])==n and int(solution["saved"])==k-n
                assert int(solution["prefix"])==m-k and int(solution["m"])==m
                assert int(solution["is_max"])==int(k==max(wins[s][key]))
                assert int(solution["distinct"])==len(set(played))
                ref=doc["actions"][m-k:]
                assert int(solution["same_route"])==int(played==ref)
                for field,code,actions in (("played","switches",played),("reference","reference_switches",ref)):
                    assert int(solution[code])==sum(actions[j]!=actions[j-1] for j in range(1,len(actions)))
                    assert solution[field].split()==["_UDLRS_Z"[a] if a<4096 else f"C({a&63},{(a>>6)&63})" for a in actions]
            else:assert (s,key,k) not in completed
            sha.update(compact([key,k,status,seq]))
            counters.update(logical=n,successes=int(status=="advance"),same=int(first["same"]),exact=int(first["exact"]))
            upstream[key]=seq
        assert sha.hexdigest()==diagnostic["signatures"][s]
        stats=diagnostic["groups"][s]["all"]
        assert counters["successes"]==stats["wins"]==results["groups"]["all"][s]["successful_starts"]
        assert counters["same"]==stats["same"] and counters["exact"]==stats["exact"]
        checked=read(HERE/"checked"/(s+"-test.json"))
        native=read(HERE/"checked"/(s+"-native.json"))
        assert native["logical"]==checked["logical"]==counters["logical"]
        assert native["signature"]==sha.hexdigest() and native["trials"]==sum(len(r["actions"]) for r in prefix.values())
        assert native["statuses"]["advance"]==counters["successes"]
        assert native["actions"]==counters["logical"]+sum(sum(range(len(r["actions"]))) for r in prefix.values())
        assert native["observation_checks"]==native["actions"]+native["trials"]
        assert 0<checked["decisions"]<=checked["logical"]
        assert len([p for p in checked["hashes"] if p.startswith("parts/")])==225
        for scope in ("all","official","custom"):
            for field,v in checked["summary"][scope].items():assert results["groups"][scope][s][field]==v
        print("Verified archive",s,"actions",counters["logical"],"wins",counters["successes"],"signature",sha.hexdigest())
    print("Verified native observation hashes",total_images)


def verify_cases():
    data=read(HERE/"checked/cases.json")
    summary=read(HERE/"first10.json")
    assert set(data)=={"cn04-c-01","s5i5-c-02","tr87-official-l05","sb26-c-03"}
    for key,stage in data.items():
        assert stage["tuned"]["steps"][0]["frame"]==stage["rl"]["steps"][0]["frame"]
        assert stage["tuned"]["status"]!=stage["rl"]["status"]
        for name,trial in stage.items():
            assert trial["k"]==len(trial["states"]) and trial["status"]==trial["states"][-1]
            for k,ending in enumerate(trial["states"],1):
                assert (key in summary["windows"][name][k-1]["names"])==(ending=="advance")
            records=trial["steps"]
            assert len(records)<=trial["k"]
            for i,obs in enumerate(records):
                if i:assert obs["frame"]==records[i-1]["after"]
                chosen=obs["rule_logits"].index(max(obs["rule_logits"]))
                assert obs["choices"][chosen]==obs["rule"] and chosen==obs["selected"]
                net=[x-pen for x,pen in zip(obs["logits"],obs["penalty"],strict=True)]
                assert list(obs["options"].values())[net.index(max(net))]==obs["action"]
                move=obs["action"]
                if move>=4096:assert obs["xy"]==[move%64,(move//64)%64]
    print("Verified paired case records",len(data))


def policy_swap():
    report=read(HERE/"swap.json")
    rows=read_rows(HERE/"swap.csv")
    assert len(rows)==1496 and digest((HERE/"swap.csv").read_bytes())==report["table"]
    phases=["tuned","rl_rule","rl_move","rl"]
    assert report["arms"]==phases and len(report["files"])==20
    assert report["protocol"]["limit"]==10 and report["protocol"]["order"]=="ascending"
    assert report["protocol"]["model"]=="Qwen3.5-4B"
    tenth=read(HERE/"first10.json")
    levels=read_rows(HERE/"first10.csv")
    names=[r["key"] for r in levels]
    limit={r["key"]:int(r["m"]) for r in levels}
    expect=[(k,n) for k in range(1,11) for n in names if limit[n]>=k]
    assert [(int(r["k"]),r["key"]) for r in rows]==expect
    by={r["key"]:r["source"] for r in levels}
    for r in rows:
        key,k=r["key"],int(r["k"])
        assert r["source"]==by[key] and int(r["m"])==limit[key]
        assert r["tuned_sentence"]==r["rl_move_sentence"] and r["rl_sentence"]==r["rl_rule_sentence"]
        if r["tuned_sentence"]==r["rl_sentence"]:
            assert r["tuned_first"]==r["rl_rule_first"] and r["rl_first"]==r["rl_move_first"]
        for v in phases:
            assert 1<=int(r[v+"_steps"])<=k and int(r[v+"_won"]) in (0,1)
            if v in ("tuned","rl"):
                assert int(r[v+"_won"])==int(key in tenth["windows"][v][k-1]["names"])
    for v in phases:
        hits=Counter()
        won=Counter()
        reached=Counter()
        for r in rows:
            k=int(r["k"])
            if int(r[v+"_won"]):
                reached[r["key"]]=k
                hits[k]+=1
                won[r["key"]]+=1
        stats=report["metrics"][v]
        for record in stats["windows"]:
            assert record["wins"]==hits[record["k"]]
            assert record["n"]==sum(m>=record["k"] for m in limit.values())
        for source in ("all","official","custom"):
            sub=[n for n in names if source in ("all",by[n])]
            data=stats[source]
            same(data["mean"],mean(points(limit[n],reached[n]) for n in sub))
            assert data["positive"]==sum(reached[n]>0 for n in sub)
            assert data["full"]==sum(reached[n]==limit[n] for n in sub)
            assert data["successful_starts"]==sum(won[n] for n in sub)
        if v in ("rl_rule","rl_move"):
            d=report["checked"][v]
            assert d["steps"]==sum(int(r[v+"_steps"]) for r in rows)
            assert d["rule_cache"]+d["single_rule"]+d["new_rule_queries"]==d["steps"]
            assert d["move_cache"]+d["new_move_queries"]==d["steps"]
    p,x,y,q=(report["metrics"][v]["all"]["mean"] for v in phases)
    same(q-p,report["paired"]["joint"]["delta"])
    same((x-p+q-y)/2,report["paired"]["rule_average"]["delta"])
    same((y-p+q-x)/2,report["paired"]["move_average"]["delta"])
    same(q-x-y+p,report["paired"]["interaction"]["delta"])
    print("Verified policy crossings",len(rows),phases)


def bonus_training():
    doc=read(HERE/"checked/bonus-training.json")
    cfg=doc["protocol"]
    assert cfg["maximum"]==2 and cfg["coefficient"]==.25
    assert cfg["comparison"]==read(HERE/"checked/training.json")["rl"]["adapter"]["selection"]["sha256"]
    regular=[r for r in read_rows(HERE/"feedback.csv") if int(r["k"])<=2]
    assert len(regular)==len(doc["groups"])==460
    m={r["key"]:int(r["m"]) for r in regular}
    best=Counter()
    stats=Counter()
    for old,r in zip(regular,doc["groups"],strict=True):
        name,k=r["key"],r["k"]
        assert old["key"]==name and int(old["k"])==k and r["prior"]==best[name]
        assert len(r["wins"])==len(r["support"])==len(r["advantages"])==6
        extra=(points(m[name],k)-points(m[name],best[name]))/10
        same(extra,r["extra"])
        rewards=[x*extra+.25*b for x,b in zip(r["wins"],r["support"],strict=True)]
        assert set(r["wins"])<={0,1} and all(0<=v<=1 for v in r["support"])
        for i,v in enumerate(r["advantages"]):
            same(v,(6*rewards[i]-sum(rewards))/5)
        if any(r["wins"]):best[name]=k
        mixed=len(set(r["wins"]))==2
        varied=max(r["support"])-min(r["support"])>1e-10
        active=max(rewards)-min(rewards)>1e-10
        stats.update(groups=1,episodes=6,mixed=int(mixed),support_varied=int(varied),wins=sum(r["wins"]),
            active=int(active),only_rule=int(active and not mixed),all_failed_active=int(active and not any(r["wins"])))
    assert all(doc["counts"][k]==v for k,v in stats.items())
    assert doc["counts"]["batches"]==59 and 0<doc["counts"]["updates"]<=59
    assert doc["adapter"]["changed"]>0 and doc["adapter"]["selection"]["tag"]=="through-2"
    print("Verified matched rule reward",dict(stats))


def credit_training():
    original=read(HERE/"checked/first-credit.json")
    analytic=original["groups"]
    measurement=read_rows(HERE/"feedback.csv")
    assert len(analytic)==len(measurement)==1744
    counters=Counter()
    for x,b in zip(analytic,measurement,strict=True):
        k=x["k"]
        assert x["key"]==b["key"] and k==int(b["k"])
        assert len(x["wins"])==len(x["continued"])==len(x["actions"])==6
        assert sum(x["wins"])==int(b["wins"])
        if k==1:assert x["wins"]==x["continued"]
        mixed=len(set(x["wins"]))>1
        extra=len(set(x["continued"]))>1 and not any(x["wins"])
        if k>=5:
            counters.update(groups=1,terminal_mixed=int(mixed),new_when_failed=int(extra))
    for k,v in counters.items():assert original["from_five"][k]==v
    print("Verified first-action diagnostic",dict(counters))
    file=HERE/"checked/credit-training.json"
    if not file.is_file():return
    doc=read(file)
    cfg=doc["protocol"]
    assert cfg["strength"]==.5 and cfg["continue_after"]==2 and cfg["checkpoints"]==[5,10]
    assert cfg["parent"]==read(HERE/"checked/training.json")["rl"]["adapter"]["selection"]["sha256"]
    refs=[r for r in measurement if int(r["k"])>2]
    assert len(refs)==len(doc["groups"])==1284
    best=Counter()
    for r in measurement:
        if int(r["k"])<=2 and int(r["wins"]):best[r["key"]]=int(r["k"])
    stats=Counter()
    for v,a in zip(doc["groups"],refs,strict=True):
        key=v["key"]
        assert v["k"]==int(a["k"]) and v["m"]==int(a["m"]) and key==a["key"]
        assert len(v["wins"])==len(v["advantages"])==6 and set(v["wins"])<={0,1}
        assert v["prior"]==best[key]
        mixed=len(set(v["wins"]))>1
        extra=len(set(v["continued"]))>1
        if any(v["wins"]):
            assert len(v["continued"])==0
            amt=(points(v["m"],v["k"])-points(v["m"],v["prior"]))/10
            values=[amt*u for u in v["wins"]]
            best[key]=v["k"]
        else:
            assert len(v["continued"])==6 and set(v["continued"])<={0,1}
            values=[.5*u for u in v["continued"]]
        for j,value in enumerate(v["advantages"]):same(value,(6*values[j]-sum(values))/5)
        stats.update(groups=1,episodes=6,wins=sum(v["wins"]),first_only=int(extra),mixed=int(mixed))
    assert all(doc["counts"][f]==z for f,z in stats.items())
    assert doc["counts"]["batches"]==len(doc["files"])==165 and doc["adapter"]["changed"]>0
    choice=doc["adapter"]["selection"]
    assert choice["choice"]==max(range(2),key=lambda j:(choice["candidates"][j]["validation"],-j))
    assert choice["sha256"]==choice["candidates"][choice["choice"]]["sha256"]
    print("Verified first-action training",dict(stats))


def training_streams(results):
    tags=("rl","seedb","seedc")
    schedule=None
    used=set()
    weights=set()
    metadata={}
    parent=read(HERE.parent/"runs/reach4/training/tuned/selection.json")["sha256"]
    for i,tag in enumerate(tags):
        if tag not in results["stages"]:continue
        f=HERE/f"checked/{tag}-stream.json"
        d=read(f)
        assert d["stage"]==tag and d["parent"]==parent and d["schedule_seed"]==4711
        assert d["sample_seed"]==4711+i*10000000 and len(d["batches"])==59
        assert d["verifier"]==digest((HERE.parent/"reach4_check_seeds.py").read_bytes())
        metadata[tag]=digest(f.read_bytes())
        root=HERE.parent/"runs/reach4/training"/tag
        log=read(root/"log.json")
        assert d["log"]==digest((root/"log.json").read_bytes())
        assert read(root/"protocol.json")["seed"]==d["sample_seed"]
        if tag!="rl":
            assert len(log)==59
            stream=read(root/"stream.json")
            assert stream["script"]==digest((HERE.parent/"reach4_seeds.py").read_bytes())
            assert stream["sample_seed"]==d["sample_seed"] and stream["train_through"]==2
        sel=read(root/"selection.json")
        assert sel==d["adapter"]["selection"] and sel["tag"]=="through-2"
        assert sel["sha256"] not in weights and d["adapter"]["changed"]>0
        assert sel["sha256"]==read(HERE.parent/"runs/reach4"/tag/"test/protocol.json")["weights"]
        weights.add(sel["sha256"])
        sequence=[]
        best=Counter()
        counts=Counter()
        for g in d["groups"]:
            name,k,m,b,j=(g[x] for x in ("key","k","m","batch","within"))
            assert g["prior"]==best[name] and 1<=k<=2 and k<=m
            assert log[b-1]["k"]==k and log[b-1]["names"][j]==name
            sequence.append((name,m,k,b,j))
            start=d["sample_seed"]+b*10000+100*j
            assert g["first_seed"]==start and len(g["wins"])==len(g["advantages"])==6
            summ=sum(g["wins"])
            reward=(points(m,k)-points(m,best[name]))/10
            for rep,flag in enumerate(g["wins"]):
                assert flag in (0,1) and start+rep not in used
                used.add(start+rep)
                same(g["advantages"][rep],reward*(flag-(summ-flag)/5))
            counts.update(groups=1,episodes=6,wins=summ,mixed=int(0<summ<6))
            if summ:best[name]=k
        stats=d["summary"]
        assert counts["groups"]==460 and counts["episodes"]==2760
        assert all(counts[key]==stats[key] for key in counts)
        assert stats["batches"]==59 and stats["updates"]==sum(x["norm"]>0 for x in log[:59])
        assert stats["actions"]==sum(x["actions"] for x in log[:59])
        if schedule is None:schedule=sequence
        assert schedule==sequence
        print("Verified matched stream",tag,stats["wins"],stats["updates"])
    if len(weights)!=3:return
    data=read(HERE/"streams.json")
    assert data["evidence"]==metadata and data["arms"]==list(tags)
    assert data["verifier"]==digest((HERE.parent/"reach4_streams.py").read_bytes())
    assert data["level_table"]==digest((HERE/"streams.csv").read_bytes())
    rows=read_rows(HERE/"streams.csv")
    assert len(rows)==177 and len(used)==3*2760
    for r,t in zip(rows,read_rows(HERE/"levels.csv"),strict=True):
        assert r["key"]==t["key"] and r["source"]==t["source"]
        assert r["reference"]=="tuned" and r["family"]==t["family"]
        a=float(t["tuned_points"])
        values=[float(t[s+"_points"]) for s in tags]
        same(float(r["before"]),a)
        same(float(r["after"]),mean(values))
        same(float(r["delta"]),mean(values)-a)
        for s,v in zip(tags,values,strict=True):same(float(r[s]),v)
        assert int(r["improved"])==sum(v>a for v in values)
        assert int(r["regressed"])==sum(v<a for v in values)
        assert int(r["full"])==sum(int(t[s+"_full"]) for s in tags)
        assert int(r["any_success"])==sum(v>0 for v in values)
    for group,v in data["groups"].items():
        subset=[r for r in rows if group=="all" or r["source"]==group]
        assert len(subset)==v["n"]
        scores=[mean(float(r[s]) for r in subset) for s in tags]
        for old,new in zip(scores,v["scores"],strict=True):same(old,new)
        same(mean(scores),v["mean"])
        same(stdev(scores),v["sd"])
        same(v["reference"],mean(float(r["before"]) for r in subset))
        same(v["delta"],v["mean"]-v["reference"])
        same(v["delta"],v["family_paired"]["delta"])
        assert v["all_higher"]==sum(int(r["improved"])==3 for r in subset)
        assert v["all_lower"]==sum(int(r["regressed"])==3 for r in subset)
        assert v["full_all"]==[r["key"] for r in subset if int(r["full"])==3]
        assert v["full_some"]==[r["key"] for r in subset if 0<int(r["full"])<3]
    print("Verified three-stream means and sample variation",data["groups"]["all"]["mean"])


def resolve_sensitivity(early=False):
    entry=HERE/"sensitivity.py"
    args=sys.argv
    try:
        sys.argv=[str(entry),"--check"]+(["--early"] if early else [])
        runpy.run_path(str(entry))["main"]()
    finally:
        sys.argv=args


def chronology(root,results):
    stamps=read(root/"order.json")
    order=read_rows(root/"order.csv")
    phases=[s for s in results["stages"] if s!="repeat"]
    assert stamps["stages"]==phases and stamps["verified"]==len(order)==225*len(phases)
    assert all(len(d)==64 for d in stamps["logs"].values())
    for s in phases:
        rows=[r for r in order if r["stage"]==s]
        assert list(map(lambda r:int(r["k"]),rows))==list(range(1,226))
        total=Counter()
        lines=Counter()
        for r in rows:
            w=results["windows"][r["k"]]
            name=r["log"]
            assert name in stamps["logs"] and int(r["log_line"])>lines[name]
            lines[name]=int(r["log_line"])
            assert int(r["eligible"])==w["n"] and int(r["wins"])==w[s+"_wins"]
            assert abs(float(r["lower_bound"])-w[s+"_mean_through_k"])<5.1e-7
            total.update(starts=int(r["eligible"]),decisions=int(r["decisions"]))
            assert total["starts"]==int(r["starts"])
            assert int(r["batches"])>0 and int(r["padded"])>=int(r["tokens"])>0
        assert total["decisions"]==read(HERE/"checked"/(s+"-test.json"))["decisions"]
        assert total["starts"]==5863
    print("Verified ascending order",phases)


def feedback(report):
    folder=HERE
    detail=read(folder/"feedback.json")
    file=folder/"feedback.csv"
    assert digest(file.read_bytes())==detail["table_sha256"]
    records=read_rows(file)
    assert len(records)==1744
    best=Counter()
    orders=Counter()
    for item in records:
        key=item["key"]
        k,m,prior,n,w=(int(item[field]) for field in ("k","m","previous_best","replicas","wins"))
        assert 1<=k<=min(10,m) and n==6 and 0<=w<=n
        assert orders[key]+1==k and prior==best[key]
        orders[key]=k
        gain=(points(m,k)-points(m,prior))/10
        same(item["gain_if_solved"],gain)
        same(item["sum_abs_advantage"],2*gain*w*(n-w)/(n-1))
        if w:best[key]=k
        assert item["group"]==("failed" if w==0 else "saturated" if w==n else "mixed")
        assert 1<=int(item["distinct_first_rules"])<=int(item["first_rule_options"])<=3
        assert 1<=int(item["distinct_first_moves"])<=int(item["distinct_trajectories"])<=6
    assert len(orders)==234
    for source in ("all","official","custom"):
        for cohort in ("eligible","matched"):
            groups=[r for r in records if (source=="all" or r["source"]==source)
                and (cohort=="eligible" or int(r["m"])>=10)]
            for k,v in enumerate(detail[source][cohort],1):
                sub=[r for r in groups if int(r["k"])==k]
                if cohort=="matched":assert {r["key"] for r in sub}=={r["key"] for r in groups}
                assert len(sub)==v["groups"] and v["trials"]==6*len(sub) and v["k"]==k
                for flag in ("mixed","saturated","failed"):
                    assert v[flag]==sum(r["group"]==flag for r in sub)
                for field,entry in (("variable_rules","distinct_first_rules"),
                        ("variable_actions","distinct_first_moves"),("variable_trajectories","distinct_trajectories")):
                    assert v[field]==sum(int(r[entry])>1 for r in sub)
                assert v["variable_without_win"]==sum(int(r["distinct_trajectories"])>1 and r["wins"]=="0" for r in sub)
                assert v["wins"]==sum(int(r["wins"]) for r in sub)
                assert v["steps"]==sum(int(r["actions"]) for r in sub)
                same(v["mass"],sum(float(r["sum_abs_advantage"]) for r in sub))
                if cohort=="eligible" and source=="all":
                    x=report["rl"]["windows"][str(k)]
                    assert x["successes"]==v["wins"]
                    for name in ("groups","trials","steps","mixed"):assert x[name]==v[name]
    print("Verified training groups",len(records),"matched",detail["all"]["matched"][0]["groups"])


def lineage(report):
    data=read(HERE/"checked/lineage.json")
    target=HERE/"lineage.csv"
    assert digest(target.read_bytes())==data["table_sha256"]
    rows=read_rows(target)
    assert len(rows)==len({r["key"] for r in rows})==453
    assert all(int(r["through_10"])==min(int(r["m"]),10) for r in rows)
    assert all(int(r["matched"])==int(int(r["m"])>=10) for r in rows)
    assert set(data["intersection"].values())=={0}
    for split,expected in (("train",234),("dev",42),("test",177)):
        subset=[r for r in rows if r["split"]==split]
        assert len(subset)==expected
        for tag in ("all","official","custom"):
            sample=[r for r in subset if tag in ("all",r["source"])]
            vals=data["groups"][split][tag]
            assert len(sample)==vals["levels"] and len({r["family"] for r in sample})==vals["families"]
            for field in ("m","through_10","matched","move","rule","last_five","last_one","equivalent","skipped"):
                assert vals[field]==sum(int(r[field]) for r in sample)
            if split=="train":
                assert vals["m"]==vals["move"]+vals["skipped"]
            else:assert not vals["move"] and not vals["rule"]
    t=data["groups"]["train"]["all"]
    stats=report["sft"]["stats"]
    assert t["move"]==stats["actions"] and t["rule"]==stats["rules"] and t["skipped"]==stats["not_in_menu"]
    assert t["last_five"]==stats["close"] and t["last_one"]==stats["last"]
    assert t["through_10"]==report["rl"]["total"]["groups"]
    assert {(r["key"],r["source"],r["m"]) for r in rows if r["split"]=="test"}=={
        (r["key"],r["source"],r["m"]) for r in read_rows(HERE/"first10.csv")}
    print("Verified split and supervision counts",len(rows),t["move"]+t["rule"])


def training():
    report=read(HERE/"checked/training.json")
    lineage(report)
    feedback(report)
    total=report["rl"]["total"]
    assert total["groups"]==1744 and total["trials"]==10464 and total["batches"]==224
    assert 0<total["updates"]<=total["batches"]
    assert list(report["rl"]["windows"])==[str(x) for x in range(1,11)]
    for field,v in total.items():
        assert sum(x[field] for x in report["rl"]["windows"].values())==v
    for name in ("sft","rl"):
        adapter=report[name]["adapter"]
        assert adapter["trainable"]==10469376 and adapter["changed"]>0
        choice=adapter["selection"]
        candidates=choice["candidates"]
        index=max(range(len(candidates)),key=lambda i:(candidates[i]["validation"],-i))
        assert choice["choice"]==index and candidates[index]["sha256"]==choice["sha256"]
    print("Verified training ledger",total["updates"],"updates",total["successes"],"successful episodes")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    root=HERE/"partial" if args.partial else HERE
    data=read(root/"results.json")
    levels,mapping,wins=tables(root,data)
    viewer(root,data,levels,mapping,wins)
    if "rl" in data["stages"]:
        training()
        verify_cases()
    if not args.partial:
        resolve_sensitivity(True)
        resolve_sensitivity()
        if (HERE/"swap.json").is_file():policy_swap()
        if (HERE/"checked/bonus-training.json").is_file():bonus_training()
        if (HERE/"checked/first-credit.json").is_file():credit_training()
        if (HERE/"checked/rl-stream.json").is_file():training_streams(data)
        if (HERE/"tex/scores.tex").is_file():
            runpy.run_path(str(HERE/"report_values.py"))["emit"](True)
    if not args.partial or (root/"order.json").exists():chronology(root,data)
    if (root/"budget.csv").exists():runpy.run_path(str(HERE/"budget.py"))["run"](True,args.partial)
    print("All checks passed")
