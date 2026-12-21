"""Behavioral diagnostics over the matched reference starts. No calls to a policy or solver."""
import argparse
from collections import defaultdict, Counter
from statistics import mean
import numpy as np
from reach4_core import *
from reach4_analysis import table,trusted
from reach4_verify import OUT
from reach4_history import History
from last_reward import parse,independent_counts,condition,effects
from perception import KEYS


def get_grid(images,h):
    arr=zlib.decompress(base64.b64decode(images[h],validate=True))
    return np.frombuffer(arr,dtype=np.uint8).reshape((64,64))


def compact(events):
    return json.dumps(events,ensure_ascii=True,separators=(",",":")).encode("ascii")


def token(triple):
    return hashlib.sha256(compact(triple)).hexdigest()


def moves(seq):
    return " ".join(KEYS[action] if action<4096 else f"C({action%64},{(action//64)%64})" for action in seq)


def count_switches(seq):
    return sum(left!=right for left,right in zip(seq,seq[1:]))


def independent(stage,levels,out):
    path=HERE/"artifacts/reach4-study/repeat-ascending" if stage=="repeat" else ROOT/stage/"test"
    prefix=load(path/"prefixes.json.gz")
    bases=prefix["bases"]
    grids=prefix["images"]
    earlier={n:[] for n in bases}
    labels={}
    wins=[]
    digestor=hashlib.sha256()
    digestor.update(compact(bases))
    for k,group in enumerate(schedule(bases),1):
        data=load(path/"parts"/f"{k:03}.json.gz")
        nonmatching={r["key"]:r for r in data["trials"]}
        for (name,t),event in zip(group,data["predictions"],strict=True):
            reference=bases[name]
            b=reference["actions"]
            first=event[0]
            outcome=data["results"][name]
            if first==b[t]:
                suffix=[[first,"" if stage=="repeat" else event[1],reference["frames"][t+1]]]+earlier[name]
            else:
                node=nonmatching[name]
                suffix=[[ev[0],"" if stage=="repeat" else ev[1],frame]
                        for ev,frame in zip(node["events"],node["frames"],strict=True)]
            assert len(suffix)==outcome[1]
            assert outcome==levels[name]["attempts"][k-1][1:]
            digestor.update(compact([name,k,outcome[0],suffix]))
            earlier[name]=suffix
            if outcome[0]=="advance":
                observed=[x[0] for x in suffix]
                goal=b[t:]
                assert 1<=len(observed)<=k==len(goal)
                if LEVELS[name]["source"]=="custom":assert len(observed)==k
                wins.append(dict(stage=stage,key=name,source=LEVELS[name]["source"],m=len(b),
                    prefix=t,k=k,is_max=int(levels[name]["k"]==k),executed=len(suffix),
                    saved=k-len(suffix),switches=count_switches(observed),distinct=len(set(observed)),
                    same_route=int(observed==goal),reference_switches=count_switches(goal),
                    played=moves(observed),reference=moves(goal)))
            labels[name,t]=dict(key=name,k=k,m=len(b),prefix=t,source=LEVELS[name]["source"],
                first=first,last=b[t-1] if t else None,target=b[t],
                exact=int(first==b[t]),same=int(suffix[0][2]==reference["frames"][t+1]),
                changed=int(first!=b[t-1]) if t else None,
                switch=int(b[t]!=b[t-1]) if t else None,
                options=len(event[5]),sentence=suffix[0][1],choices=len(event[4]) if stage!="repeat" else 0,
                multiple=int(len(set(b[t:]))>1),actual_multiple=int(len(set(x[0] for x in suffix))>1),
                steps=len(suffix),win=int(outcome[0]=="advance"),outcome=outcome[0],
                trace=token(suffix))
    assert len(labels)==5863
    if stage!="repeat":
        for name,ref in bases.items():
            hist=History()
            other=independent_counts(name,"train")
            g=get_grid(grids,ref["frames"][0])
            for t,action in enumerate(ref["actions"]):
                d=labels[name,t]
                post=get_grid(grids,ref["frames"][t+1])
                spec=parse(d["sentence"])
                counts=None
                if spec is not None:
                    cond,c,kind=spec
                    loc=hist.hits[cond][c,kind]
                    tot=hist.by_trigger[cond]
                    ext=other[spec]
                    n=other[cond]
                    assert 0<loc<=tot and 0<=ext<=n
                    counts=(loc,tot,ext,n)
                d["observed"]=counts[0]/counts[1] if counts else None
                d["support"]=counts[2]/counts[3] if counts and counts[3]>=2 else None
                d["score"]=d["observed"]*d["support"] if d["support"] is not None else 0.
                d["forward"]=None
                if spec is not None and condition(g,action)==spec[0] and t+1<len(ref["actions"]):
                    d["forward"]=int(spec[1:] in effects(g.tobytes(),post.tobytes()))
                hist.update(g,action,post)
                g=post
    table(out/"first"/(stage+".csv"),list(labels.values()))
    assert len(wins)==sum(len(row["won"]) for row in levels.values())
    assert sum(r["is_max"] for r in wins)==sum(bool(row["k"]) for row in levels.values())
    return labels,digestor.hexdigest(),wins


def measure(rows):
    assert rows
    available=[r for r in rows if r["prefix"]]
    switches=[r for r in available if r["switch"]]
    stays=[r for r in available if not r["switch"]]
    conditions=[r for r in rows if r.get("forward") is not None]
    winners=[r for r in rows if r["win"]]
    scored=[r for r in rows if r["choices"]>1]
    return dict(n=len(rows),exact=sum(d["exact"] for d in rows),same=sum(d["same"] for d in rows),
          switch=len(switches),switch_hit=sum(d["same"] for d in switches),
          keep=len(stays),keep_hit=sum(d["same"] for d in stays),
          temporal=len(available),repeat=sum(d["changed"]==0 for d in available),
          free=len(scored),score=mean(d["score"] for d in scored) if scored else None,
          forward=len(conditions),confirmed=sum(d["forward"] for d in conditions),
          wins=len(winners),distinct=len(set(r["key"] for r in winners)),
          multi_reference=sum(d["multiple"] for d in rows),
          multi_reference_won=sum(d["multiple"] for d in winners),
          multi_actual_won=sum(d["actual_multiple"] for d in winners),
          same_first_won=sum(d["same"] for d in winners),other_won=sum(1-d["same"] for d in winners))


def matched(left,right,selected):
    """Separate first-choice differences from changes later along the same history."""
    cells=defaultdict(Counter)
    for key in selected:
        a,b=left[key],right[key]
        assert all(a[tag]==b[tag] for tag in ("key","prefix","m","k","last","target","source","switch"))
        dr=a["sentence"]!=b["sentence"]
        da=a["first"]!=b["first"]
        group=("both" if dr and da else "rule_only" if dr else "action_only" if da else "same")
        for bucket in ("total",group):
            v=cells[bucket]
            v.update(starts=1,gain=int(b["win"]>a["win"]),loss=int(b["win"]<a["win"]),
                     both_won=int(a["win"] and b["win"]),old_same=a["same"],new_same=b["same"])
            if a["switch"] is not None:
                v.update(history=1,old_repeated=int(not a["changed"]),new_repeated=int(not b["changed"]))
            if a["switch"]:
                v.update(switch=1,old_switch_hit=a["same"],new_switch_hit=b["same"])
            if a.get("forward") is not None and b.get("forward") is not None:
                v.update(comparable_rule=1,old_supported=a["forward"],new_supported=b["forward"])
    assert sum(cells[t]["starts"] for t in ("both","rule_only","action_only","same"))==len(selected)
    return {k:dict(v) for k,v in cells.items()}


def diagnostics(dest):
    summary=read_json(dest/"results.json")
    (dest/"first").mkdir(exist_ok=True)
    all_data={}
    report={}
    signatures={}
    routes=[]
    route_stats={}
    for arm in summary["stages"]:
        levels=trusted(arm)
        data,signature,winners=independent(arm,levels,dest)
        routes.extend(winners)
        route_stats[arm]={}
        for name,group in (("every_win",winners),("highest",[q for q in winners if q["is_max"]]),
                ("above_ten",[q for q in winners if q["k"]>10]),
                ("independent",[q for q in winners if not q["prefix"]])):
            route_stats[arm][name]=dict(n=len(group),shortcut=sum(q["saved"]>0 for q in group),
                changed=sum(q["switches"]>0 for q in group),same_path=sum(q["same_route"] for q in group),
                longest_window=max((q["k"] for q in group),default=0),
                longest_execution=max((q["executed"] for q in group),default=0),
                longest_with_switch=max((q["executed"] for q in group if q["switches"]>0),default=0))
        signatures[arm]=signature
        all_data[arm]=data
        rows=list(data.values())
        subs=dict(all=rows,official=[r for r in rows if r["source"]=="official"],
                  custom=[r for r in rows if r["source"]=="custom"],
                  history=[r for r in rows if r["prefix"]],
                  early=[r for r in rows if r["k"]<=10],
                  late=[r for r in rows if r["k"]>10],
                  prior=[r for r in rows if 5<=r["k"]<=10 and r["prefix"]>0],
                  full=[r for r in rows if not r["prefix"]])
        subs.update({"k"+str(k):[r for r in rows if r["k"]==k] for k in range(1,11)})
        report[arm]={name:measure(subset) for name,subset in subs.items()}
        assert report[arm]["all"]["wins"]==summary["groups"]["all"][arm]["successful_starts"]
        assert report[arm]["prior"]["n"]==755 and report[arm]["full"]["n"]==177
        assert report[arm]["full"]["wins"]==summary["groups"]["all"][arm]["full"]
        print("Behavior",arm,report[arm]["all"],flush=True)
    changes={}
    for i,s in enumerate(summary["stages"]):
        for b in summary["stages"][:i]:
            a1,a2=all_data[b],all_data[s]
            assert set(a1)==set(a2)
            both=[k for k,r in a1.items() if r.get("forward") is not None and a2[k].get("forward") is not None]
            switches=[k for k in a1 if a1[k]["switch"]]
            changes[s+"-"+b]=dict(different_first=sum(a1[k]["first"]!=a2[k]["first"] for k in a1),
                   different_rule=sum(a1[k]["sentence"]!=a2[k]["sentence"] for k in a1),
                   gain=sum(a1[k]["win"]<a2[k]["win"] for k in a1),
                   loss=sum(a1[k]["win"]>a2[k]["win"] for k in a1),
                   changed_within_switches=sum(a1[k]["first"]!=a2[k]["first"] for k in switches),
                   both=len(both),before=sum(a1[k]["forward"] for k in both),
                   after=sum(a2[k]["forward"] for k in both))
            if b!="repeat":
                paired={}
                for tag,window in (("all",(1,225)),("one_two",(1,2)),("middle",(3,5)),
                                   ("extended",(6,10)),("long",(11,225))):
                    selected=[key for key,row in a1.items() if window[0]<=row["k"]<=window[1]]
                    paired[tag]=matched(a1,a2,selected)
                for src in ("official","custom"):
                    paired[src]=matched(a1,a2,[k for k,v in a1.items() if v["source"]==src])
                pair=changes[s+"-"+b]
                pair["paired"]=paired
                assert paired["all"]["total"]["gain"]==pair["gain"]
                assert paired["all"]["total"]["loss"]==pair["loss"]
                assert paired["all"]["total"].get("comparable_rule",0)==pair["both"]
                assert sum(paired[tag]["total"]["starts"] for tag in
                           ("one_two","middle","extended","long"))==5863
    table(dest/"wins.csv",routes)
    save(dest/"diagnostics.json",dict(stages=summary["stages"],groups=report,changes=changes,
         signatures=signatures,routes=route_stats))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    diagnostics(OUT/"partial" if args.partial else OUT)
