"""Paired held-out comparison by model size, stage and reward treatment."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from analyze import paired
from world import read_json, HERE, LEVELS, save
from size9_analysis import ARMS, WINDOWS, DISPLAY, write_csv, verified_rows
import last_analysis as four

FOUR=HERE/"last-study"
NINE=HERE/"size9-study"
MODELS=("4B","9B")
DIFF=(("bonus","terminal"),("bonus","sft"),("terminal","sft"))


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        data=list(csv.DictReader(f))
    idx={(int(r["window"]),r["key"]):r for r in data}
    assert len(idx)==len(data)
    return idx


def check_training():
    settings=[]
    for a in ("terminal","bonus"):
        dirs=[HERE/"runs"/f"last-rule{size}"/a for size in (4,9)]
        x,y=[read_json(p/"protocol.json") for p in dirs]
        assert x["manifest_sha256"]==y["manifest_sha256"]
        assert x["jobs"]==y["jobs"] and x["checkpoints"]==y["checkpoints"]
        assert all(x["scripts"][k]==y["scripts"][k] for k in ("last_agent.py","last_history.py","last_reward.py","network.py","world.py","perception.py","play.py"))
        varied={k:[x["args"][k],y["args"][k]] for k in x["args"] if x["args"][k]!=y["args"][k]}
        assert set(varied)<={"size","batch","out","resume"} and varied["size"]==["4B","9B"]
        starts=matched=0
        for b in range(1,len(x["jobs"])+1):
            left,right=[read_json(d/f"rl/rollouts/{b:03}.json") for d in dirs]
            for r,s in zip(left,right,strict=True):
                assert all(r[key]==s[key] for key in ("key","start","prefix","tail","limit","seed"))
                assert r["notes"][0]["history"]==s["notes"][0]["history"]
                matched+=1
            starts+=len(x["jobs"][b-1][1])
        assert starts==342 and matched==2736
        settings.append(dict(arm=a,starts=starts,matched=matched,options=varied))
    return settings


def metrics(group,kind="won"):
    assert group
    families=[LEVELS[r["key"]]["game"] for r in group]
    v={(m,a):[r[f"{m}_{a}_{kind}"] for r in group] for m in MODELS for a in ARMS}
    result=dict(n=len(group),families=len(set(families)),totals={},scale={},interactions={})
    for a in ARMS:
        diff=[j-i for i,j in zip(v["4B",a],v["9B",a],strict=True)]
        result["scale"][a]=paired(families,diff)
        for m in MODELS:
            result["totals"][m+"_"+a]=sum(v[m,a])
        if kind=="won":
            for name,sign in (("gained",1),("lost",-1)):
                result["scale"][a][name]=[[r["key"],r["window"]] for r,d in zip(group,diff) if d==sign]
    for after,before in DIFF:
        events={m:[i-j for i,j in zip(v[m,after],v[m,before],strict=True)] for m in MODELS}
        delta=[j-i for i,j in zip(events["4B"],events["9B"],strict=True)]
        pooled=paired(families,delta)
        pooled["gain_4B"]=sum(events["4B"])
        pooled["gain_9B"]=sum(events["9B"])
        pooled["difference"]=sum(delta)
        if kind=="won":
            pooled["changes"]=[dict(key=r["key"],window=r["window"],small=x,large=y)
                              for r,x,y in zip(group,events["4B"],events["9B"],strict=True) if x!=y]
        result["interactions"][after+"-"+before]=pooled
    return result


def compare_levels(root,dest):
    main=read_json(root/"summary.json")
    small,large=[rows(f/"levels.csv") for f in (FOUR,root)]
    output={}
    all_rows=[]
    equality=("key","window","source","length","prefix","limit","start","same_end","repeat_won")
    for k in DISPLAY:
        if str(k) not in main["windows"]:continue
        p=four.verified_rows("sft",k)[0]
        q=verified_rows("sft",k)[0]
        assert all(x["key"]==y["key"] and x["notes"][0]["history"]==y["notes"][0]["history"]
                   for x,y in zip(p,q,strict=True))
        chosen=[]
        for z in p:
            key=z["key"]
            s,l=small[k,key],large[k,key]
            assert all(s[col]==l[col] for col in equality)
            r={col:s[col] for col in equality}
            for col in ("window","length","prefix","limit","same_end","repeat_won"):r[col]=int(r[col])
            for a in ARMS:
                for size,x in zip(MODELS,(s,l)):
                    for label in ("won","steps","first_hit"):
                        r[f"{size}_{a}_{label}"]=int(x[f"{a}_{label}"])
                    for label in ("first","first_rule","blank_won","blank_first"):
                        r[f"{size}_{a}_{label}"]=x[f"{a}_{label}"]
            chosen.append(r)
        assert len(chosen)==177
        result={part:metrics([r for r in chosen if part=="all" or r["source"]==part])
                for part in ("all","custom","official")}
        if k:
            result["prefix"]=metrics([r for r in chosen if r["prefix"]])
            result["fixed"]=metrics([r for r in chosen if r["length"]>10])
        output[k]=result
        all_rows+=chosen
        print("Window",k,"paired",result["all"]["totals"],"extra RL gain",
              result["all"]["interactions"]["bonus-terminal"]["difference"],flush=True)
    assert len(all_rows)==len(large)
    write_csv(dest/"paired-levels.csv",all_rows)
    grouped={}
    if set(WINDOWS)<=set(output):
        seen=[r for r in all_rows if r["window"] in WINDOWS and r["prefix"]]
        assert len(seen)==755
        for label,part in (("all",seen),("switching",[r for r in seen if not r["same_end"]]),
                          ("constant",[r for r in seen if r["same_end"]]),
                          ("official",[r for r in seen if r["source"]=="official"]),
                          ("custom",[r for r in seen if r["source"]=="custom"])):
            grouped[label]=metrics(part)
    return output,grouped


def compare_rules(root):
    left,right=[rows(f/"first-rules.csv") for f in (FOUR,root)]
    assert len(left)==len(right)==755 and set(left)==set(right)
    features=("first_hit","score","parsed","confirmed","probe_specific","probe_confirmed","future_confirmed")
    paired_rules=[]
    for k,s in left.items():
        l=right[k]
        assert all(s[tag]==l[tag] for tag in ("key","window","prefix","expected_move","needs_switch"))
        r=dict(key=k[1],window=k[0],switch=int(s["needs_switch"]))
        for a in ARMS:
            for m,x in zip(MODELS,(s,l)):
                for kind in features:
                    r[f"{m}_{a}_{kind}"]=float(x[a+"_"+kind]) if kind=="score" else int(x[a+"_"+kind])
                r[f"{m}_{a}_probe_ok"]=int(x[a+"_probe_testable"])
        paired_rules.append(r)
    output={v:metrics(paired_rules,v) for v in features}
    for label,part in (("switch",[r for r in paired_rules if r["switch"]]),
                       ("repeat",[r for r in paired_rules if not r["switch"]])):
        output[label]=metrics(part,"first_hit")
    common=[r for r in paired_rules if all(r[f"{m}_{a}_probe_ok"] for m in MODELS for a in ARMS)]
    output["shared_probe"]=metrics(common,"probe_confirmed")
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    root=NINE/"partial" if args.partial else NINE
    out=dict(training=check_training())
    out["windows"],out["pooled"]=compare_levels(root,root)
    if out["pooled"]:out["rules"]=compare_rules(root)
    if not args.partial:
        assert len(out["windows"])==8 and out["pooled"]["all"]["n"]==755
    save(root/"scale.json",out)
    print("Saved matched comparisons",root/"scale.json")


if __name__=="__main__":
    main()
