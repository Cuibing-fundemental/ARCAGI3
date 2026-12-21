"""Derive all paired results from independent verified traces. No model inference."""
import argparse
import csv
import hashlib
from collections import Counter
from functools import lru_cache

from analyze import paired
from size9_verify import (
    ARMS, OUT, HERE, WINDOWS, DS, LEVELS, read_json, save, sha, keys,
    file_name, evaluation, folder, check_inputs, parse, action_condition, holds, model_path, check_scripts,
)
from world import cache_group, group
from perception import action_text
from last_branches import verified as checked_starts

CONTRAST=(("terminal","sft"),("bonus","sft"),("bonus","terminal"))
DISPLAY=(3,5,6,7,8,9,10,0)
IDS=keys("test")
LABEL=read_json(DS/"labels_test.json")
EXPECTED={(r["key"],r["t"]):r for r in LABEL}
STATES={(r["key"],r["t"]):r for r in read_json(DS/"actions_test.json")}


def write_csv(dest,rows):
    with dest.open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def file_hash(p):
    return sha(p)


def wins(r):
    return int(r["status"]=="advance")


def scalar(x):
    return sum(x)/len(x) if x else None


def split_score(rows):
    totals={}
    for src in ("all","official","custom"):
        data=[e for e in rows if src=="all" or e["source"]==src]
        totals[src]={"n":len(data)}
        for arm in ARMS:
            totals[src][arm]=sum(e[arm+"_won"] for e in data)
    return totals


def paired_diff(rows,a,b):
    return paired([LEVELS[x["key"]]["game"] for x in rows],[x[a]-x[b] for x in rows])


def contrasts(rows):
    stats=split_score(rows)
    for aft,prev in CONTRAST:
        p=paired_diff(rows,aft+"_won",prev+"_won")
        p.update(new=[r["key"] for r in rows if r[aft+"_won"]>r[prev+"_won"]],
                 lost=[r["key"] for r in rows if r[aft+"_won"]<r[prev+"_won"]])
        assert len(p["new"])-len(p["lost"])==stats["all"][aft]-stats["all"][prev]
        stats[aft+"-"+prev]=p
    return stats


@lru_cache(maxsize=48)
def reference(name):
    frames,meta=cache_group(name)
    return frames,{(k,t):i for i,(k,part,t,*_) in enumerate(meta) if part=="test"}


def continuation(key,prefix,rule):
    # Only test this claim on future *expert* moves with the same condition.
    spec=parse(rule)
    if not spec:return (0,0)
    cond,c,d=spec
    frames,index=reference(group(key))
    path=LEVELS[key]["path"]
    outcomes=[]
    for i in range(prefix,len(path)-1):
        u=index[key,i]
        if action_condition(frames[u],path[i])==cond:
            assert u+1==index[key,i+1]
            outcomes.append(int(holds(frames[u],frames[u+1],c,d)))
    return sum(outcomes),len(outcomes)


@lru_cache(maxsize=1)
def starting_table():
    return checked_starts()


def immediate_prediction(branches,rule,action):
    # Keep terminal frames out of visual-effect measurement. For a click,
    # the condition is a color, so test all matching candidates equally.
    spec=parse(rule)
    count=hits=chosen=other=other_hits=0
    if spec:
        cond,c,d=spec
        for ch in branches["choices"]:
            if ch["condition"]!=cond:
                if ch["status"]=="running":
                    other+=1
                    other_hits+=int([c,d] in ch["effects"])
                continue
            chosen+=int(ch["action"]==action)
            if ch["status"]!="running":continue
            count+=1
            hits+=int([c,d] in ch["effects"])
    return dict(probe_hit=hits,probe_n=count,probe_testable=int(count>0),
                probe_confirmed=int(count>0 and hits*2>count),
                probe_fraction=hits/count if count else 0.,
                used_trigger=chosen,alternative_hit=other_hits,alternative_n=other,
                contrast_testable=int(count>0 and other>0),
                probe_specific=int(count>0 and other>0 and hits*2>count and other_hits*2<=other))


def verified_rows(arm,n,blind=False):
    mode="blind" if blind else "language"
    f=evaluation(arm)/mode/file_name(n)
    ck=read_json(OUT/"checked"/arm/mode/f.name)
    assert ck["hashes"]["sha256"]==file_hash(f)
    assert ck["hashes"]["verifier"]==file_hash(HERE/"size9_verify.py")
    rows=read_json(f)
    assert ck["stats"]["wins"]==sum(map(wins,rows))
    assert [r["key"] for r in rows]==IDS
    return rows,ck


def move_hit(key,index,move):
    positives=EXPECTED[key,index]["same"]
    opts=STATES[key,index]["options"]
    return int(any(opts[c]==move for c in positives))


def measure_window(n,with_blank):
    records,checks,blank={},{},{}
    for arm in ARMS:
        records[arm],checks[arm]=verified_rows(arm,n)
        if with_blank:blank[arm]=verified_rows(arm,n,True)[0]
    repeat=read_json(HERE/"last-study/checked/repeat"/file_name(n))
    details=[]
    rules=[]
    old=None
    if n in (0,3,5,7):
        directory=HERE/"runs"/("windows357" if n else "")/"main9/sft"
        old=read_json(directory/file_name(n))
    for i,key in enumerate(IDS):
        ref=LEVELS[key]
        actions=ref["path"]
        r0=records["sft"][i]
        prefix=r0["prefix"]
        item=dict(key=key,source=ref["source"],window=n,length=len(actions),prefix=prefix,limit=r0["limit"],
            start=r0["start"],same_end=int(len(set(actions[prefix:]))==1),
            original_sft_won=wins(old[i]) if old else None)
        baseline=repeat[i]
        assert (baseline["key"],baseline["prefix"],baseline["limit"],baseline["start"])==(key,prefix,r0["limit"],r0["start"])
        item.update(repeat_won=wins(baseline),repeat_first=action_text(baseline["steps"][0][0]))
        if old:
            assert (old[i]["key"],old[i]["prefix"],old[i]["limit"],old[i]["start"])==(key,prefix,r0["limit"],r0["start"])
        initial={k:item[k] for k in ("key","source","window","length","prefix")}
        initial.update(previous=action_text(actions[prefix-1]) if prefix else None,
                       expected_move=action_text(actions[prefix]),needs_switch=int(bool(prefix and actions[prefix]!=actions[prefix-1])))
        for arm in ARMS:
            r=records[arm][i]
            assert (r["key"],r["prefix"],r["limit"],r["start"])==(key,prefix,r0["limit"],r0["start"])
            assert r["notes"][0]["history"]==r0["notes"][0]["history"]
            m=r["steps"][0][0]
            item[arm+"_won"]=wins(r)
            item[arm+"_steps"]=len(r["steps"])
            item[arm+"_first"]=action_text(m)
            item[arm+"_first_hit"]=move_hit(key,prefix,m)
            item[arm+"_first_rule"]=r["notes"][0]["rule"]
            if with_blank:
                b=blank[arm][i]
                assert (b["key"],b["start"],b["prefix"],b["limit"])==(key,r0["start"],prefix,r0["limit"])
                assert b["notes"][0]["history"]==r["notes"][0]["history"]
                item[arm+"_blank_won"]=wins(b)
                item[arm+"_blank_first"]=action_text(b["steps"][0][0])
                item[arm+"_blank_changed"]=int([x[0] for x in b["steps"]]!=[x[0] for x in r["steps"]])
            else:
                item[arm+"_blank_won"]=item[arm+"_blank_first"]=item[arm+"_blank_changed"]=None
            if n in WINDOWS and prefix>0:
                grade=checks[arm]["first"][i]
                h,t=grade["local"]
                e,u=grade["external"]
                rule=r["notes"][0]["rule"]
                positive,applicable=continuation(key,prefix,rule)
                values=dict(text=rule,parsed=int(grade["parsed"]),history_hit=h,history_n=t,other_hit=e,other_n=u,
                            testable=int(t>0 and u>=2),score=grade["reward"],confirmed=int(t>0 and u>=2 and 2*h>t and 2*e>u),
                            supported=int(grade["reward"]>0),next_hit=positive,next_n=applicable,
                            future_confirmed=int(applicable>0 and 2*positive>applicable),
                            first_hit=item[arm+"_first_hit"],move=action_text(m))
                probes=starting_table()[key,n]
                assert probes["start"]==r["start"] and probes["prefix"]==prefix
                outcome=next(ch for ch in probes["choices"] if ch["action"]==m)
                assert outcome["after"]==r["steps"][0][1]
                values.update(immediate_prediction(probes,rule,m))
                initial.update({arm+"_"+k:v for k,v in values.items()})
        details.append(item)
        if n in WINDOWS and prefix>0:rules.append(initial)
    aggregate=contrasts(details)
    aggregate["repeat"]=sum(r["repeat_won"] for r in details)
    if old:
        aggregate["original_sft"]=sum(r["original_sft_won"] for r in details)
    if n:
        real=[r for r in details if r["prefix"]]
        aggregate["prefix"]=contrasts(real)
        aggregate["prefix"]["repeat"]=sum(r["repeat_won"] for r in real)
        aggregate["constant_suffix"]=split_score([r for r in real if r["same_end"]])
        aggregate["variable_suffix"]=split_score([r for r in real if not r["same_end"]])
        aggregate["same_levels"]=split_score([r for r in details if r["length"]>10])
    if with_blank:
        score={}
        for a in ARMS:
            score[a]=dict(with_text=sum(r[a+"_won"] for r in details),without=sum(r[a+"_blank_won"] for r in details),
              first_changed=sum(r[a+"_first"]!=r[a+"_blank_first"] for r in details),
              trace_changed=sum(r[a+"_blank_changed"] for r in details),
              paired=paired_diff(details,a+"_won",a+"_blank_won"))
        aggregate["blank"]=score
    return details,rules,aggregate


def rule_stats(rows):
    out=dict(n=len(rows))
    for a in ARMS:
        summary={}
        for metric in ("parsed","confirmed","supported","testable","first_hit","future_confirmed",
                       "probe_testable","probe_confirmed","used_trigger","contrast_testable","probe_specific"):
            summary[metric]=sum(r[a+"_"+metric] for r in rows)
        summary["score"]=scalar([r[a+"_score"] for r in rows])
        summary["score_if_parsed"]=scalar([r[a+"_score"] for r in rows if r[a+"_parsed"]])
        summary["score_if_testable"]=scalar([r[a+"_score"] for r in rows if r[a+"_testable"]])
        summary["future_testable"]=sum(r[a+"_next_n"]>0 for r in rows)
        summary["future_total"]=sum(r[a+"_next_n"] for r in rows)
        summary["future_hits"]=sum(r[a+"_next_hit"] for r in rows)
        summary["probe_average"]=scalar([r[a+"_probe_fraction"] for r in rows if r[a+"_probe_testable"]])
        summary["probe_precision"]=scalar([r[a+"_probe_confirmed"] for r in rows if r[a+"_probe_testable"]])
        summary["confirmed_testable"]=sum(r[a+"_confirmed"]*r[a+"_probe_testable"] for r in rows)
        summary["confirmed_hits"]=sum(r[a+"_confirmed"]*r[a+"_probe_confirmed"] for r in rows)
        summary["confirmed_would_match"]=sum(r[a+"_confirmed"]*r[a+"_used_trigger"] for r in rows)
        summary["unique_sentences"]=len(set(r[a+"_text"] for r in rows))
        summary["frequent"]=Counter(r[a+"_text"] for r in rows).most_common(5)
        out[a]=summary
    for x,y in CONTRAST:
        out[x+"-"+y]={v:paired_diff(rows,x+"_"+v,y+"_"+v) for v in ("score","confirmed","first_hit","future_confirmed","probe_confirmed","probe_testable","used_trigger","probe_specific")}
        mutual=[r for r in rows if r[x+"_probe_testable"] and r[y+"_probe_testable"]]
        if mutual:
            out[x+"-"+y]["both_testable"]=dict(n=len(mutual),after=sum(r[x+"_probe_confirmed"] for r in mutual),
                before=sum(r[y+"_probe_confirmed"] for r in mutual),paired=paired_diff(mutual,x+"_probe_confirmed",y+"_probe_confirmed"))
    return out


def training():
    out={}
    for a in ("terminal","bonus"):
        certified=read_json(OUT/"checked"/f"train-{a}.json")
        logs=read_json(folder(a)/"rl/log.json")
        assert len(logs)==certified["batches"]==59
        assert len(certified["windows"])==6
        check_scripts(read_json(folder(a)/"protocol.json"))
        assert certified["adapter"]["sha256"]==sha(model_path(a)/"adapter_model.safetensors")
        assert read_json(folder(a)/"rl/latest.json")["log"]==logs
        signature=hashlib.sha256()
        for entry in logs:
            f=folder(a)/"rl/rollouts"/("{:03}.json".format(entry["index"]))
            signature.update(f.read_bytes())
        assert certified["sha256"]==signature.hexdigest()
        certified.update(average_score=certified["sum_score"]/certified["steps"],
                         positive_fraction=certified["supported"]/certified["steps"],
                         trajectory_rate=certified["wins"]/certified["episodes"])
        certified.update(updates=sum(s["updates"] for s in certified["windows"].values()),
                         mixed=sum(s["mixed"] for s in certified["windows"].values()),
                         effective=sum(s["informative"] for s in certified["windows"].values()),
                         grad_steps=sum(s["grad_steps"] for s in certified["windows"].values()))
        certified.update(curriculum_time=logs[-1]["elapsed"],peak_gib=max(m["peak_gib"] for m in logs))
        for key in ("language","decision"):
            cnt=sum(m[key]["token_count"] for m in logs if key in m)
            certified[key+"_drift"]=sum(m[key]["mean_drift"]*m[key]["token_count"] for m in logs if key in m)/max(1,cnt)
        out[a]=certified
    x,y=[read_json(folder(a)/"protocol.json") for a in ("terminal","bonus")]
    assert x["jobs"]==y["jobs"] and x["sft_sha256"]==y["sft_sha256"] and x["scripts"]==y["scripts"]
    assert all(v==y["args"][k] for k,v in x["args"].items() if k not in {"bonus","out","resume"})
    def collect_arm(a):
        rows=read_json(folder(a)/"rl/rollouts/001.json")
        return [(g["key"],g["seed"],g["start"],g["steps"],[n["rule"] for n in g["notes"]]) for g in rows]
    first=collect_arm("terminal")
    out["same_first_batch"]=sum(x==y for x,y in zip(first,collect_arm("bonus"),strict=True))
    out["initial_batch_size"]=len(first)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--windows",nargs="+",default=list(DISPLAY),type=int)
    p.add_argument("--no-blind",action="store_true")
    cfg=p.parse_args()
    check_inputs()
    trials=training()
    out=dict(training=trials,windows={},rules={})
    final=set(cfg.windows)==set(DISPLAY) and not cfg.no_blind
    dest=OUT if final else OUT/"partial"
    dest.mkdir(parents=True,exist_ok=True)
    table=[]
    rules=[]
    for n in cfg.windows:
        d,r,s=measure_window(n,n in (5,7,10) and not cfg.no_blind)
        out["windows"][n]=s
        table+=d
        rules+=r
        print("Handoff",n,s["all"],"with prefix",s.get("prefix",{}).get("all"),flush=True)
    if set(WINDOWS)<=set(cfg.windows):
        assert len(rules)==755
        pooled=[r for r in table if r["window"] in WINDOWS and r["prefix"]]
        out["pooled"]=split_score(pooled)
        out["pooled"]["repeat"]=sum(r["repeat_won"] for r in pooled)
        out["pooled"]["constant_suffix"]=split_score([r for r in pooled if r["same_end"]])
        out["pooled"]["variable_suffix"]=split_score([r for r in pooled if not r["same_end"]])
        for x,y in CONTRAST:
            out["pooled"][x+"-"+y]=paired_diff(pooled,x+"_won",y+"_won")
        for name,subset in (("all",rules),("official",[r for r in rules if r["source"]=="official"]),
                            ("custom",[r for r in rules if r["source"]=="custom"]),
                            ("switch",[r for r in rules if r["needs_switch"]]),
                            ("repeat",[r for r in rules if not r["needs_switch"]])):
            out["rules"][name]=rule_stats(subset)
            print("Rule score",name,len(subset),[(a,round(out["rules"][name][a]["score"],4)) for a in ARMS],flush=True)
    write_csv(dest/"levels.csv",table)
    if rules:write_csv(dest/"first-rules.csv",rules)
    save(dest/"summary.json",out)
    print("Wrote",len(table),"level and window pairs",len(rules),"matched rules",dest)


if __name__=="__main__":
    main()
