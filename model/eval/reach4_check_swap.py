"""Native verification and matched analysis for swapping supported-rule and action policies."""
from collections import Counter
from multiprocessing import get_context
from statistics import mean
from pathlib import Path
import argparse
from analyze import paired
from reach4_analysis import table
from reach4_core import ROOT,HERE,LEVELS,keys,read_json,save,load,sha,digest
from reach4_metric import score
from reach4_history import History,Question,sha_text
from reach4_verify import OUT,check_action,advance
from reach4_swap import ORDER,CROSS,DEST,LIMIT,pairs,commitments
from world import Episode

ARMS=("tuned","rl_rule","rl_move","rl")
MAP={("tuned","tuned"):"tuned",("rl","tuned"):"rl_rule",("tuned","rl"):"rl_move",("rl","rl"):"rl"}


def check_episode(job):
    name,k,source,roles,pred=job
    a,b=roles
    e=Episode(name)
    hist=History()
    count=Counter()
    ref=LEVELS[name]
    assert ref["split"]=="test"
    for move in ref["path"][:-k]:advance(e,hist,count,move)
    assert digest(e.grid)==pred["initial"] and e.status=="running"
    stats=Counter()
    n=len(pred["events"])
    assert 1<=n<=k and len(pred["frames"])==len(pred["reused"])==n
    rollout=[]
    for i,(event,after,flags) in enumerate(zip(pred["events"],pred["frames"],pred["reused"],strict=True)):
        q=Question(e.key,e.frames,e.history,e.legal(),hist)
        key_reused=lambda s:rollout==[z[0] for z in source[s]["events"][:i]]
        same_rule=key_reused(a)
        same_move=key_reused(b) and source[b]["events"][i][3]==event[3]
        assert [int(same_rule),int(same_move)]==flags
        if same_rule:
            original=source[a]["events"][i]
            assert event[4]==original[4] and event[1:3]==original[1:3]
        elif len(q.rules)==1:
            assert event[4]==[0.]
        if same_move:
            assert event[5]==source[b]["events"][i][5]
            assert event[0]==source[b]["events"][i][0]
        first_update=not i and not same_move
        stats.update(steps=1,rule_cache=int(same_rule),move_cache=int(same_move),
            new_rule_queries=int(not same_rule and len(q.rules)>1),
            new_move_queries=int(not same_move),single_rule=int(not same_rule and len(q.rules)==1),
            first_rule_changed=int(first_update),first_move_changed=int(first_update and
               event[0]!=source[b]["events"][i][0]))
        move=check_action(e,hist,event,count)
        assert after==advance(e,hist,count,move)
        rollout.append(move)
    result=e.status
    if result=="running":
        assert n==k
        result="cutoff"
    assert result==pred["status"]
    return MAP[roles],stats


def audit(diagonal,workers):
    cfg=commitments()
    if not diagonal:
        stored=read_json(DEST/"protocol.json")
        assert stored.pop("runtime")==read_json(ROOT/"rl/test/protocol.json")["runtime"]
        assert cfg==stored
        for arm,d in read_json(DEST/"inference.json").items():
            assert arm in ORDER and d["inputs"]>0 and d["tokens"]>0
    combos=tuple(zip(ORDER,ORDER)) if diagonal else CROSS
    cases=[]
    summaries={}
    signatures={}
    stats={MAP[roles]:Counter() for roles in combos}
    with get_context("fork").Pool(workers,maxtasksperchild=36) as pool:
        for k,(one,two) in enumerate(zip(*(pairs(s) for s in ORDER),strict=True),1):
            assert k==one[0]==two[0] and k<=10
            prior=dict(tuned=one[1],rl=two[1])
            joint=dict(prior)
            jobs=[]
            for a,b in combos:
                arm=MAP[a,b]
                if diagonal:
                    current={}
                    for name,z in prior[a].items():
                        initial=read_prefix(name,k)
                        current[name]=dict(z,initial=initial,reused=[[1,1] for _ in z["events"]])
                else:
                    file=DEST/(a+"-"+b)/f"{k:03}.json.gz"
                    signatures[str(file.relative_to(DEST))]=sha(file)
                    current=joint[arm]=load(file)
                    assert list(current)==list(prior[a])
                for name,pred in current.items():
                    src={s:prior[s][name] for s in ORDER}
                    jobs.append((name,k,src,(a,b),pred))
            for arm,checks in pool.imap_unordered(check_episode,jobs,chunksize=8):
                stats[arm].update(checks)
            for name in prior["tuned"]:
                row=dict(k=k,key=name,source=LEVELS[name]["source"],m=len(LEVELS[name]["path"]))
                for s in (ORDER if diagonal else ARMS):
                    trial=joint[s][name]
                    row[s+"_won"]=int(trial["status"]=="advance")
                    row[s+"_first"]=trial["events"][0][0]
                    row[s+"_steps"]=len(trial["events"])
                    row[s+"_sentence"]=trial["events"][0][1]
                cases.append(row)
            print("Verified crossed window",k,len(jobs),"trials",flush=True)
    assert len(cases)==1496
    for arm,v in stats.items():
        assert v["rule_cache"]+v["new_rule_queries"]+v["single_rule"]==v["steps"]
        assert v["move_cache"]+v["new_move_queries"]==v["steps"]
    return cases,{s:dict(v) for s,v in stats.items()},signatures


def read_prefix(name,k):
    if not hasattr(read_prefix,"cache"):
        read_prefix.cache=load(ROOT/"tuned/test/prefixes.json.gz")["bases"]
    return read_prefix.cache[name]["frames"][-k-1]


def aggregate_trials(cases,stage):
    best=Counter()
    hits=Counter()
    attempts=Counter()
    for d in cases:
        if d[stage+"_won"]:
            best[d["key"]]=max(d["k"],best[d["key"]])
            hits[d["k"]]+=1
        attempts[d["k"]]+=1
    scores={key:score(len(LEVELS[key]["path"]),best[key]) for key in keys("test")}
    def summary(tag):
        chosen=[n for n in keys("test") if tag in ("all",LEVELS[n]["source"])]
        return dict(mean=mean(scores[n] for n in chosen),positive=sum(best[n]>0 for n in chosen),
                    full=sum(best[n]==len(LEVELS[n]["path"]) for n in chosen),
                    successful_starts=sum(d[stage+"_won"] for d in cases if d["key"] in chosen))
    report={tag:summary(tag) for tag in ("all","official","custom")}
    report["windows"]=[dict(k=k,n=attempts[k],wins=hits[k]) for k in range(1,LIMIT+1)]
    if stage in ORDER:
        data=read_json(OUT/"first10.json")
        for tag in ("all","official","custom"):
            assert all(abs(v-data["groups"][stage][tag][field])<1e-9 for field,v in report[tag].items())
        assert all(data["windows"][stage][k-1]["wins"]==hits[k] for k in range(1,LIMIT+1))
    return scores,report


def measures(scores):
    ids=keys("test")
    f=[LEVELS[n]["game"] for n in ids]
    xx,rx,xr,rr=([scores[s][n] for n in ids] for s in ARMS)
    defs={"joint":(-1,0,0,1),"rule_fixed_tuned_move":(-1,1,0,0),"rule_fixed_rl_move":(0,0,-1,1),
          "move_fixed_tuned_rule":(-1,0,1,0),"move_fixed_rl_rule":(0,-1,0,1),
          "rule_average":(-.5,.5,-.5,.5),"move_average":(-.5,-.5,.5,.5),
          "interaction":(1,-1,-1,1)}
    stats={label:paired(f,[sum(c*d for c,d in zip(coeff,v,strict=True)) for v in zip(xx,rx,xr,rr,strict=True)])
             for label,coeff in defs.items()}
    assert abs(stats["joint"]["delta"]-stats["rule_average"]["delta"]-stats["move_average"]["delta"])<1e-8
    return stats


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--diagonal",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    cases,stats,hashes=audit(a.diagonal,a.workers)
    scores={}
    reports={}
    for arm in (ORDER if a.diagonal else ARMS):
        scores[arm],reports[arm]=aggregate_trials(cases,arm)
        print(arm,reports[arm]["all"])
    if a.diagonal:
        print("Verified original histories",stats)
        return
    contrasts=measures(scores)
    for name,v in contrasts.items():print(name,*(round(v[k],5) for k in ("delta","lo","hi")))
    table(OUT/"swap.csv",cases)
    save(OUT/"swap.json",dict(arms=ARMS,metrics=reports,paired=contrasts,checked=stats,files=hashes,
        protocol=read_json(DEST/"protocol.json"),inference=read_json(DEST/"inference.json"),
        verifier=sha(Path(__file__)),table=sha(OUT/"swap.csv")))


if __name__=="__main__":main()
