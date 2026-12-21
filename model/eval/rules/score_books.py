"""Evaluate freely generated clauses, accepting all supported alternatives."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
import argparse
import re
import numpy as np
from books import changes, evidence
from make_data import HERE, OUT, load
from score import compare, read, Path

CONTROL=r"(?:key [a-z]|click (?:color \d+|(?:top|bottom|left|right) half|quadrant \d+))"
EFFECT=r"(?:shifts (?:up|down|left|right)|grows|shrinks|rearranges)"
PAT=re.compile(r"("+CONTROL+r")\s*(?:->|→|:|=>)\s*(?:(?:color\s*|c)(\d+)\s+("+EFFECT+r")|(uncertain))",re.I)
COUNT=re.compile(r"(\d+)\s*(?:/|of|out of)\s*(\d+)",re.I)


@lru_cache(None)
def events(game):
    frames,meta=load(HERE/"cache"/f"official-{game}.npz")
    return {i:{(c,v[1]) for c,v in changes(frames[i],frames[i+1]).items()} for i,r in enumerate(meta) if r[5]=="running"}


def parse(text):
    for line in text.strip().splitlines():
        line=line.replace("**","").replace(chr(96),"").strip()
        if not line:
            continue
        match=PAT.search(line)
        if not match:
            if re.search(CONTROL+r"|->|→|color\s*\d+",line,re.I):
                yield "",None,None
            continue
        ctrl,color,verb,unknown=match.groups()
        ctrl=ctrl.lower()
        if ctrl.startswith("key "):
            ctrl=ctrl[:-1]+ctrl[-1].upper()
        freq=COUNT.search(line[match.end():])
        yield ctrl,None if unknown else (int(color),verb.lower()),tuple(map(int,freq.groups())) if freq else None


def assess_one(r,output):
    assert evidence([(a,list(map(tuple,b))) for a,b in r["facts"]])==r["gold"]
    groups=defaultdict(list)
    for a,z in r["facts"]:
        groups[a].append(set(map(tuple,z)))
    assert set(groups)==set(r["held"])
    tally=Counter(controls=len(groups),positive=sum(v is not None for v in r["gold"].values()),books=1)
    seen=set()
    details=[]
    for ctrl,claim,count in parse(output):
        if ctrl not in groups or ctrl in seen:
            tally.update(["malformed","claims"])
            details.append([ctrl,"invalid"])
            continue
        seen.add(ctrl)
        tally["parsed"]+=1
        pos=groups[ctrl]
        neg=[x for k,list_ in groups.items() if k!=ctrl for x in list_]
        if claim is None:
            tally["correct_abstentions"]+=int(r["gold"][ctrl] is None)
            details.append([ctrl,"abstain"])
            continue
        a=sum(claim in x for x in pos)
        b=sum(claim in x for x in neg)
        hit=a*3>=2*len(pos) and a*len(neg)>b*len(pos)
        tally["claims"]+=1
        tally["hits"]+=int(hit)
        tally["count_given"]+=int(count is not None)
        tally["count_right"]+=int(count==(a,len(pos)))
        test=r["held"][ctrl]
        held=sum(claim in events(r["game"])[t] for t in test)/len(test)
        tally["held_all"]+=held
        tally["held_hits"]+=held*int(hit)
        details.append([ctrl,claim,hit,[a,len(pos)],held])
    return tally,details


def metrics(x):
    return dict(precision=100*x["hits"]/max(1,x["claims"]),
                recall=100*x["hits"]/max(1,x["positive"]),
                f1=200*x["hits"]/max(1,x["claims"]+x["positive"]),
                parsed=100*x["parsed"]/x["controls"],
                counted=100*x["count_right"]/max(1,x["claims"]),
                held_per_claim=100*x["held_all"]/max(1,x["claims"]-x["malformed"]),
                held_per_hit=100*x["held_hits"]/max(1,x["hits"]),
                grounded_transfer=100*x["held_hits"]/max(1,x["positive"]),
                correct_or_abstained=100*(x["hits"]+x["correct_abstentions"])/x["controls"])


def aggregate(data,preds):
    by_game=defaultdict(Counter)
    details={}
    assert len(data)==len(preds)
    gen={x["id"]:x["generated"] for x in preds}
    for r in data:
        counts,detail=assess_one(r,gen[r["id"]])
        details[r["id"]]=detail
        by_game[r["game"]].update(counts)
    game={k:metrics(v) for k,v in sorted(by_game.items())}
    result={k:float(np.mean([v[k] for v in game.values()])) for k in next(iter(game.values()))}
    return dict(mean=result,by_game=game,counts=sum(by_game.values(),Counter()),details=details)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",default="test")
    parser.add_argument("--runs",nargs="*",default=[])
    parser.add_argument("--save",default="book_scores.json")
    opt=parser.parse_args()
    data=[json.loads(l) for l in (OUT/("books-"+opt.split+".jsonl")).read_text().splitlines()]
    results={"empirical":aggregate(data,[dict(id=x["id"],generated=x["answer"]) for x in data])}
    for spec in opt.runs:
        name,folder=spec.split("=",1)
        results[name]=aggregate(data,read(Path(folder)/f"books-{opt.split}-generated.json"))
    comparisons={}
    for k,v in results.items():
        print(k,{key:round(n,2) for key,n in v["mean"].items()},v["counts"])
        if k not in ("empirical","base") and "base" in results:
            comparisons[k]=compare(v,results["base"])
            print(k,comparisons[k]["f1"])
    Path(opt.save).write_text(json.dumps(dict(results=results,comparisons=comparisons),indent=2))


if __name__=="__main__":
    main()
