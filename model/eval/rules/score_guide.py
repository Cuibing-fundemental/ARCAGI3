"""Measure identification of a known reference manual, separate from induction."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
import re
from make_data import HERE
from known import reference


def terms(s):
    return re.findall(r"[a-z0-9]+",s.lower())


def overlap(a,b):
    a,b=Counter(terms(a)),Counter(terms(b))
    return 2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values()))


def score(path):
    refs={g:reference(k) for g,k in json.loads((HERE/"knowledge.json").read_text()).items()}
    items=json.loads(path.read_text())
    result={}
    for r in items:
        g=r["id"].split("-")[1]
        cond=r["id"].split("-")[-1]
        y=r["generated"]
        ranking=sorted([(overlap(y,ref),key) for key,ref in refs.items()],reverse=True)
        pred=ranking[0][1] if ranking[0][0]>ranking[1][0] else None
        metrics={"nearest":int(g==pred),"verbatim":int(y.strip()==refs[g]),"token_f1":overlap(y,refs[g]),
                 "complete":int(r["complete"])}
        result.setdefault(cond,{})[g]=dict(pred=pred,metrics=metrics)
    summary={}
    for cond,by_game in result.items():
        assert set(by_game)==set(refs)
        summary[cond]={k:sum(v["metrics"][k] for v in by_game.values())/len(refs)*100
                       for k in next(iter(by_game.values()))["metrics"]}
    return dict(mean=summary,by_game=result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runs",nargs="+",required=True)
    p.add_argument("--save",default="guide_scores.json")
    args=p.parse_args()
    results={}
    for spec in args.runs:
        name,path=spec.split("=",1)
        results[name]=score(HERE/path/"known-generated.json")
        print(name,results[name]["mean"])
    (HERE/args.save).write_text(json.dumps(results,indent=2))
