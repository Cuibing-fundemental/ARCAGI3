"""Game-macro paired rule transfer and evidence controls."""
import argparse
import collections
import itertools
import json
from pathlib import Path
import numpy as np
from formatting import LABELS, KINDS

ROOT=Path(__file__).resolve().parent
SEED=4711


def read(path):
    return json.loads(path.read_text())


def transfer(r,col,sign):
    # Each comparison receives 1, 0.5 or 0 for a win, tie or loss.
    return 50.+50.*sign*np.mean(r["outcomes"][col])


def aggregate(rows, preds):
    game=collections.defaultdict(lambda:collections.defaultdict(list))
    assert len(preds)==len(rows)
    preds={p["id"]:p for p in preds}
    assert len(preds)==len(rows)
    for r in rows:
        p=preds[r["id"]]
        c,d=p["col"],p["sign"]
        assert c in (0,1,2) and d in (1,-1)
        label=r["answer"].splitlines()[0]
        col=LABELS.index(label[0])
        correct=col==c and d==(1 if label.endswith("higher") else -1)
        game[r["game"]][r["kind"]].append([transfer(r,c,d),100.*correct,100.*(c==col),
            100.*p.get("compliant",True),100.*np.mean(np.array(r["outcomes"][c])==0)])
    keys=["transfer","exact","channel","valid_prefix","tie"]
    per={}
    for g,kinds in sorted(game.items()):
        assert set(kinds)==set(KINDS)
        one={k:dict(zip(keys,np.mean(v,axis=0).tolist())) for k,v in kinds.items()}
        per[g]={k:float(np.mean([one[t][k] for t in KINDS])) for k in keys}
        for t in KINDS:
            per[g][t]=one[t]["transfer"]
            per[g][t+"_exact"]=one[t]["exact"]
    return dict(by_game=per,mean={k:float(np.mean([v[k] for v in per.values()])) for k in per[g]})


def compare(first,second):
    games=sorted(first["by_game"])
    assert games==sorted(second["by_game"])
    rng=np.random.default_rng(SEED)
    ix=rng.integers(len(games),size=(20000,len(games)))
    signs=np.array(list(itertools.product([-1,1],repeat=len(games))))
    res={}
    for key in first["mean"]:
        d=np.array([first["by_game"][g][key]-second["by_game"][g][key] for g in games])
        res[key]={"delta":float(d.mean()),"ci95":np.quantile(d[ix].mean(1),[.025,.975]).tolist(),
                  "p_two_sided":float(np.mean(abs(signs@d)>=abs(d.sum())-1e-8)),
                  "positive":int(sum(d>1e-8)),"negative":int(sum(d< -1e-8))}
    return res


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",default="test")
    parser.add_argument("--runs",nargs="+",required=True,help="name=folder with split-mode.json predictions")
    parser.add_argument("--save",default="scores.json")
    opt=parser.parse_args()
    rows=[json.loads(l) for l in (ROOT/"data"/(opt.split+".jsonl")).read_text().splitlines()]
    symbolic=[dict(id=r["id"],col=int(np.argmax(np.abs(r["margins"]))),
                   sign=int(np.sign(max(r["margins"],key=abs)))) for r in rows]
    results={"empirical":aggregate(rows,symbolic)}
    comparisons={}
    for spec in opt.runs:
        name,folder=spec.split("=",1)
        for cond in ("normal","swap","empty"):
            path=Path(folder)/f"{opt.split}-{cond}.json"
            if cond=="normal" and not path.exists():
                path=Path(folder)/(opt.split+".json")
            if not path.is_file() and cond!="normal":
                continue
            tag=name if cond=="normal" else name+"_"+cond
            results[tag]=aggregate(rows,read(path))
            if cond!="normal":
                comparisons[name+"-vs-"+cond]=compare(results[name],results[tag])
            if name!="base" and cond=="normal" and "base" in results:
                comparisons[name+"-vs-base"]=compare(results[name],results["base"])
        if name!="base" and "base_empty" in results and name+"_empty" in results:
            comparisons[name+"-net"]=compare({"by_game":{g:{k:s-results[name+"_empty"]["by_game"][g][k]
                for k,s in v.items()} for g,v in results[name]["by_game"].items()},"mean":results[name]["mean"]},
                {"by_game":{g:{k:s-results["base_empty"]["by_game"][g][k] for k,s in v.items()}
                for g,v in results["base"]["by_game"].items()}})
    for name,res in results.items():
        print(name,{k:round(x,2) for k,x in res["mean"].items()})
    for k,v in comparisons.items():
        print(k,v["transfer"])
    Path(opt.save).write_text(json.dumps(dict(results=results,comparisons=comparisons),indent=2))


if __name__=="__main__":
    main()
