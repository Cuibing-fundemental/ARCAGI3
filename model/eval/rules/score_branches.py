"""Reuse frozen model rules on both arms of an engine intervention."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse
import json
import numpy as np
from score import read,compare


def aggregate(rows,tree,decisions):
    result={}
    for game,data in tree.items():
        by_id=defaultdict(list)
        for r in data["rows"]:
            col,sign=decisions[r["id"]]
            by_id[r["id"]].append(50.+50.*sign*r["outcomes"][col])
        by_kind={kind:float(np.mean([np.mean(arr) for key,arr in by_id.items() if rows[key]["kind"]==kind]))
                 for kind in ["effect","object"]}
        result[game]=dict(transfer=float(np.mean(list(by_kind.values()))),**by_kind)
    mean={k:float(np.mean([x[k] for x in result.values()])) for k in ("effect","object","transfer")}
    return dict(mean=mean,by_game=result)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--runs",nargs="*",default=[])
    parser.add_argument("--save",default="branch_scores.json")
    opt=parser.parse_args()
    tree=read(Path("data/branches.json"))
    rows={r["id"]:r for r in map(json.loads,Path("data/test.jsonl").read_text().splitlines())}
    stats=sum([Counter(x["stats"]) for x in tree.values()],Counter())
    stats["questions"]=len({r["id"] for x in tree.values() for r in x["rows"]})
    print(stats)
    empirical={k:(int(np.argmax(np.abs(r["margins"]))),int(np.sign(max(r["margins"],key=abs)))) for k,r in rows.items()}
    results={"empirical":aggregate(rows,tree,empirical)}
    comparisons={}
    for spec in opt.runs:
        name,path=spec.split("=",1)
        for mode in ("normal","empty","swap"):
            decisions={r["id"]:(r["col"],r["sign"]) for r in read(Path(path)/f"test-{mode}.json")}
            results[name+"_"+mode]=aggregate(rows,tree,decisions)
        if name!="base" and "base_normal" in results:
            comparisons[name]=compare(results[name+"_normal"],results["base_normal"])
    for k,v in results.items():
        print(k,v["mean"])
    print(comparisons)
    Path(opt.save).write_text(json.dumps(dict(stats=stats,results=results,comparisons=comparisons),indent=2))


if __name__=="__main__":
    main()
