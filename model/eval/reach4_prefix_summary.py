"""Compare already verified first-ten-window lower bounds without counting missing windows as failures."""
import argparse
from itertools import combinations
from reach4_core import *
from reach4_analysis import table
from reach4_verify import OUT
from analyze import paired


def run(stages):
    ledger={}
    reference=None
    ids=keys("test")
    families=[LEVELS[n]["game"] for n in ids]
    detail=[dict(key=name,source=LEVELS[name]["source"],m=len(LEVELS[name]["path"])) for name in ids]
    summary={}
    windows={}
    for s in stages:
        data=read_json(OUT/"partial"/(s+"-through-10.json"))
        assert data["stage"]==s and data["through"]==10 and data["starts"]==1496
        directory=HERE/"artifacts/reach4-study/repeat-ascending" if s=="repeat" else ROOT/s/"test"
        assert reference is None or reference==data["reference"]
        reference=data["reference"]
        assert sha(directory/"prefixes.json.gz")==reference
        episodes={n:[] for n in ids}
        for k,w in enumerate(data["windows"],1):
            file=directory/"parts"/f"{k:03}.json.gz"
            assert sha(file)==data["parts"][str(k)]
            record=load(file)
            assert record["k"]==w["k"]==k and w["n"]==len(record["results"])
            wins=[n for n,(status,_,__) in record["results"].items() if status=="advance"]
            assert w["names"]==wins and len(wins)==w["wins"]
            for name in wins:episodes[name].append(k)
        rows=[level_summary(n,LEVELS[n]["source"],len(LEVELS[n]["path"]),episodes[n],False) for n in ids]
        assert data["records"]==rows
        ledger[s]={n:r for n,r in zip(ids,rows,strict=True)}
        aggregate_rows=aggregate(rows)
        for item in aggregate_rows.values():del item["starts"]
        assert data["summary"]==aggregate_rows
        summary[s]=aggregate_rows
        windows[s]=data["windows"]
        for row,item in zip(rows,detail,strict=True):
            item[s+"_max_through_10"]=row["k"]
            item[s+"_points_through_10"]=row["points"]
            item[s+"_successes"]=" ".join(map(str,row["won"]))
        print("Through ten",s,round(aggregate_rows["all"]["mean"],4),[w["wins"] for w in data["windows"]])
    deltas={}
    for a,b in combinations(stages,2):
        diffs=[ledger[b][n]["points"]-ledger[a][n]["points"] for n in ids]
        stats=paired(families,diffs)
        stats["gains"]=[n for n,x in zip(ids,diffs,strict=True) if x>0]
        stats["losses"]=[n for n,x in zip(ids,diffs,strict=True) if x<0]
        deltas[b+"-"+a]=stats
        print("Difference",b,a,*(round(stats[k],4) for k in ("delta","lo","hi","p")),
              len(stats["gains"]),len(stats["losses"]))
    table(OUT/"first10.csv",detail)
    save(OUT/"first10.json",dict(stages=stages,reference=reference,starts=1496,groups=summary,
                                windows=windows,comparisons=deltas))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--stages",nargs="+",choices=("repeat",*STAGES,"bonus","credit","seedb","seedc"),default=["repeat",*STAGES])
    args=p.parse_args()
    run(args.stages)
