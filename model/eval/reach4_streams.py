"""Compare three fixed-horizon on-policy streams without selecting the best test score."""
from statistics import mean,stdev
from pathlib import Path
from analyze import paired
from reach4_analysis import trusted,table
from reach4_core import HERE,SEED,keys,read_json,save,sha,LEVELS
from reach4_verify import OUT
from reach4_seeds import STREAMS

ARMS=("rl",*STREAMS)


def change(records,ids,baseline="tuned"):
    rows=[]
    for name in ids:
        base=records[baseline][name]
        trials=[records[s][name] for s in ARMS]
        values=[v["points"] for v in trials]
        up=sum(v>base["points"] for v in values)
        down=sum(v<base["points"] for v in values)
        rows.append(dict(key=name,source=LEVELS[name]["source"],family=LEVELS[name]["game"],
                         m=base["m"],reference=baseline,before=base["points"],
                         **dict(zip(ARMS,values,strict=True)),after=mean(values),
                         delta=mean(values)-base["points"],improved=up,regressed=down,
                         any_success=sum(v["k"]>0 for v in trials),
                         full=sum(v["k"]==v["m"] for v in trials)))
    return rows


def summary(rows):
    fam=[r["family"] for r in rows]
    vals=[r["delta"] for r in rows]
    scores=[mean(r[k] for r in rows) for k in ARMS]
    avg=mean(scores)
    reference=mean(r["before"] for r in rows)
    assert abs(avg-reference-mean(vals))<1e-8
    data=dict(n=len(rows),family_paired=paired(fam,vals),reference=reference,
              scores=scores,mean=avg,delta=mean(vals),sd=stdev(scores),
              all_higher=sum(x["improved"]==3 for x in rows),
              all_lower=sum(x["regressed"]==3 for x in rows),
              none_changed=sum(x["improved"]+x["regressed"]==0 for x in rows),
              mixed=sum(x["improved"]>0 and x["regressed"]>0 for x in rows),
              full_all=[x["key"] for x in rows if x["full"]==3],
              full_some=[x["key"] for x in rows if 0<x["full"]<3])
    return data


def run():
    results=read_json(OUT/"results.json")
    ledger={s:trusted(s) for s in ("tuned",*ARMS)}
    ids=keys("test")
    evidence={}
    weights=set()
    for s in ARMS:
        f=OUT/f"checked/{s}-stream.json"
        d=read_json(f)
        assert d["stage"]==s and d["schedule_seed"]==SEED and d["sample_seed"]==STREAMS.get(s,SEED)
        assert d["verifier"]==sha(HERE/"reach4_check_seeds.py")
        assert d["summary"]["episodes"]==2760
        selection=d["adapter"]["selection"]
        assert selection["tag"]=="through-2"
        assert selection["sha256"] not in weights
        weights.add(selection["sha256"])
        evidence[s]=sha(f)
    rows=change(ledger,ids)
    by={"all":summary(rows)}
    for src in ("official","custom"):by[src]=summary([r for r in rows if r["source"]==src])
    for src,stats in by.items():
        assert all(abs(stats["scores"][i]-results["groups"][src][a]["mean"])<1e-8 for i,a in enumerate(ARMS))
        print("Across streams",src,stats)
    table(OUT/"streams.csv",rows)
    save(OUT/"streams.json",dict(arms=ARMS,reference="tuned",groups=by,evidence=evidence,
         selections="Fixed horizon, every replicate reported",verifier=sha(Path(__file__)),
         level_table=sha(OUT/"streams.csv")))


if __name__=="__main__":run()
