"""Estimate action changes with rule writer and decision weights varied separately."""
from size9_cross import BASE, SIZES, make_cases, meta
from size9_analysis import OUT, read_json, save, LEVELS, move_hit, write_csv, paired_diff
from size9_flip_analysis import action
from perception import action_text
import csv, math


def read_table(place,filename):
    with (place/filename).open(encoding="utf-8-sig",newline="") as f:
        table={(row["key"],int(row["window"])):row for row in csv.DictReader(f)}
    assert len(table)==755
    return table


def data_table():
    cases=make_cases()
    rows=[]
    scores={}
    references={}
    for size in SIZES:
        raw=read_json(BASE/(size+".json"))
        assert raw["meta"]==meta(size,cases)
        scores[size]=raw["logits"]
        assert len(scores[size])==755
        root=OUT if size=="9B" else OUT.parent/"last-study"
        references[size]=read_table(root,"paired-prompts.csv")
    for i,case in enumerate(cases["first"]):
        key,k=case["key"],case["k"]
        t=len(LEVELS[key]["path"])-k
        row=dict(key=key,window=k,prefix=t,source=LEVELS[key]["source"],
                 identical=int(case["prompts"]["4B"]==case["prompts"]["9B"]))
        for actor in SIZES:
            raw=scores[actor][i]
            assert set(raw)==set(case["prompts"])
            assert all(len(x)==len(case["options"]) for x in raw.values())
            for variant in ("4B","9B","blank"):
                move=action(case,raw,variant)
                row[actor+"_"+variant+"_move"]=action_text(move)
                row[actor+"_"+variant+"_hit"]=move_hit(key,t,move)
                if variant==actor:
                    row[actor+"_matches"]=int(move==case["observed"][actor])
            if row["identical"]:assert raw["4B"]==raw["9B"]
            for writer in SIZES:
                test=references[writer][key,k]
                assert t==int(test["prefix"])
                keycol=actor+"_"+writer
                kind=test["verified_variant"]
                row[writer+"_verified"]=kind
                if not kind:
                    for tag in ("true","false","change"):
                        row[keycol+"_"+tag]=None
                    continue
                a=action(case,raw,writer)
                b=action(case,raw,writer+"_flip")
                if kind=="opposite":a,b=b,a
                else:assert kind=="bonus"
                row[keycol+"_true"]=move_hit(key,t,a)
                row[keycol+"_false"]=move_hit(key,t,b)
                row[keycol+"_change"]=int(a!=b)
        rows.append(row)
    return rows


def summarise(rows):
    out=dict(n=len(rows),same=sum(r["identical"] for r in rows),decision={},text={},direction={})
    for writer in (*SIZES,"blank"):
        x,y=("4B_"+writer,"9B_"+writer)
        out["decision"][writer]=dict(small=sum(r[x+"_hit"] for r in rows),
               large=sum(r[y+"_hit"] for r in rows),
               changed=sum(r[x+"_move"]!=r[y+"_move"] for r in rows),
               paired=paired_diff(rows,y+"_hit",x+"_hit"))
    for actor in SIZES:
        x,y=(actor+"_4B",actor+"_9B")
        out["text"][actor]=dict(small=sum(r[x+"_hit"] for r in rows),
              large=sum(r[y+"_hit"] for r in rows),
              changed=sum(r[x+"_move"]!=r[y+"_move"] for r in rows),
              matched=sum(r[actor+"_matches"] for r in rows),
              paired=paired_diff(rows,y+"_hit",x+"_hit"))
    for writer in SIZES:
        applicable=[r for r in rows if r[writer+"_verified"]]
        score={"n":len(applicable)}
        for actor in SIZES:
            col=actor+"_"+writer+"_"
            d={tag:sum(r[col+tag] for r in applicable) for tag in ("true","false","change")}
            if applicable:d["paired"]=paired_diff(applicable,col+"true",col+"false")
            score[actor]=d
        out["direction"][writer]=score
    return out


def main():
    rows=data_table()
    write_csv(OUT/"cross.csv",rows)
    out={g:summarise([r for r in rows if g=="all" or r["source"]==g]) for g in ("all","custom","official")}
    save(OUT/"cross.json",out)
    print("Matched handoffs",out["all"]["n"],"same text",out["all"]["same"])
    for g,d in out["all"]["decision"].items():print("Rule source",g,"correct first actions",d["small"],d["large"])
    for w,d in out["all"]["direction"].items():
        print("Direction check",w,d["n"],[(a,d[a]["true"],d[a]["false"]) for a in SIZES])


if __name__=="__main__":
    main()
