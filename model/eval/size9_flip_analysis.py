"""Evaluate the paired original, reversed and omitted rule interventions offline."""
from collections import Counter
import csv
import math
from size9_flip import ROOT, HERE, ARMS, build_cases, adapter, stamp, inverse, sha
from size9_analysis import (
    OUT, read_json, save, write_csv, WINDOWS, LEVELS, starting_table, immediate_prediction, paired_diff,
    action_text, move_hit, verified_rows,
)


def action(case,row,variant):
    moves=list(case["options"].values())
    scores=[float(x)-p for x,p in zip(row[variant],case["penalty"],strict=True)]
    assert len(scores)==len(moves) and all(math.isfinite(x) for x in scores)
    return moves[max(range(len(moves)),key=scores.__getitem__)]


def contrast(case,row,variant):
    moves=list(case["options"].values())
    scores=[float(x)-p for x,p in zip(row[variant],case["penalty"],strict=True)]
    return scores[moves.index(case["observed"]["bonus"])]-scores[moves.index(case["observed"]["terminal"])]


def read_observations():
    with (OUT/"first-rules.csv").open(encoding="utf-8-sig",newline="") as f:
        table={(r["key"],int(r["window"])):r for r in csv.DictReader(f)}
    assert len(table)==755
    return table


def first_row(case,results,src):
    name,k=case["key"],case["k"]
    ref=src[name,k]
    t=int(ref["prefix"])
    row=dict(key=name,source=ref["source"],window=k,prefix=t,original=ref["bonus_text"],
             reverse=inverse(ref["bonus_text"]),original_supported=int(ref["bonus_probe_confirmed"]),
             reverse_supported=0)
    record=starting_table()[name,k]
    assert case["start"]==record["start"]
    if row["reverse"]:
        reverse=immediate_prediction(record,row["reverse"],case["observed"]["bonus"])
        row["reverse_supported"]=reverse["probe_confirmed"]
        assert reverse["probe_n"]==int(ref["bonus_probe_n"])
    assert row["reverse_supported"]+row["original_supported"]<=1
    tag="bonus" if row["original_supported"] else "opposite" if row["reverse_supported"] else ""
    row["verified_variant"]=tag
    for a in ARMS:
        values=results[a]
        assert set(values)==set(case["prompts"])
        shift={v:action(case,values,v) for v in values}
        row[a+"_reproduces"]=int(shift[a]==case["observed"][a])
        for v in ("bonus","blank","terminal","sft","opposite"):
            current=shift.get(v)
            row[a+"_"+v]=action_text(current) if current is not None else None
            row[a+"_"+v+"_hit"]=move_hit(name,t,current) if current is not None else None
        if tag:
            opposite="opposite" if tag=="bonus" else "bonus"
            row[a+"_confirmed_hit"]=move_hit(name,t,shift[tag])
            row[a+"_refuted_hit"]=move_hit(name,t,shift[opposite])
            row[a+"_changed"]=int(shift[opposite]!=shift[tag])
        else:
            row[a+"_confirmed_hit"]=row[a+"_refuted_hit"]=row[a+"_changed"]=None
    return row


def frozen_stats(rows):
    out=dict(n=len(rows))
    applicable=[r for r in rows if r["verified_variant"]]
    out.update(verified=len(applicable),original=sum(r["original_supported"] for r in rows),
               reverse=sum(r["reverse_supported"] for r in rows))
    for a in ARMS:
        val={v:sum(r[a+"_"+v] for r in rows) for v in
             ("reproduces","sft_hit","terminal_hit","bonus_hit","blank_hit")}
        val["swapped_text_changes"]=sum(r[a+"_bonus"]!=r[a+"_terminal"] for r in rows)
        val["tested"]={v:sum(r[a+"_"+v] for r in applicable) for v in ("confirmed_hit","refuted_hit","changed","blank_hit")}
        if applicable:
            val["tested"]["confirmed_minus_refuted"]=paired_diff(applicable,a+"_confirmed_hit",a+"_refuted_hit")
        out[a]=val
    return out


def pivotal_row(case,results):
    info=dict(key=case["key"],source=LEVELS[case["key"]]["source"],window=case["k"],
              first_difference=case["turn"]+1,start=case["start"],gain=int(case["improved"]),
              same_sentence=int(case["same_sentence"]))
    info["same_input_id"]=stamp([case["start"],case["prompts"]["bonus"],case["options"],case["penalty"]])
    for a in ("terminal","bonus"):
        info[a+"_move"]=action_text(case["observed"][a])
    for a in ARMS:
        raw=results[a]
        assert set(raw)==set(case["prompts"])
        for v in ("terminal","bonus","blank","opposite"):
            info[a+"_given_"+v]=action_text(action(case,raw,v)) if v in raw else None
            info[a+"_margin_"+v]=contrast(case,raw,v) if v in raw else None
    info["reproduced"]=int(all(info[a+"_given_"+a]==info[a+"_move"] for a in ("terminal","bonus")))
    return info


def main():
    data=read_observations()
    for a in ARMS:
        for n in (*WINDOWS,3,0):verified_rows(a,n)
    cases=build_cases([*WINDOWS,3,0])
    signature=stamp(cases)
    scores={}
    for a in ARMS:
        outcome=read_json(ROOT/"frozen"/(a+".json"))
        assert outcome["meta"]==dict(inputs=signature,script=sha(HERE/"size9_flip.py"),
                                     weights=sha(adapter(a)/"adapter_model.safetensors"))
        scores[a]=outcome["logits"]
        for kind in cases:assert len(scores[a][kind])==len(cases[kind])
    def inputs(kind,i):
        return {a:scores[a][kind][i] for a in ARMS}
    first=[first_row(case,inputs("first",i),data) for i,case in enumerate(cases["first"])]
    assert len(first)==755
    pivotal=[pivotal_row(case,inputs("pivotal",i)) for i,case in enumerate(cases["pivotal"])]
    totals=read_json(OUT/"summary.json")
    expected=sum(len(w["bonus-terminal"][status]) for w in totals["windows"].values() for status in ("new","lost"))
    assert expected==len(pivotal)
    write_csv(OUT/"paired-prompts.csv",first)
    if pivotal:write_csv(OUT/"divergences.csv",pivotal)
    else:(OUT/"divergences.csv").write_text("key,window,first_difference\n",encoding="utf-8-sig")
    result=dict(inputs_sha256=signature,pivotal=dict(n=len(pivotal),
                unique=len({r["same_input_id"] for r in pivotal}),
                same=sum(r["same_sentence"] for r in pivotal),matched=sum(r["reproduced"] for r in pivotal)))
    for group in ("all","official","custom"):
        out=frozen_stats([r for r in first if group=="all" or r["source"]==group])
        result[group]=out
        print("Verified alternatives",group,out["verified"],"of",out["n"])
        print("Frozen decisions",[(a,out[a]["reproduces"],out[a]["tested"]["confirmed_hit"],
                 out[a]["tested"]["refuted_hit"],out[a]["tested"]["changed"]) for a in ARMS])
    print("Outcome changes",result["pivotal"])
    save(OUT/"frozen.json",result)


if __name__=="__main__":
    main()
