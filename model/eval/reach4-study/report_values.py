"""Build the slide number macros from verified result records, with no ML dependencies."""
from pathlib import Path
import argparse
import csv
import json
from statistics import mean,stdev

HERE=Path(__file__).resolve().parent
TEX=HERE/"tex"


def document(p):
    return json.loads((HERE/p).read_bytes())


def decimal(v,signed=False):
    if abs(v)<.0000001:v=0.
    return format(v,"+.2f" if signed else ".2f")


def basic(results):
    data=results["groups"]
    change=results["comparisons"]["all"]["rl-tuned"]
    assert (data["all"]["rl"]["full"],data["all"]["tuned"]["full"])==(5,5)
    assert len(change["gain"])==16 and len(change["loss"])==9
    assert decimal(change["lo"])=="-2.35" and decimal(change["hi"])=="2.43"
    numbers={}
    for s in ("base","sft","old","repeat","tuned","rl"):
        for name,suffix in (("all","All"),("official","Off"),("custom","Cus")):
            row=data[name][s]
            assert row["n"]=={"all":177,"official":87,"custom":90}[name]
            numbers[s+suffix]=decimal(row["mean"])
    numbers["mainDelta"]=decimal(change["delta"],True)
    for k,n,values,split in ((1,177,[55,82,84,94,85],[46,48]),(3,172,[12,23,28,31,31],[20,11]),
            (5,158,[7,10,10,9,15],[6,3]),(7,140,[2,2,3,3,4],[2,1]),(10,109,[2,2,2,2,3],[2,0])):
        x=results["windows"][str(k)]
        assert x["n"]==n and [x[s+"_wins"] for s in ("base","sft","tuned","rl","repeat")]==values
        assert [x["rl_official"],x["rl_custom"]]==split
    training=document("checked/training.json")
    sft=training["sft"]["stats"]
    assert (sft["actions"],sft["rules"],sft["not_in_menu"])==(3335,2947,267)
    assert training["rl"]["total"]["trials"]==10464
    assert [d["mixed"] for d in document("feedback.json")["all"]["matched"]]==[82,60,37,27,12,9,9,7,3,3]
    assert [decimal(d["validation"][0]) for key in ("sft","rl") for d in
            training[key]["adapter"]["selection"]["candidates"]]==["17.47","14.49","21.76","19.38","19.61"]
    return numbers


def additional(results):
    data=results["groups"]["all"]
    numbers={}
    for s in ("rl","seedb","seedc","bonus","credit"):
        numbers[s+"Score"]=decimal(data[s]["mean"])
        numbers[s+"Full"]=str(data[s]["full"])
        numbers[s+"Delta"]=decimal(data[s]["mean"]-data["tuned"]["mean"],True)
    for s in ("bonus","credit"):
        numbers[s+"Relative"]=decimal(data[s]["mean"]-data["rl"]["mean"],True)
    seeds=document("streams.json")["groups"]["all"]
    values=[data[s]["mean"] for s in ("rl","seedb","seedc")]
    assert abs(mean(values)-seeds["mean"])<1e-8 and abs(stdev(values)-seeds["sd"])<1e-8
    numbers["repMean"]=decimal(seeds["mean"])
    numbers["repSD"]=decimal(seeds["sd"])
    numbers["repDelta"]=decimal(seeds["delta"],True)
    swap=document("swap.json")["paired"]
    numbers["swapRule"]=decimal(swap["rule_average"]["delta"],True)
    numbers["swapMove"]=decimal(swap["move_average"]["delta"],True)
    numbers["swapTotal"]=decimal(swap["joint"]["delta"],True)
    assert numbers["swapTotal"]=="+0.34"
    credit=document("checked/credit-training.json")
    numbers["creditAt"]=str(int(credit["adapter"]["selection"]["tag"].split("-")[-1]))
    assert numbers["creditAt"] in ("5","10")
    return numbers


def encode(numbers):
    head="% Generated from the verified stage table.\n"
    assert all(k.isascii() and k.isalpha() for k in numbers)
    return head+"".join("\\def\\"+k+"{"+n+"}\n" for k,n in numbers.items())


def emit(check=False):
    records=document("results.json")
    files={"scores.tex":basic(records)}
    if "seedc" in records["stages"]:files["extra_numbers.tex"]=additional(records)
    total=0
    for file,values in files.items():
        path=TEX/file
        if check:assert path.read_text(encoding="utf-8")==encode(values)
        else:path.write_text(encode(values),encoding="utf-8")
        total+=len(values)
    print("Checked" if check else "Wrote",total,"slide fields",list(files))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    emit(p.parse_args().check)
