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
    assert (data["all"]["rl"]["full"],data["all"]["tuned"]["full"])==(5,4)
    assert len(change["gain"])==17 and len(change["loss"])==6
    assert decimal(change["lo"])=="-0.49" and decimal(change["hi"])=="3.96"
    numbers={}
    for s in ("base","sft","old","repeat","tuned","rl"):
        for name,suffix in (("all","All"),("official","Off"),("custom","Cus")):
            row=data[name][s]
            assert row["n"]=={"all":177,"official":87,"custom":90}[name]
            numbers[s+suffix]=decimal(row["mean"])
    numbers["mainDelta"]=decimal(change["delta"],True)
    with (HERE/"windows.csv").open(encoding="utf-8-sig",newline="") as handle:
        summary={(r["stage"],int(r["k"])):r for r in csv.DictReader(handle) if r["group"]=="all"}
    for k,n,values,split in ((1,177,[55,82,84,94,85],[94,0]),(3,172,[13,21,27,31,30],[23,8]),
            (5,158,[6,10,10,10,15],[2,8]),(7,140,[1,2,3,4,4],[3,1]),(10,109,[1,2,2,2,2],[1,1])):
        x=summary["rl",k]
        assert int(x["n"])==n
        assert [int(summary[s,k]["reached"]) for s in ("base","sft","tuned","rl","repeat")]==values
        assert [int(x["observed_wins"]),int(x["assumed_wins"])]==split
    assert [data["all"][s]["openings"] for s in ("tuned","rl")]==[17,19]
    assert all(data["official"][s]["openings"]==0 for s in ("tuned","rl"))
    assert [decimal(data["all"][s]["mean"]) for s in ("tuned","rl_rule","rl_move","rl")]==["13.21","12.99","14.74","14.74"]
    assert results["comparisons"]["all"]["rl_move-rl"]["same"]==177
    assert results["comparisons"]["all"]["rl-tuned"]["new_full"]==["cn04-c-01"]
    for s,n in (("tuned",21),("rl",32)):
        d=results["diagnostics"]["all"][s]
        assert d["switch_n"]==92 and d["switch_wins"]==n
    with (HERE/"levels.csv").open(encoding="utf-8-sig",newline="") as handle:
        levels={r["key"]:r for r in csv.DictReader(handle)}
    ex=levels["re86-official-l08"]
    assert ex["m"]=="220" and ex["rl_trace"]=="1+ 6+ 11- 7+ 8-" and decimal(float(ex["rl_points"]))=="50.47"
    assert levels["cn04-c-01"]["rl_k"]=="3" and levels["cn04-c-01"]["tuned_k"]=="1"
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
    seeds=results["extra"]["all"]["streams"]
    values=[data[s]["mean"] for s in ("rl","seedb","seedc")]
    assert abs(mean(values)-seeds["mean"])<1e-8 and abs(stdev(values)-seeds["sd"])<1e-8
    numbers["repMean"]=decimal(seeds["mean"])
    numbers["repSD"]=decimal(seeds["sd"])
    numbers["repDelta"]=decimal(seeds["paired"]["delta"],True)
    swap=results["extra"]["all"]["cross"]
    numbers["swapRule"]=decimal(swap["rule"]["delta"],True)
    numbers["swapMove"]=decimal(swap["move"]["delta"],True)
    numbers["swapTotal"]=decimal(swap["joint"]["delta"],True)
    assert numbers["swapTotal"]=="+1.53"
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
