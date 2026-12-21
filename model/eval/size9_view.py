"""Make one offline report with both model sizes on verified native frames."""
import argparse
import csv
import json
import base64
import hashlib
from pathlib import Path
from collections import Counter
from size9_verify import HERE,OUT,read_json,WINDOWS
import last_view_data as small
import size9_view_data as large
from size9_analysis import DISPLAY, ARMS
from perception import action_text


def matches(cache,requested,ref):
    if not cache.is_file():return False
    data=read_json(cache)
    if not set(requested)<={r["k"] for r in data["items"]}:return False
    for n in requested:
        index=[r for r in data["items"] if r["k"]==n]
        assert len(index)==177
        for j,a in enumerate(ARMS):
            traced=ref.verified_rows(a,n)[0]
            for item,g in zip(index,traced,strict=True):
                t=item["series"][j]
                assert g["key"]==item["key"] and t["status"]==g["status"]
                assert [m[1] for m in t["moves"]]==[v["rule"] for v in g["notes"]]
                assert [m[0] for m in t["moves"]]==[ref.action_text(s[0]) for s in g["steps"]]
                assert len(t["frames"])==len(t["moves"])+1
                assert hashlib.sha256(item["request"].encode()).hexdigest()==g["notes"][0]["history"]
                assert hashlib.sha256(t["decision"].encode()).hexdigest()==g["notes"][0]["decision"]
    return True


def prepare(ref,windows,force):
    cache=ref.CACHE/"archive.json"
    if force or not matches(cache,windows,ref):
        ref.generate(windows)
        assert matches(cache,windows,ref)
    return read_json(cache)


def combine(windows,force):
    data4=prepare(small,windows,False)
    data9=prepare(large,windows,force)
    png=[]
    by_image={}
    items=[]
    reference={(r["k"],r["key"]):r for r in data4["items"]}
    paths={}
    if (OUT/"paths.csv").is_file():
        cand=read_json(OUT/"checked"/"optimal-actions.json")
        with (OUT/"paths.csv").open(encoding="utf-8-sig",newline="") as f:
            by_case={(int(r["window"]),r["key"]):r for r in csv.DictReader(f)}
        for entry in cand["rows"]:
            idx=entry["window"],entry["key"]
            row=by_case[idx]
            choices=[action_text(a["a"]) for a in entry["actions"] if a["suffix"] is not None]
            series=[]
            for s in ("4B","9B"):
                for a in ARMS:
                    label=s+"_"+a+"_"
                    n=int(row[label+"kept"])
                    continuation=[action_text(int(v)) for v in row[label+"witness"].split()]
                    assert len(continuation)==(idx[0]-n if n else 0)
                    series.append([n,continuation])
            assert len(choices)==int(row["n_optimal"])
            paths[idx]=[int(row["n_options"]),choices,series]
        assert len(paths)==241
    if set(windows)==set(DISPLAY):assert paths and (OUT/"paired-prompts.csv").is_file()
    probes={}
    if (OUT/"paired-prompts.csv").is_file():
        for source in (HERE/"last-study",OUT):
            with (source/"paired-prompts.csv").open(encoding="utf-8-sig",newline="") as f:
                for r in csv.DictReader(f):
                    cols=[r["bonus_"+a] or "-" for a in ("bonus","opposite","blank")]
                    probes.setdefault((int(r["window"]),r["key"]),[]).extend(cols)
        assert len(probes)==755 and all(len(v)==6 for v in probes.values())
    expected=read_json((OUT if set(windows)==set(DISPLAY) else OUT/"partial")/"scale.json")
    for y in data9["items"]:
        k=y["k"]
        if k not in windows:continue
        x=reference[k,y["key"]]
        fields={lab:v for lab,v in x.items() if lab!="series"}
        assert fields=={lab:v for lab,v in y.items() if lab!="series"}
        if (k,y["key"]) in probes:fields["probes"]=probes[k,y["key"]]
        if (k,y["key"]) in paths:fields["routes"]=paths[k,y["key"]]
        fields["series"]=[]
        for entry,dataset in ((x,data4),(y,data9)):
            for g in entry["series"]:
                indexes=[]
                for i in g["frames"]:
                    code=dataset["png"][i]
                    if code not in by_image:
                        assert base64.b64decode(code)[:8]==b"\x89PNG\r\n\x1a\n"
                        by_image[code]=len(png)
                        png.append(code)
                    indexes.append(by_image[code])
                fields["series"].append(dict(g,frames=indexes))
        assert len(set(g["frames"][0] for g in fields["series"]))==1
        if "routes" in fields:
            for trace,(n,_) in zip(fields["series"],fields["routes"][2],strict=True):
                assert bool(trace["won"])==(n==k)
                assert (trace["moves"][0][0] in fields["routes"][1])==(n>0)
        items.append(fields)
    for k in windows:
        window=[r for r in items if r["k"]==k]
        assert len(window)==177
        checked=expected["windows"][str(k)]["all"]["totals"]
        for j,name in enumerate(["4B","9B"]):
            for i,arm in enumerate(ARMS):
                assert sum(r["series"][3*j+i]["won"] for r in window)==checked[name+"_"+arm]
    print("Verified",len(items),"matched pairs of levels and budgets,",len(png),"unique frames",flush=True)
    return dict(items=items,png=png)


def render(windows,force):
    merged=combine(windows,force)
    text=json.dumps(merged,ensure_ascii=False,separators=(",",":")).replace("</","<\\/")
    template=(OUT/"viewer-template.html").read_text(encoding="utf-8")
    assert template.count("<!--DATA-->")==1
    dest=(OUT if set(windows)==set(DISPLAY) else OUT/"partial")/"review.html"
    dest.write_text(template.replace("<!--DATA-->",text),encoding="utf-8")
    print("Saved report",dest,dest.stat().st_size,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--windows",nargs="+",type=int,default=list(DISPLAY))
    p.add_argument("--refresh",action="store_true")
    args=p.parse_args()
    render(args.windows,args.refresh)
