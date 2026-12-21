"""Validate all comparisons and export a compact evidence file."""
import json,hashlib,zipfile
from pathlib import Path
from collections import Counter
from play import DEST, HERE, b, keys, SEEDS, ARMS

def paired():
    summaries={}
    paths=[]
    assert b.read_json(DEST/"controls.json")==keys()
    for protocol in ["full","tail5","beam4-768","manual"]:
        rows={}
        for p in sorted((DEST/protocol).glob("*.json")):
            d=b.read_json(p)
            if protocol=="beam4-768" and d["key"].startswith("bp35"): assert d["version"]==3
            rows[d["key"],d["seed"],d["arm"]]=d
        summaries[protocol]=rows
    data=[]
    for level in keys():
        for protocol in ["full","tail5","beam4-768"]:
            for seed in (SEEDS[:3] if protocol=="beam4-768" else SEEDS):
                data.append({"protocol":protocol,"level":level,"seed":seed})
                variants=summaries[protocol]
                choices={a:variants[level,seed,a] for a in ARMS}
                if protocol=="beam4-768":
                    choices.update({a:summaries["manual"][level,seed,a] for a in ["no_manual","base_manual"]})
                for field in ["budget","start","prefix","width"]:
                    assert len({d.get(field) for d in choices.values()})==1
                for a,d in choices.items():
                    data[-1][a]=dict(state=d["status"],length=len(d["steps"]),calls=d.get("expansions",len(d["steps"])))
    b.save(DEST/"paired.json",data)
    rows=[r for r in data if r["protocol"]=="beam4-768"]
    for name in ["none","base","general","no_manual","base_manual"]:
        print(name,Counter(d["level"] for d in rows if d[name]["state"]=="advance"))
        print("Pairs",Counter((d["general"]["state"]=="advance",d[name]["state"]=="advance") for d in rows))
    for protocol,group in summaries.items():
        for d in group.values():
            if d["status"]=="advance":
                p=DEST/"verified"/f'{protocol}.{d["key"]}.{d["seed"]}.{d["arm"]}.npz'
                assert p.exists()
    print("Matched and verified",len(data),"paired starts")

def pack():
    all_paths=[p for p in DEST.rglob("*") if p.is_file() and p.suffix in (".json",".npz")]
    all_paths+=[HERE/(s+".py") for s in ["play","play_search","play_manual","check_play","play_probe"]]
    dest=HERE/"results"/"play-evidence.zip"
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(all_paths): z.write(p,p.relative_to(HERE).as_posix())
    with zipfile.ZipFile(dest) as z: assert z.testzip() is None
    print(len(all_paths),dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())

if __name__=="__main__":
    paired()
    pack()
