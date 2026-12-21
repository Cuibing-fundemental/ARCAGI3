"""Recompute the talk's counts from saved decisions and render native game states."""
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
import csv
import json
import struct
import sys
import zlib

FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parent
sys.path.insert(0, str(ROOT))
from world import LEVELS, DS, DB, Episode, digest, keys, read_json
from perception import action_text
from analyze import paired

OUT = FOLDER / "evidence"
IMAGES = FOLDER / "tex/figures"
OUT.mkdir(parents=True, exist_ok=True)
IMAGES.mkdir(parents=True, exist_ok=True)
PALETTE = ("ffffff", "cccccc", "999999", "666666", "333333", "000000", "e53aa3",
           "ff7bcc", "f93c31", "1e93ff", "88d8f1", "ffdc00", "ff851b", "921231", "4fcc30", "a356d6")

def chunk(kind, data):
    return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data))

def board(name, grid, scale=12):
    assert grid.shape == (64,64) and grid.min()>=0 and grid.max()<16
    header = struct.pack(">IIBBBBB", 64*scale,64*scale,8,3,0,0,0)
    pixels=b"".join((b"\0"+b"".join(bytes([int(v)])*scale for v in row))*scale for row in grid)
    data=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",header)+chunk(b"PLTE",bytes.fromhex("".join(PALETTE)))
    data+=chunk(b"IDAT",zlib.compress(pixels,9))+chunk(b"IEND",b"")
    (IMAGES/(name+".png")).write_bytes(data)

def load_stage(size,stage,mode):
    path=ROOT/"runs"/("main"+size)/stage
    file=path/("test-"+mode+".json")
    archive=read_json(path/"verified.json")[file.name]
    assert archive["sha256"]==sha256(file.read_bytes()).hexdigest() and archive["candidates"]
    episodes=read_json(file)
    assert len(episodes)==177 and [r["key"] for r in episodes]==keys("test")
    return {r["key"]:r for r in episodes}

def source_counts():
    by={s:Counter() for s in ("official","custom")}
    for key,meta in LEVELS.items():
        by[meta["source"]][meta["split"]]+=1
    records=read_json(DB/"official_paths.json")
    assert len(records)==183 and all(x["guid"].endswith(".recording") for x in records.values())
    check=Counter()
    for path in sorted((DB/"custom").glob("*/*.json")):
        if path.stem in list("abc"):
            for r in read_json(path)["verification"]:
                check[r["native_win"] and r["native_reset"] and r["bfs_steps"]==len(r["actions"])]+=1
    assert check=={True:270},check
    for q in read_json(DS/"rule_train.json"):
        by[q["name"].split("-")[0]]["rules"]+=1
    for x,y in zip(read_json(DS/"actions_train.json"),read_json(DS/"labels_train.json"),strict=True):
        assert x["key"]==y["key"] and x["t"]==y["t"] and LEVELS[x["key"]]["split"]=="train"
        bucket=by[LEVELS[x["key"]]["source"]]
        bucket.update(steps=1,kept=int(bool(y["same"])))
    for counts in by.values():
        counts.update(examples=counts["kept"]+counts["rules"])
    assert [by[k]["examples"] for k in ("official","custom")]==[4013,2208]
    return by

def category(key):
    path=LEVELS[key]["path"]
    if len(path)<3:return "shorter_than_three"
    return "identical" if len(set(path[-3:]))==1 else "switched"

def outcome(r):
    return int(r["status"]=="advance")

def all_results():
    out={}
    detail=[]
    summary=read_json(ROOT/"results/sft-results.json")
    for size in "49":
        tag="main"+size
        data=defaultdict(Counter)
        for mode in ("full","tail1","tail3","tail5"):
            a,b=(load_stage(size,stage,mode) for stage in ("base","sft"))
            for key in keys("test"):
                x,y=a[key],b[key]
                assert (x["start"],x["prefix"],x["limit"])==(y["start"],y["prefix"],y["limit"])
                before,after=outcome(x),outcome(y)
                groups=[mode,mode+"_"+LEVELS[key]["source"]]
                if mode=="tail3":
                    n=len(LEVELS[key]["path"])
                    assert x["prefix"]==max(n-3,0) and x["limit"]==min(3,LEVELS[key]["budget"]-x["prefix"])
                    groups+=["end_"+category(key),"prefix" if n>3 else "no_prefix"]
                    detail.append(dict(size=size,key=key,source=LEVELS[key]["source"],expert_steps=n,
                         prefix=x["prefix"],category=category(key),base=before,sft=after,
                         reference=" ".join(map(action_text,LEVELS[key]["path"][-3:])),
                         base_moves=" ".join(action_text(t[0]) for t in x["steps"]),
                         sft_moves=" ".join(action_text(t[0]) for t in y["steps"])))
                for group in groups:
                    data[group].update(n=1,base=before,sft=after,gained=int(after>before),
                                       lost=int(before>after),delta=after-before)
            for name,stage in (("base",a),("sft",b)):
                assert summary["scores"][tag+"-"+name][mode]["all"]["wins"]==sum(map(outcome,stage.values()))
        assert sum(data["end_"+c]["n"] for c in ("identical","switched","shorter_than_three"))==177
        delta=paired([LEVELS[t["key"]]["game"] for t in detail if t["size"]==size],
                     [t["sft"]-t["base"] for t in detail if t["size"]==size])
        out[tag]=dict(data,paired=delta)
        print("Tail-three groups",tag,data["tail3"],data["end_identical"],data["end_switched"],data["end_shorter_than_three"])
    with (OUT/"tail3.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0]))
        w.writeheader()
        w.writerows(detail)
    return out

def render_examples():
    shots={}
    for key in ["ls20-a-04","ls20-b-04","ls20-c-04","ls20-official-l06","sp80-c-01","vc33-c-02"]:
        path=LEVELS[key]["path"]
        episode=Episode(key)
        board(key+"-start",episode.grid)
        assert digest(episode.grid)==LEVELS[key]["start"]
        if key in ("ls20-c-04","ls20-official-l06","sp80-c-01"):
            position=len(path)-3
            episode.prefix(position)
            board(key+"-handoff",episode.grid)
            shots[key]={"prefix":position,"reference_length":len(path),"initial":digest(episode.grid)}
            for stage in ("base","sft"):
                item=load_stage("4",stage,"tail3")[key]
                sim=Episode(key).prefix(position)
                assert digest(sim.grid)==item["start"]==shots[key]["initial"]
                for i,(z,h,*_) in enumerate(item["steps"],1):
                    sim.play(z)
                    assert digest(sim.grid)==h
                    if stage=="sft":
                        board(f"{key}-move{i}",sim.grid)
                assert (sim.status=="advance")==bool(outcome(item))
                shots[key][stage]=dict(moves=[action_text(t[0]) for t in item["steps"]],end=item["status"])
    return shots

def motivation():
    folder=ROOT/"runs/main4/rl"
    rec=read_json(folder/"verified-rl.json")
    assert rec["candidates"] and rec["count"]==2808
    data=defaultdict(list)
    for f in (folder/"rollouts").glob("*.json"):
        for r in read_json(f):
            if r["tail"]==0 and len(LEVELS[r["key"]]["path"])>15:
                data[r["key"]].append(outcome(r))
    assert len(data)==72 and all(len(v)==6 for v in data.values())
    assert sum(map(sum,data.values()))==3 and sum(any(v) for v in data.values())==1
    wins=[sum(map(outcome,load_stage("4",stage,"full").values())) for stage in ("sft","rl")]
    assert wins==[5,5]
    return dict(reference_long_levels=len(data),trials=sum(map(len,data.values())),
                successes=sum(map(sum,data.values())),all_failed=sum(not any(v) for v in data.values()),
                sft_and_after_one_rl_round=wins)

def sample():
    q=next(r for r in read_json(DS/"rule_train.json") if r["name"]=="custom-ls20" and r["kind"]=="effect"
           and r["labels"]==["key 1","key 2"] and r["margins"]==[0,-4,-1] and r["names"][1]=="color 12 mean y" and len(r["examples"])==4)
    assert q["y"]==3
    return q

if __name__=="__main__":
    payload=dict(sources=source_counts(),results=all_results(),examples=render_examples(),
                 motivation=motivation(),rule=sample())
    (OUT/"measures.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n")
    print("Verified source counts",payload["sources"])
    print("Replayed selected cases",payload["examples"])
    print("Reference check",payload["motivation"])
