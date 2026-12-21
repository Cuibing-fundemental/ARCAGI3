"""Build an offline viewer from archived test decisions and re-rendered native frames."""
import sys
import json
import argparse
from multiprocessing import get_context

from size9_analysis import verified_rows, DISPLAY, ARMS, IDS, starting_table, immediate_prediction
from size9_verify import OUT, Episode, digest, LEVELS, WINDOWS
from last_reward import evidence,parse
from last_history import snapshot, action_prompt, sha
from perception import action_text
from world import HERE
sys.path.append(str(HERE/"sft-talk"))
from viewer_data import encode

CACHE=HERE/"artifacts"/"size9-study"


def replay(task):
    key,n,records,assessments,probe=task
    ref=LEVELS[key]
    start=records[0]["prefix"]
    item={"k":n,"key":key,"source":ref["source"],"length":len(ref["path"]),"prefix":start,
          "limit":records[0]["limit"],"series":[]}
    item["history"]=[action_text(a) for a in ref["path"][max(0,start-9):start]]
    item["reference"]=[action_text(a) for a in ref["path"][start:]]
    images={}
    for i,rec in enumerate(records):
        e=Episode(key).prefix(start)
        assert rec["start"]==records[0]["start"]==digest(e.grid)
        row,prompt=snapshot(e)
        if i==0:item["request"]=prompt
        assert item["request"]==prompt
        initial=rec["notes"][0]
        decision=action_prompt(row,initial["rule"])
        assert sha(prompt)==initial["history"] and sha(decision)==initial["decision"]
        moves=[]
        hashes=[]
        for j,(s,note) in enumerate(zip(rec["steps"],rec["notes"],strict=True)):
            h=digest(e.grid)
            if h not in images:images[h]=encode(e.grid)
            hashes.append(h)
            grade=evidence(key,e.frames,e.history,note["rule"],"test")
            if not j:assert assessments[i]==grade
            pred=parse(note["rule"])
            moves.append([action_text(s[0]),note["rule"],pred,grade["local"],grade["external"],round(grade["reward"]*100,2)])
            e.play(s[0])
            assert s[1]==digest(e.grid)
        h=digest(e.grid)
        hashes.append(h)
        if h not in images:images[h]=encode(e.grid)
        prediction=None
        if probe is not None:
            assert probe["start"]==hashes[0]
            checked=immediate_prediction(probe,rec["notes"][0]["rule"],rec["steps"][0][0])
            prediction=[checked["probe_hit"],checked["probe_n"]]
        item["series"].append({"moves":moves,"frames":hashes,"won":int(rec["status"]=="advance"),
                               "status":rec["status"],"probe":prediction,"decision":decision})
    return item,images


def generate(windows):
    index={}
    frames=[]
    all_items=[]
    for k in windows:
        pairs=[verified_rows(a,k) for a in ARMS]
        jobs=[(key,k,[pair[0][i] for pair in pairs],[pair[1]["first"][i] for pair in pairs],
               starting_table().get((key,k)) if k in WINDOWS else None) for i,key in enumerate(IDS)]
        with get_context("fork").Pool(5,maxtasksperchild=12) as pool:
            for item,images in pool.imap(replay,jobs,chunksize=3):
                for h,img in images.items():
                    if h not in index:
                        index[h]=len(frames)
                        frames.append(img)
                for p in item["series"]:p["frames"]=[index[h] for h in p["frames"]]
                all_items.append(item)
        print("Prepared",k,len(all_items),"states",len(frames),"unique frames",flush=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    path=CACHE/"archive.json"
    path.write_text(json.dumps(dict(items=all_items,png=frames),ensure_ascii=False,separators=(",",":")),encoding="utf-8")


def render(preview):
    target=OUT/"partial/review.html" if preview else OUT/"review.html"
    payload=(CACHE/"archive.json").read_text(encoding="utf-8").replace("</","<\\/")
    template=(OUT/"viewer-template.html").read_text(encoding="utf-8")
    assert template.count("<!--DATA-->")==1
    target.write_text(template.replace("<!--DATA-->",payload),encoding="utf-8")
    print("Exported offline report",target.stat().st_size,"bytes",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--reuse",action="store_true")
    p.add_argument("--windows",type=int,nargs="+",default=list(DISPLAY))
    cfg=p.parse_args()
    if not cfg.reuse:generate(cfg.windows)
    render(set(cfg.windows)!=set(DISPLAY))
