"""Package independently replayed screens in a self-contained HTML report."""
from pathlib import Path
import zlib, base64, multiprocessing as mp, json, os, hashlib
import numpy as np
from world import HERE, DS, keys, LEVELS, Episode, group, digest, read_json, save
from analyze import OUT
from perception import build

def encode_job(args):
    name,record=args
    key=record["key"]
    target=HERE/"artifacts/replay"/name
    target.mkdir(exist_ok=True,parents=True)
    stamp=hashlib.sha256(json.dumps(record).encode()).hexdigest()[:12]
    file=target/f"{key}-{stamp}.json"
    if file.exists(): return read_json(file)
    e=Episode(key)
    assert not record["prefix"] and record["start"]==digest(e.grid)
    chunks=[e.grid.tobytes()]
    for a,h,*_ in record["steps"]:
        e.play(a)
        assert digest(e.grid)==h
        chunks.append(e.grid.tobytes())
    assert e.status==record["status"]
    raw=b"".join(chunks)
    coded=base64.b64encode(zlib.compress(raw,6)).decode()
    assert zlib.decompress(base64.b64decode(coded))==raw
    obj=dict(actions=[v[0] for v in record["steps"]],top=[v[2] for v in record["steps"]],
        state=e.status,frames=coded)
    save(file,obj)
    return obj

def main():
    data=read_json(OUT/"sft-results.json")["scores"]
    labels=read_json(HERE/"review.json")
    pack={k:dict(budget=LEVELS[k]["budget"],ref=LEVELS[k]["path"],src=LEVELS[k]["source"],
          path={},group=group(k)) for k in keys("test")}
    rows={}
    for tag in labels["names"]:
        if tag not in data or "full" not in data[tag]: continue
        path=HERE/"runs"/(tag.replace("-","/") if "-" in tag else "controls/"+tag)
        records=read_json(path/"test-full.json")
        with mp.get_context("fork").Pool(5,maxtasksperchild=10) as pool:
            verified=pool.map(encode_job,[(tag,r) for r in records],chunksize=3)
        for r,v in zip(records,verified): pack[r["key"]]["path"][tag]=v
        rows[tag]={}
        for name in ("full","tail1","tail3","tail5"):
            if name not in data[tag]: continue
            rows[tag][name]={s:data[tag][name][s]["wins"] for s in ("all","official","custom")}
        if "rules" in data[tag]:
            rows[tag].update(extract=data[tag]["rules"]["all"]["exact"],transfer=data[tag]["rules"]["all"]["transfer"])
            rows[tag]["manual"]=read_json(path/"manual.json")["text"]
        if "actions" in data[tag]: rows[tag].update(data[tag]["actions"]["all"])
        print("Replayed",tag,len(records),flush=True)
    doc=(HERE/"review-template.html").read_text()
    obj=dict(rows=rows,levels=pack,labels=labels)
    payload=json.dumps(obj,ensure_ascii=False,separators=(",",":")).replace("</","<\\/")
    (OUT/labels["filename"]).write_text(doc.replace("<!--PAYLOAD-->",payload))
    print("Report payload bytes",len(payload.encode()))

if __name__=="__main__": main()
