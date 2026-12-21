"""Archive every request/response, verifying the exact teacher payload against the cache."""
import argparse
import collections
import hashlib
import json
import os
import time
import zipfile
from teacher9 import BASE, EFFORT, INSTRUCTION, MODEL, OUT, parse, cached, cache_path, classify, fingerprint

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def check_request(path,states):
    record=json.loads(path.read_bytes())
    row=states[record["key"],record["t"]]
    assert record["endpoint"]==BASE+"/chat/completions"
    assert set(record)=={"request","endpoint","key","t"}
    req=record["request"]
    assert req["model"]==MODEL and req["reasoning_effort"]==EFFORT and req["thinking"]=={"type":"enabled"}
    assert req["messages"]==[{"role":"system","content":INSTRUCTION},{"role":"user","content":row["text"]}]
    assert set(req)<=set("model messages max_tokens reasoning_effort thinking stream stream_options".split())
    assert req["max_tokens"] in (32768,65536,98304)
    return row,req

def process(partial=False):
    os.umask(0o077)
    states={(r["key"],r["t"]):r for r in json.loads((OUT/"suffix.json").read_text())}
    from freeze9 import selection
    cutoff=selection()
    accepted_ids={r['raw_id'] for r in cutoff.values()}
    cache={}
    for row in states.values():
        if (row['key'],row['t']) not in cutoff:continue
        if not cache_path(row).exists():continue
        data=cached(row)
        assert data["raw_id"] not in cache
        cache[data["raw_id"]]=data
    if not partial:
        assert len(states)==2303 and len(cache)==463 and set(cache)==accepted_ids
    folder=OUT/"raw"
    dest=OUT/"api-archive"
    dest.mkdir(mode=0o700,exist_ok=True)
    grouped=collections.defaultdict(list)
    for path in folder.iterdir():
        if path.is_file():grouped[path.name.split(".",1)[0]].append(path)
    events=[]
    totals=collections.Counter()
    started=time.monotonic()
    selected={}
    for rid,files in sorted(grouped.items(),key=lambda kv:kv[0].rsplit("-",1)[1]):
        if partial and rid not in cache:continue
        request=folder/(rid+".request.json")
        row,req=check_request(request,states)
        rest=[p for p in files if p!=request]
        item=dict(raw_id=rid,key=row["key"],t=row["t"],k=row["k"],limit=req["max_tokens"],
                  selected=rid in cache,stream=bool(req.get("stream")),files={})
        for p in files:
            item["files"][p.name]=dict(bytes=p.stat().st_size,sha256=digest(p))
            totals["bytes"]+=p.stat().st_size
        totals["requests"]+=1
        assert rest
        bodies=[p for p in rest if ".response." in p.name]
        if not bodies:
            assert rid not in cache
            item["status"]=next((p.name[len(rid)+1:].split(".",1)[0] for p in rest if not p.name.endswith(".part")),"partial")
        else:
            assert len(bodies)==1
            try:obj=parse(bodies[0].read_bytes())
            except (ValueError,KeyError,IndexError,AssertionError):
                assert rid not in cache
                item["status"]="invalid_stream"
            else:
                if not obj.get("choices"):
                    assert rid not in cache
                    item["status"]="provider_error"
                else:
                    choice=obj["choices"][0]
                    msg=choice["message"]
                    usage=obj.get("usage") or {}
                    reason=(msg.get("reasoning_content") or "").strip()
                    answer=(msg.get("content") or "").strip()
                    item.update(model=obj["model"],finish=choice["finish_reason"],answer=answer,
                                reasoning_sha=fingerprint(reason),reasoning_chars=len(reason),usage=usage)
                    totals["prompt_tokens"]+=usage.get("prompt_tokens",0)
                    totals["completion_tokens"]+=usage.get("completion_tokens",0)
                    reasoning=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                    if reasoning is not None:
                        totals["reported_reasoning_tokens"]+=reasoning
                        totals["reported_reasoning_count"]+=1
                    item["status"]="outside_"+str(item["finish"])
                    if rid in cache:
                        d=cache[rid]
                        assert d["model"]==obj["model"]==MODEL
                        assert (d["key"],d["t"])==(row["key"],row["t"])
                        assert d["reasoning"]==reason and d["answer"]==answer and d["finish"]==choice["finish_reason"]
                        assert d["limit"]==req["max_tokens"] and d["prompt_sha"]==fingerprint(row["text"])
                        assert d["completion_tokens"]==usage.get("completion_tokens",0)
                        assert d["prompt_tokens"]==usage.get("prompt_tokens",0)
                        item["status"]="main_"+classify(row,d)
                        if item["status"]=="main_accepted":
                            selected[row["key"],row["t"]]=(answer,item["reasoning_sha"],d["prompt_sha"])
                        totals["main"]+=1
                        totals["main_completion_tokens"]+=usage["completion_tokens"]
                        totals["main_reasoning_tokens"]+=reasoning
                        totals["main_prompt_tokens"]+=usage["prompt_tokens"]
        totals[item["status"]]+=1
        events.append(item)
        if len(events)%100==0:print("Checked",len(events),round(time.monotonic()-started,2),flush=True)
    assert set(cache)=={e["raw_id"] for e in events if e["selected"]}
    print("API inventory",dict(totals),flush=True)
    if partial:return
    verified=json.loads((OUT/"verified.json").read_text())
    assert len(verified)==len(selected)==totals["main_accepted"]
    assert selected=={(r["key"],r["t"]):(r["answer"],fingerprint(r["reasoning"]),r["prompt_sha"]) for r in verified}
    path=dest/"deepseek-v41-full.zip"
    temp=path.with_suffix(".part")
    bundle=dict(model=MODEL,base=BASE,counts=dict(totals),requests=events,verified_sha256=digest(OUT/"verified.json"))
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,allowZip64=True,compresslevel=4) as z:
        z.writestr("manifest.json",json.dumps(bundle,ensure_ascii=False))
        for i,e in enumerate(events,1):
            for name in e["files"]:z.write(folder/name,"raw/"+name)
            if i%200==0:print("Compressed",i,flush=True)
        for f in ["teacher_summary.json","verified.json","counts.json","suffix.json","cutoff.json","sft/partial/index.json","sft/partial/selection.jsonl"]:
            z.write(OUT/f,f)
        for f in sorted((OUT/"teacher").glob("*.json")):z.write(f,"teacher/"+f.name)
        z.write(OUT.parent/"teacher9.py","teacher9.py")
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        assert len(set(z.namelist()))==len(z.namelist())
        assert {n[4:] for n in z.namelist() if n.startswith("raw/")}=={p.name for p in folder.iterdir() if p.is_file()}
        assert hashlib.sha256(z.read("verified.json")).hexdigest()==bundle["verified_sha256"]
    temp.replace(path)
    bundle.update(archive=path.name,sha256=digest(path),bytes=path.stat().st_size)
    (dest/"index.json").write_text(json.dumps(bundle,indent=2))
    print("Verified archive",path,bundle["sha256"],bundle["bytes"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    process(parser.parse_args().partial)
