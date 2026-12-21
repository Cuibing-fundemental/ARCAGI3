"""Collect teacher outputs locally. Only prompt text is sent; verify moves afterwards."""
import argparse
from collections import Counter
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import random
import re
import statistics
import time
import urllib.request as u
import urllib.error

OUT=Path(__file__).resolve().parent/"runs"
MODEL="deepseek-v4.1-flash"
BASE="https://api.lingsuan.si/v1"
INSTRUCTION=("This is a fast next-symbol prediction task, not a puzzle to solve. "
             "Use just ONE short observation, then pick a letter immediately. "
             "Predict the next action of the player. A reasonable guess is expected. "
             "Do not reconstruct the game, enumerate options, or revisit the choice. "
             "Answer with a single uppercase letter.")
def question(row):
    return ("Predict one next action. U D L R are directions, S activates, Z undoes. "
            "Other letters are clicks. Below are prior moves, feedback and example continuations.\n"
            +row["text"].split("All moves",1)[-1].replace(" (*n repeats, ~ unchanged interior): ","History: ",1))
CHARS=re.compile(r"[A-Z]")
def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()

def respond(row, limit):
    data=dict(model=MODEL,messages=[dict(role="system",content=INSTRUCTION),dict(role="user",content=question(row))],
              thinking={"type":"enabled"},reasoning_effort="low",max_tokens=limit)
    req=u.Request(BASE+"/chat/completions",data=json.dumps(data).encode(),
          headers={"Authorization":"Bearer "+os.environ["LINGSUAN_API_KEY"],"Content-Type":"application/json"})
    class Direct(u.HTTPRedirectHandler):
        def redirect_request(self,*args):return None
    records=OUT/"raw"
    records.mkdir(exist_ok=True)
    request_id=f"{cache_path(row).stem}-{time.time_ns()}"
    base=records/request_id
    def record(name,payload):
        path=base.with_suffix(name)
        part=path.with_suffix(".part")
        with part.open("xb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        part.replace(path)
    record(".request.json",json.dumps(dict(request=data,key=row["key"],t=row["t"],endpoint=BASE+"/chat/completions")).encode())
    try:
        with u.build_opener(Direct()).open(req,timeout=95) as response:
            raw=response.read()
            record(".response.json",raw)
    except urllib.error.HTTPError as e:
        record(f".error-{e.code}.json",e.read())
        raise
    except Exception as e:
        record(".exception.json",json.dumps(dict(error=type(e).__name__)).encode())
        raise
    obj=json.loads(raw)
    assert obj["model"]==MODEL
    choice=obj["choices"][0]
    msg=choice["message"]
    reasoning=(msg.get("reasoning_content") or "").strip()
    answer=(msg.get("content") or "").strip()
    usage=obj.get("usage") or {}
    return dict(raw_id=request_id,requested=MODEL, model=obj["model"], finish=choice["finish_reason"],
                reasoning=reasoning, answer=answer, prompt_tokens=usage.get("prompt_tokens",0),
                completion_tokens=usage.get("completion_tokens",0), limit=limit)

def classify(row,d):
    if d["finish"]!="stop": return "truncated"
    if not d["reasoning"] or "<|" in d["reasoning"] or "<think>" in d["reasoning"] or "</think>" in d["reasoning"]:
        return "invalid_reasoning"
    if not CHARS.fullmatch(d["answer"]) or d["answer"] not in row["choices"]:return "invalid_action"
    return "accepted" if d["answer"] in row["target"] else "unmatched"

def cache_path(row):
    return OUT/"teacher"/(fingerprint(MODEL+"low1536"+INSTRUCTION+row["text"])+".json")

def cached(row):
    d=json.loads(cache_path(row).read_text())
    assert d["prompt_sha"]==fingerprint(row["text"]) and d["model"]==MODEL
    assert d["key"]==row["key"] and d["t"]==row["t"]
    return d

def collect(row):
    path=cache_path(row)
    if path.exists():return cached(row)
    start=time.monotonic()
    for attempt in range(4):
        try:
            d=respond(row,1536)
            d.update(prompt_sha=fingerprint(row["text"]),key=row["key"],t=row["t"],
                     seconds=round(time.monotonic()-start,3))
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(d))
            tmp.replace(path)
            return d
        except urllib.error.HTTPError as err:
            print("HTTP",err.code,"attempt",attempt+1,flush=True)
            if err.code not in (408,429,500,502,503,504):raise RuntimeError(f"HTTP {err.code}") from None
            delay=20 if err.code==429 else 5
        except (OSError,ValueError,KeyError,IndexError) as err:
            print("Retry",type(err).__name__,attempt+1,flush=True)
            delay=4
        time.sleep(delay*2**attempt+random.random())
    raise RuntimeError("Teacher retry budget exhausted")

def summarize(rows,export=False):
    counts=Counter()
    lengths=[]
    pairs=[]
    for row in rows:
        if not cache_path(row).is_file(): continue
        d=cached(row)
        kind=classify(row,d)
        counts[kind]+=1
        counts["total"]+=1
        counts["input"]+=d["prompt_tokens"]
        counts["output"]+=d["completion_tokens"]
        lengths.append(d["completion_tokens"])
        if kind=="accepted":
            counts["last"]+=int(row["k"]==1)
            counts["switch"]+=int(row["switch"])
            counts[row["source"]]+=1
            pairs.append(dict(key=row["key"],t=row["t"],answer=d["answer"],reasoning=d["reasoning"],prompt_sha=d["prompt_sha"]))
    if lengths:
        counts["median_completion"]=statistics.median(lengths)
        counts["p90_completion"]=sorted(lengths)[int(.9*len(lengths))]
    counts["accepted_levels"]=len(set(d["key"] for d in pairs))
    print("Summary",dict(counts),flush=True)
    if export:
        assert counts["total"]==len(rows) and len(pairs)>0
        (OUT/"verified.json").write_text(json.dumps(pairs,separators=(",",":")))
        (OUT/"teacher_summary.json").write_text(json.dumps(dict(counts)|dict(model=MODEL,base=BASE,instruction=INSTRUCTION,effort="low",limit=1536,teacher_source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
    return counts

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--stats",action="store_true")
    parser.add_argument("--export",action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    (OUT/"teacher").mkdir(exist_ok=True)
    assert hashlib.sha256((OUT/"suffix.json").read_bytes()).hexdigest()=="cd5a1c6a86d067547bba1af6b17c2be375d1a151c3e6f991bd9cf5111ac80467"
    rows=json.loads((OUT/"suffix.json").read_text())
    if not args.stats:
        assert os.environ["LINGSUAN_BASE_URL"]==BASE and os.environ["LINGSUAN_MODEL"]==MODEL
        pending=[r for r in rows if not cache_path(r).is_file()]
        random.Random(4711).shuffle(pending)
        queue=iter(pending[:args.limit])
        started=time.monotonic()
        print("Pending",len(pending),"workers",args.workers,flush=True)
        done=0
        with cf.ThreadPoolExecutor(args.workers) as pool:
            jobs={pool.submit(collect,r) for _,r in zip(range(args.workers),queue)}
            while jobs:
                complete,jobs=cf.wait(jobs,return_when=cf.FIRST_COMPLETED)
                for f in complete:
                    f.result()
                    done+=1
                    if done%25==0:
                        print("Progress",done,"seconds",round(time.monotonic()-started,1),flush=True)
                    row=next(queue,None)
                    if row is not None:jobs.add(pool.submit(collect,row))
    summarize(rows,args.export)
