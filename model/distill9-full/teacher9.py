"""Collect teacher outputs locally. Only prompt text is sent; verify moves afterwards."""
import argparse
from collections import Counter
import concurrent.futures as cf
import hashlib
import http.client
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
EFFORT="high"
LIMITS=(65536,98304)
INSTRUCTION=("Solve the interactive grid puzzle carefully. Use as much reasoning as needed to infer "
             "the goal, relevant objects, and mechanics from the observations and action history. "
             "Check your hypotheses against changes and failed moves, distinguishing observations "
             "from guesses. Consider plausible multi-step plans and compare the likely consequences "
             "of alternative legal actions, including whether continuing a previous move makes sense. "
             "Use similar examples only when they fit this state. Check the chosen plan for "
             "contradictions before deciding. If evidence is incomplete, choose the best supported "
             "action. Use your reasoning channel for the full analysis. The final answer must be "
             "exactly one legal uppercase action letter.")
def question(row):
    return row["text"]
CHARS=re.compile(r"[A-Z]")
def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()

def parse(raw):
    if raw.lstrip().startswith(b"{"):
        return json.loads(raw)
    thought,answer=[],[]
    usage={}
    finished=None
    models=set()
    ended=False
    for line in raw.splitlines():
        if not line.startswith(b"data:"):continue
        value=line[5:].strip()
        if value==b"[DONE]":
            ended=True
            break
        if not value:continue
        obj=json.loads(value)
        if "error" in obj:
            raise ValueError("Stream error")
        if obj.get("model"):models.add(obj["model"])
        if obj.get("usage"):usage=obj["usage"]
        for choice in obj.get("choices",[]):
            assert choice.get("index",0)==0
            delta=choice.get("delta") or {}
            if delta.get("reasoning_content"):thought.append(delta["reasoning_content"])
            if delta.get("content"):answer.append(delta["content"])
            if choice.get("finish_reason"):finished=choice["finish_reason"]
    if not finished or not ended:raise ValueError("Incomplete stream")
    assert models=={MODEL},models
    msg=dict(reasoning_content="".join(thought),content="".join(answer))
    return dict(model=MODEL,choices=[dict(message=msg,finish_reason=finished)],usage=usage)

def respond(row, limit):
    data=dict(model=MODEL,messages=[dict(role="system",content=INSTRUCTION),dict(role="user",content=question(row))],
              thinking={"type":"enabled"},reasoning_effort=EFFORT,max_tokens=limit,stream=True,stream_options=dict(include_usage=True))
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
    def save_response(response,name):
        part=base.with_suffix(".body.part")
        with part.open("xb") as f:
            try:
                while True:
                    chunk=response.read1(65536)
                    if not chunk:break
                    f.write(chunk)
                    if f.tell()==len(chunk):f.flush()
            except Exception as err:
                if getattr(err,"partial",None):
                    f.write(err.partial)
                raise
            finally:
                f.flush()
                os.fsync(f.fileno())
        path=base.with_suffix(name)
        part.replace(path)
        return path.read_bytes()
    try:
        with u.build_opener(Direct()).open(req,timeout=720) as response:
            raw=save_response(response,".response.sse")
    except urllib.error.HTTPError as e:
        with e:
            save_response(e,f".error-{e.code}.json")
        raise
    except Exception as e:
        record(".exception.json",json.dumps(dict(error=type(e).__name__)).encode())
        raise
    obj=parse(raw)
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

CACHE_NAMESPACE="(32768, 65536)"  # Shared with the JSON-format pilot, independent of transport.

def cache_path(row):
    return OUT/"teacher"/(fingerprint(MODEL+EFFORT+CACHE_NAMESPACE+INSTRUCTION+row["key"]+str(row["t"])+row["text"])+".json")

def cached(row):
    d=json.loads(cache_path(row).read_text())
    assert d["prompt_sha"]==fingerprint(row["text"]) and d["model"]==MODEL
    assert d["key"]==row["key"] and d["t"]==row["t"]
    return d

def collect(row):
    path=cache_path(row)
    if path.exists():return cached(row)
    start=time.monotonic()
    budget=0
    for attempt in range(5):
        try:
            d=respond(row,LIMITS[budget])
            if not d["completion_tokens"]:
                print("Missing usage",d["finish"],len(d["reasoning"]),flush=True)
            if d["finish"]=="length" and budget+1<len(LIMITS) and attempt<4:
                budget+=1
                print("Retry length",row["key"],row["t"],LIMITS[budget],flush=True)
                continue
            d.update(prompt_sha=fingerprint(row["text"]),key=row["key"],t=row["t"],
                     seconds=round(time.monotonic()-start,3))
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(d,ensure_ascii=False))
            tmp.replace(path)
            return d
        except urllib.error.HTTPError as err:
            print("HTTP",err.code,"attempt",attempt+1,flush=True)
            if err.code not in (408,429,500,502,503,504,520,522,524):raise RuntimeError(f"HTTP {err.code}") from None
            delay=20 if err.code==429 else 5
        except (OSError,ValueError,KeyError,IndexError,http.client.HTTPException) as err:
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
        counts["reasoning_chars"]+=len(d["reasoning"])
        lengths.append(d["completion_tokens"])
        if kind=="accepted":
            counts["last"]+=int(row["k"]==1)
            counts["switch"]+=int(row["switch"])
            counts[row["source"]]+=1
            pairs.append(dict(key=row["key"],t=row["t"],answer=d["answer"],reasoning=d["reasoning"],prompt_sha=d["prompt_sha"]))
    if lengths:
        counts["median_completion"]=statistics.median(lengths)
        counts["max_completion"]=max(lengths)
        counts["p90_completion"]=sorted(lengths)[int(.9*len(lengths))]
    counts["accepted_levels"]=len(set(d["key"] for d in pairs))
    print("Summary",dict(counts),flush=True)
    if export:
        assert counts["total"]==len(rows) and len(pairs)>0
        (OUT/"verified.json").write_text(json.dumps(pairs,separators=(",",":")))
        (OUT/"teacher_summary.json").write_text(json.dumps(dict(counts)|dict(model=MODEL,base=BASE,instruction=INSTRUCTION,effort=EFFORT,limits=LIMITS,pilot_limit=32768,teacher_source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
    return counts

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--stats",action="store_true")
    parser.add_argument("--offset",type=int,default=0)
    parser.add_argument("--export",action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    (OUT/"teacher").mkdir(exist_ok=True)
    assert hashlib.sha256((OUT/"suffix.json").read_bytes()).hexdigest()=="cd5a1c6a86d067547bba1af6b17c2be375d1a151c3e6f991bd9cf5111ac80467"
    rows=json.loads((OUT/"suffix.json").read_text())
    if not args.stats:
        assert os.environ["LINGSUAN_BASE_URL"]==BASE and os.environ["LINGSUAN_MODEL"]==MODEL
        random.Random(4711).shuffle(rows)
        # Leave the streaming pilot until the end when resuming the full run.
        order=rows[:18]+rows[24:]+rows[18:24] if args.export else rows[args.offset:]
        pending=[r for r in order if not cache_path(r).is_file()]
        rows=json.loads((OUT/"suffix.json").read_text())
        def concurrency():
            conf=OUT/"worker-limit"
            return min(args.workers,max(1,int(conf.read_text().strip()))) if conf.is_file() else args.workers
        queue=iter(pending[:args.limit])
        started=time.monotonic()
        print("Pending",len(pending),"workers",args.workers,flush=True)
        done=0
        with cf.ThreadPoolExecutor(args.workers) as pool:
            jobs={pool.submit(collect,r) for _,r in zip(range(concurrency()),queue)}
            while jobs:
                complete,jobs=cf.wait(jobs,return_when=cf.FIRST_COMPLETED)
                for f in complete:
                    result=f.result()
                    done+=1
                    if done<=20 or done%20==0:
                        print("Progress",done,"seconds",round(time.monotonic()-started,1),"tokens",result["completion_tokens"],"finish",result["finish"],flush=True)
                for _ in range(concurrency()-len(jobs)):
                    row=next(queue,None)
                    if row is None:break
                    jobs.add(pool.submit(collect,row))
    summarize(rows,args.export)
