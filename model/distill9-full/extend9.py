"""Continue exactly the saved final-step reasoning prefixes on the same 9B, entirely offline."""
import argparse
from collections import Counter
import hashlib
import math
import time
from generate9 import Reasoner
from common9 import OUT, HOME, DS, SEED, HASHES, keys, check, read_json, save, sha, write_once
from fixed9 import trial_group
from merge9 import adapter
from reach4_history import LETTERS, pick
from reach4_core import dump, encode_event

SOURCE=OUT/"eval/cot-think8192/test"
BASE=8192
LIMITS=(16384,32768)
WORK=OUT/"continuation"

def tag(s):
    return hashlib.sha256(s.encode()).hexdigest()

def load_batch(n,think):
    rows=read_json(SOURCE/"batches"/f"{n:05d}.json")
    assert all(q==think for k,q,v,d in rows)
    data={k:(v,d) for k,q,v,d in rows}
    assert len(data)==len(rows)
    return data

class Captured:
    def __init__(self,rules,moves):
        self.rules=rules
        self.moves=moves
        self.inputs={}
    def predict(self,states):
        result=[]
        for q in states:
            rule=self.rules[tag(q.rule_prompt)][0][:len(q.rules)] if len(q.rules)>1 else [0.]
            text=q.decision(pick(rule))
            ident=tag(text)
            self.inputs[ident]=text
            scores=self.moves[ident][0]
            a=[scores[LETTERS.index(c)] for c in q.options]
            event=encode_event(q,rule,a)
            assert event[3]==ident
            result.append(event)
        return result

def anchor():
    rules=load_batch(1,False)
    moves=load_batch(2,True)
    player=Captured(rules,moves)
    summary,tests=trial_group(player,"test",1)
    assert set(player.inputs)==set(moves) and len(moves)==177
    assert summary["exact_success"]==70 and sum(d[0] for v,d in moves.values())==4
    assert all(d[0] or len(d[1])==BASE for v,d in moves.values())
    config=read_json(SOURCE/"protocol.json")
    assert config["cap"]==BASE and config["adapter"]==sha(adapter("cot")/"adapter_model.safetensors")
    print("Anchor replay",len(moves),summary["exact_success"],flush=True)
    return rules,moves,player.inputs,config,tests

def score(driver,texts,histories):
    batch=[driver.prompt(text,True)+ids+driver.close for text,ids in zip(texts,histories,strict=True)]
    assert max(map(len,batch))<driver.context
    out=[]
    for result in driver.generate(batch,driver.params):
        logits=result.logprobs[0]
        row=[float(logits[token].logprob) for token in driver.letters]
        assert all(math.isfinite(x) for x in row)
        out.append(row)
    return out

def extend(inputs,moves,block):
    from vllm import SamplingParams
    driver=Reasoner("cot",max(LIMITS))
    params=SamplingParams(temperature=0,max_tokens=max(LIMITS)-BASE,stop_token_ids=[driver.end],
                          detokenize=False,skip_special_tokens=False)
    todo=[k for k in moves if not moves[k][1][0] and not (WORK/(k+".json")).exists()]
    start=time.monotonic()
    counts=Counter()
    for offset in range(0,len(todo),block):
        group=todo[offset:offset+block]
        texts=[inputs[k] for k in group]
        batch=[driver.prompt(inputs[k],True)+moves[k][1][1] for k in group]
        assert max(map(len,batch))+params.max_tokens<driver.context
        responses=driver.generate(batch,params)
        events=[]
        for k,response in zip(group,responses,strict=True):
            new=list(response.token_ids)
            closed=bool(new and new[-1]==driver.end)
            if new and new[-1] in (driver.end,driver.tok.eos_token_id):new.pop()
            complete=moves[k][1][1]+new
            assert len(complete)<=max(LIMITS)
            events.append(dict(prompt=k,closed=closed,tokens=complete,scores={},finish=response.finish_reason))
        for limit in LIMITS:
            selected=[i for i,r in enumerate(events) if limit==min(LIMITS) or len(r["tokens"])>min(LIMITS)]
            if selected:
                outputs=score(driver,[texts[i] for i in selected],[events[i]["tokens"][:limit] for i in selected])
                for i,row in zip(selected,outputs,strict=True):
                    events[i]["scores"][str(limit)]=row
            for event in events:
                if str(limit) not in event["scores"]:
                    event["scores"][str(limit)]=event["scores"][str(min(LIMITS))]
                counts[limit]+=int(event["closed"] and len(event["tokens"])<limit)
        for event in events:
            dest=WORK/(event["prompt"]+".json")
            tmp=dest.with_suffix(".part")
            save(tmp,event)
            tmp.replace(dest)
        print("Extended",offset+len(events),len(todo),"new closures",dict(counts),
              "seconds",round(time.monotonic()-start,2),flush=True)

def finalize(rules,moves,config,tests,limit):
    combined={}
    traces={}
    for k,(scores,(closed,ids)) in moves.items():
        if not closed:
            event=read_json(WORK/(k+".json"))
            assert k==event["prompt"] and event["tokens"][:BASE]==ids
            ids=event["tokens"][:limit]
            closed=event["closed"] and len(event["tokens"])<limit
            scores=event["scores"][str(limit)]
        combined[k]=scores,[closed,ids]
        traces[k]=[closed,ids]
    folder=OUT/"fixed"/f"cot-extend{limit}"/"test"
    cfg=config|dict(arm=f"cot-extend{limit}",windows=[1],cap=limit,max_model_len=max(LIMITS)+2048,
                    anchor=sha(SOURCE/"protocol.json"),prefix_tokens=BASE,extension=sha(__file__))
    write_once(folder/"protocol.json",cfg)
    entry,records=trial_group(Captured(rules,combined),"test",1)
    assert [t["events"][0][3] for t in tests]==[t["events"][0][3] for t in records]
    trace=folder/"rollouts1.json.gz"
    generation=folder/"generations.json.gz"
    dump(trace,records)
    dump(generation,traces)
    entry["rollouts"]=sha(trace)
    details=dict(closed=sum(v[0] for v in traces.values()),total=len(traces),
                 reasoning_tokens=sum(len(v[1]) for v in traces.values()),
                 wins_gained=sum(t["status"]!="advance" and r["status"]=="advance" for t,r in zip(tests,records)),
                 wins_lost=sum(t["status"]=="advance" and r["status"]!="advance" for t,r in zip(tests,records)))
    save(folder/"summary.json",dict(arm=cfg["arm"],windows=[entry],protocol=sha(folder/"protocol.json"),
                                  generations=sha(generation),driver=details))
    print("Extended final step",limit,entry["exact_success"],details,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--block",type=int,default=5)
    parser.add_argument("--assemble",action="store_true")
    args=parser.parse_args()
    check()
    rules,moves,inputs,cfg,tests=anchor()
    if not args.check:
        write_once(WORK/"config.json",dict(adapter=cfg["adapter"],program=sha(__file__),
                   base=BASE,limits=list(LIMITS),source=sha(SOURCE/"protocol.json"),
                   rule_batch=sha(SOURCE/"batches/00001.json"),move_batch=sha(SOURCE/"batches/00002.json")))
        if not args.assemble:extend(inputs,moves,args.block)
        for limit in LIMITS:finalize(rules,moves,cfg,tests,limit)
