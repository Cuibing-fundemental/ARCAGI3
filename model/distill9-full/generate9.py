"""Generate the student's own reasoning, then score every legal move, using vLLM."""
import os
os.environ.update(VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                  VLLM_LOGGING_LEVEL="WARNING")
import argparse
from collections import Counter
import time
import hashlib
import math
import json

from common9 import OUT, SEED, check, sha, save, read_json, keys, HASHES, provenance, write_once, HOME
from merge9 import adapter, merged
from reach4_core import dump, encode_event
from reach4_history import LETTERS, pick
from reach4_jump import process
from transformers import AutoTokenizer

class Reasoner:
    def __init__(self,arm,limit):
        from vllm import LLM, SamplingParams
        self.limit=limit
        self.context=max(4096,limit+2048)
        path=merged(arm)
        assert read_json(path/"distill_provenance.json")["adapter"]==sha(adapter(arm)/"adapter_model.safetensors")
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.llm=LLM(model=str(path),dtype="bfloat16",tensor_parallel_size=1,seed=SEED,
                     max_logprobs=32,max_model_len=self.context,max_num_seqs=24,max_num_batched_tokens=4096,
                     enable_prefix_caching=False,gpu_memory_utilization=.83,
                     limit_mm_per_prompt={"image":0,"video":0},generation_config="vllm",
                     compilation_config={"cudagraph_capture_sizes":[1,2,4,8,16,24]})
        self.letters=[self.enc(s)[0] for s in LETTERS]
        assert all(self.enc(s)==[v] for s,v in zip(LETTERS,self.letters))
        self.end=self.enc("</think>")[0]
        self.close=self.enc("</think>\n\n")
        assert self.close[0]==self.end and len(self.close)==2
        self.reason=SamplingParams(temperature=0,max_tokens=max(1,limit),stop_token_ids=[self.end],
                                   detokenize=False,skip_special_tokens=False)
        self.params=SamplingParams(temperature=0,max_tokens=1,logprob_token_ids=self.letters,
                                   logprobs=len(self.letters),detokenize=False)
        self.reset()

    def reset(self):
        self.cache={}
        self.stats=Counter()
        self.traces={}
        self.folder=None
        self.resume={}
        self.t0=time.monotonic()

    def enc(self,text):
        return self.tok.encode(text,add_special_tokens=False)

    def prompt(self,text,think):
        return self.enc(self.tok.apply_chat_template([dict(role="user",content=text)],tokenize=False,
                        enable_thinking=think,add_generation_prompt=True))

    def generate(self,batch,params):
        req=[{"prompt_token_ids":idx} for idx in batch]
        out=self.llm.generate(req,params,use_tqdm=False)
        assert len(out)==len(batch)
        return [d.outputs[0] for d in out]

    def score(self,requests,think):
        missing=list(dict.fromkeys((text,think) for text,options in requests if (text,think) not in self.cache))
        pending=[]
        for key in missing:
            tag=hashlib.sha256(key[0].encode()).hexdigest()
            prior=self.resume.get((tag,key[1]))
            if prior is None:
                pending.append(key)
                continue
            scores,record=prior
            self.cache[key]=scores
            self.stats["move_inputs" if think else "direct_inputs"]+=1
            if think:
                complete,trace=record
                self.traces[tag]=record
                self.stats["closed" if complete else "forced_close"]+=1
                self.stats["reasoning_tokens"]+=len(trace)
                self.stats["empty"]+=int(not trace)
        missing=pending
        if missing:
            batch=[self.prompt(text,think) for text,_ in missing]
            self.stats["move_inputs" if think else "direct_inputs"]+=len(batch)
            if think:
                outputs=self.generate(batch,self.reason)
                for prompt,(text,_),response in zip(batch,missing,outputs,strict=True):
                    trace=list(response.token_ids)
                    complete=bool(trace and trace[-1]==self.end)
                    self.stats["closed" if complete else "forced_close"]+=1
                    if trace and trace[-1] in (self.end,self.tok.eos_token_id):
                        trace.pop()
                    self.stats["reasoning_tokens"]+=len(trace)
                    self.stats["empty"]+=int(not trace)
                    self.traces[hashlib.sha256(text.encode()).hexdigest()]=[complete,trace]
                    prompt.extend(trace+self.close)
            assert max(map(len,batch))<self.context
            for key,result in zip(missing,self.generate(batch,self.params),strict=True):
                scores=result.logprobs[0]
                z=[float(scores[k].logprob) for k in self.letters]
                assert all(math.isfinite(a) for a in z)
                self.cache[key]=z
            if self.folder:
                items=[]
                for key in missing:
                    tag=hashlib.sha256(key[0].encode()).hexdigest()
                    items.append((tag,think,self.cache[key],self.traces[tag] if think else None))
                self.batch_id+=1
                name=self.folder/f"{self.batch_id:05d}.json"
                assert not name.exists()
                tmp=name.with_suffix(".part")
                tmp.write_text(json.dumps(items,separators=(",",":")))
                tmp.replace(name)
                if think:
                    print("Batch",self.batch_id,len(items),self.info(),flush=True)
        return [[self.cache[text,think][LETTERS.index(c)] for c in options] for text,options in requests]

    def predict(self,states):
        req=[(s.rule_prompt,LETTERS[:len(s.rules)]) for s in states if len(s.rules)>1]
        rule_it=iter(self.score(req,False))
        rules=[next(rule_it) if len(q.rules)>1 else [0.] for q in states]
        prompts=[(q.decision(pick(r)),"".join(q.options)) for q,r in zip(states,rules,strict=True)]
        actions=self.score(prompts,self.limit>0)
        return [encode_event(q,r,a) for q,r,a in zip(states,rules,actions,strict=True)]

    def info(self):
        return dict(self.stats,seconds=round(time.monotonic()-self.t0,2))

def run(driver,arm,split):
    import vllm
    driver.reset()
    label=arm+f"-think{driver.limit}"
    directory=OUT/"eval"/label/split
    cfg=dict(arm=arm,split=split,ids=keys(split),stride=5,start=1,budget="k",seed=SEED,cap=driver.limit,
             max_model_len=driver.context,model="Qwen3.5-9B",dtype="merged-bf16",runtime=vllm.__version__,temperature=0,
             dataset=HASHES,adapter=sha(adapter(arm)/"adapter_model.safetensors"),
             sources=provenance()|{"generate9.py":sha(__file__),"merge9.py":sha(HOME/"merge9.py")})
    write_once(directory/"protocol.json",cfg)
    summary=directory/"summary.json"
    trace=directory/"rollouts.json.gz"
    thoughts=directory/"generations.json.gz"
    if summary.exists():
        saved=read_json(summary)
        assert saved["rollouts"]==sha(trace) and saved["generations"]==sha(thoughts)
        return
    driver.folder=directory/"batches"
    driver.folder.mkdir(exist_ok=True)
    driver.batch_id=0
    for f in sorted(driver.folder.glob("*.json")):
        driver.batch_id+=1
        assert f.stem==f"{driver.batch_id:05d}"
        for tag,think,vals,record in read_json(f):
            assert (tag,think) not in driver.resume
            assert len(vals)==len(LETTERS) and all(math.isfinite(x) for x in vals)
            driver.resume[tag,think]=vals,record
    if driver.resume:print("Restored batches",driver.batch_id,len(driver.resume),flush=True)
    result,logs=process(driver,keys(split),label+"/"+split)
    dump(trace,logs)
    dump(thoughts,driver.traces)
    save(summary,result|dict(rollouts=sha(trace),generations=sha(thoughts),protocol=sha(directory/"protocol.json")))
    print("Decoder",driver.info(),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("--splits",nargs="+",default=["dev","test"],choices=["dev","test"])
    parser.add_argument("--limit",type=int,default=512)
    parser.add_argument("--paired",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    opt=parser.parse_args()
    check()
    driver=Reasoner(opt.arm,opt.limit)
    if opt.smoke:
        from reach4_history import Player
        from world import LEVELS
        states=[]
        for key in keys("dev")[:5]:
            p=Player(key)
            for a in LEVELS[key]["path"][:-1]:p.play(a)
            states.append(p.ask())
        events=driver.predict(states)
        assert all(e[0] in q.options.values() for e,q in zip(events,states))
        print("Smoke test passed",driver.info(),flush=True)
    else:
        for limit in ([0,opt.limit] if opt.paired else [opt.limit]):
            driver.limit=limit
            for split in opt.splits:
                run(driver,opt.arm,split)
