"""Qwen3.5-4B constrained inference for a supported sentence followed by a legal action."""
import argparse
import os
import numpy as np
import torch
from network import Policy,config
from reach4_core import weight,encode_event
from reach4_packing import plan
from reach4_history import LETTERS,pick


def model_config():
    args=config(argparse.ArgumentParser()).parse_args([])
    args.size="4B"
    args.precision="bf16"
    args.seed=4711
    args.inference=80
    return args


def load_policy(stage):
    assert torch.cuda.device_count()==1
    p=Policy(model_config())
    path=weight(stage)
    if path is not None:p.adapt(path,train=False)
    p.model.eval()
    assert p.size>0 and p.args.size=="4B"
    if os.environ.get("REACH4_GRAPHS")=="1":
        from reach4_graph import install
        p.graphs=install(p)
        print("Enabled exact inference graphs",p.graphs.layers,flush=True)
    return p


class Driver:
    def __init__(self,p,cap=20480,batch=80):
        self.p=p
        self.cap=cap
        self.batch=batch
        self.rules={}
        self.actions={}
        self.inputs=0
        self.tokens=0
        self.longest=0
        self.batches=0
        self.padded=0

    def info(self):
        graphs=getattr(self.p,"graphs",None)
        return dict(inputs=self.inputs,tokens=self.tokens,longest=self.longest,batches=self.batches,padded=self.padded,
                    peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3),
                    graphs=dict(graphs.events) if graphs is not None else None)

    @torch.inference_mode()
    def predict_text(self,requests,cache):
        missing=list(dict.fromkeys(key for key in requests if key not in cache))
        if missing:
            p=self.p
            texts=[p.start+s+p.end for s,_ in missing]
            ids=p.tok(texts,add_special_tokens=False,return_attention_mask=False)["input_ids"]
            sizes=list(map(len,ids))
            self.longest=max(self.longest,max(sizes))
            for pick_ids,length in plan(sizes,self.cap,self.batch):
                assert length<=4096
                self.padded+=length*len(pick_ids)
                samples=[(ids[i],[LETTERS.index(c) for c in missing[i][1]]) for i in pick_ids]
                scores=p.logits(samples).detach().cpu().numpy()
                assert np.isfinite(scores).all()
                for r,i in enumerate(pick_ids):
                    cache[missing[i]]=scores[r,samples[r][1]].tolist()
                self.inputs+=len(pick_ids)
                self.batches+=1
                self.tokens+=sum(len(ids[i]) for i in pick_ids)
        result=[cache[key] for key in requests]
        if len(cache)>52000:cache.clear()
        return result

    def predict(self,states):
        # A one-item grammar has no free decision. The forced sentence is recorded in full.
        req=[(s.rule_prompt,LETTERS[:len(s.rules)]) for s in states if len(s.rules)>1]
        replies=iter(self.predict_text(req,self.rules))
        scores=[next(replies) if len(s.rules)>1 else [0.] for s in states]
        prompts=[(s.decision(pick(r)),"".join(s.options)) for s,r in zip(states,scores,strict=True)]
        actions=self.predict_text(prompts,self.actions)
        return [encode_event(s,r,a) for s,r,a in zip(states,scores,actions,strict=True)]
