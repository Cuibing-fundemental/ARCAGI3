"""Estimate token and padding volume with a non-neural policy. Does not load model weights."""
import time
import argparse
from collections import Counter
from transformers import AutoTokenizer
from reach4_core import *
from reach4_test import Repeat
from world import ROOT as SERVICE


class CountTokens(Repeat):
    def __init__(self):
        self.tokenizer=AutoTokenizer.from_pretrained(SERVICE/"models/modelscope/Qwen3.5-4B",local_files_only=True)
        wrapper=self.tokenizer.apply_chat_template([dict(role="user",content="TEXT_SLOT")],
                tokenize=False,enable_thinking=False,add_generation_prompt=True)
        self.start,self.end=wrapper.split("TEXT_SLOT")
        self.rules=set()
        self.actions=set()
        self.count=Counter()
        self.peak=0
        self.sizes=Counter()

    def measure(self,queries,cache,field):
        missing=list(dict.fromkeys(q for q in queries if q not in cache))
        cache.update(missing)
        if not missing:return
        tokenized=self.tokenizer([self.start+q+self.end for q in missing],add_special_tokens=False,
                return_attention_mask=False)["input_ids"]
        widths=sorted((len(x) for x in tokenized),reverse=True)
        self.count[field+"_tokens"]+=sum(widths)
        self.count[field+"_inputs"]+=len(widths)
        self.peak=max(self.peak,max(widths))
        pos=0
        while pos<len(widths):
            size=((widths[pos]+31)//32)*32
            n=min(80,20480//size,len(widths)-pos)
            assert n>0 and size<=4096
            self.count["padded"]+=n*size
            self.count["batches"]+=1
            self.count["tiny"]+=int(n<5)
            self.sizes[size,n]+=1
            pos+=n
        if len(cache)>52000:cache.clear()

    def predict(self,states):
        self.count["decisions"]+=len(states)
        self.measure([q.rule_prompt for q in states if len(q.rules)>1],self.rules,"rule")
        self.measure([q.decision(0) for q in states],self.actions,"move")
        return super().predict(states)


def main():
    start=time.monotonic()
    actor=CountTokens()
    header,questions=reference(keys("test"))
    bases=blank_bases(header)
    previous=None
    track=[]
    for k,group in enumerate(schedule(bases),1):
        if k==11 or k%20==1:actor.rules.clear();actor.actions.clear()
        layer=compute_layer(actor,bases,questions,group,k,previous)
        previous=dict(k=k,results=layer["results"])
        wins=sum(r[0]=="advance" for r in previous["results"].values())
        row=dict(k=k,wins=wins,**actor.count,longest=actor.peak,seconds=round(time.monotonic()-start,1))
        track.append(row)
        if k==1 or k%10==0 or k==225:print("Estimated",k,row,flush=True)
    assert actor.count["decisions"]==138190 and sum(r["wins"] for r in track)==250
    save(ROOT/"profile/volumes.json",dict(rows=track,batches=[[l,n,v] for (l,n),v in actor.sizes.items()]))
    print("Counted all handoff windows without GPU inference",flush=True)


if __name__=="__main__":main()
