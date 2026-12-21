"""Frozen readout intervention. No fitting, teacher requests, or new game scores."""
import hashlib
import re
from collections import Counter
from common9 import OUT, HOME, check, read_json, save, sha, student
from reach4_core import load
from reach4_history import Player, pick, sha_text
from world import LEVELS
from reach4_packing import plan
from network import ABC
import network

def make_cases(split, tokenizer):
    directory=OUT/"eval/cot-think512"/split
    info=read_json(directory/"summary.json")
    assert sha(directory/"generations.json.gz")==info["generations"]
    assert sha(directory/"rollouts.json.gz")==info["rollouts"]
    gen=load(directory/"generations.json.gz")
    trials=load(directory/"rollouts.json.gz")["trials"]
    direct=load(OUT/"eval/cot-think0"/split/"rollouts.json.gz")["trials"]
    before={t["key"]:t for t in direct if t["k"]==1}
    enc=lambda s:tokenizer.encode(s,add_special_tokens=False)
    close=enc("</think>\n\n")
    rows=[]
    for t in trials:
        if t["k"]!=1:continue
        event=t["events"][0]
        complete,ids=gen[event[3]]
        if not complete:continue
        key=t["key"]
        p=Player(key)
        for move in LEVELS[key]["path"][:-1]:
            assert p.play(move)=="running"
        q=p.ask()
        text=q.decision(pick(event[4]))
        assert sha_text(text)==event[3]
        menu="".join(q.options)
        chosen=next(k for k,v in q.options.items() if v==event[0])
        s=tokenizer.decode(ids,skip_special_tokens=False)
        assert tokenizer.decode(ids)==s
        end=[m for m in re.finditer(r"\b[A-Z]\b",s) if m.group() in menu and m.start()>=len(s)-80]
        if not end or len(menu)<2:continue
        def alternate(m):
            alternatives=[x for x in menu if x!=m.group()]
            seed=int(hashlib.sha256((key+"-"+str(m.start())).encode()).hexdigest(),16)
            return alternatives[seed%len(alternatives)]
        last=end[-1]
        alt=alternate(last)
        earlier=[m for m in re.finditer(r"\b[A-Z]\b",s) if m.group() in menu and m.start()<len(s)-80]
        def replace(m,c):
            return enc(s[:m.start()]+c+s[m.end():])
        template=lambda enabled: enc(tokenizer.apply_chat_template([dict(role="user",content=text)],
                             enable_thinking=enabled,tokenize=False,add_generation_prompt=True))
        prefix=template(True)
        edited=replace(last,alt)
        control=enc(s)
        variants=dict(original=ids,control=control,swapped=edited,masked=replace(last,"_"))
        if earlier:variants["early"]=replace(earlier[0],alternate(earlier[0]))
        prompts={k:prefix+content+close for k,content in variants.items()}
        prompts["direct"]=template(False)
        record=dict(key=key,menu=menu,penalty=q.penalty,letter=last.group(),chosen=chosen,alternative=alt,
                    native_win=t["status"]=="advance",direct_win=before[key]["status"]=="advance",
                    same_prompt=before[key]["events"][0][3]==event[3],
                    one_token=(len(control)==len(edited) and sum(a!=b for a,b in zip(control,edited))==1),
                    canonical=ids==control,answer={},prompts=prompts)
        rows.append(record)
    print("Cases",split,len(rows),flush=True)
    return rows

def summarize(rows):
    counts=Counter()
    for r in rows:
        a=r["answer"]
        counts["n"]+=1
        counts["one_token"]+=int(r["one_token"])
        counts["canonical"]+=int(r["canonical"])
        counts["vllm_agrees"]+=int(r["letter"]==r["chosen"])
        counts["reproduced"]+=int(a["original"]==r["chosen"])
        counts["control_matches"]+=int(a["control"]==r["chosen"])
        counts["changed"]+=int(a["control"]!=a["swapped"])
        counts["followed"]+=int(a["control"]==r["letter"] and a["swapped"]==r["alternative"])
        counts["masked_changed"]+=int(a["control"]!=a["masked"])
        counts["direct_diff"]+=int(a["direct"]!=a["control"])
        counts["one_token_followed"]+=int(r["one_token"] and a["control"]==r["letter"] and a["swapped"]==r["alternative"])
        if "early" in a:
            counts["early_n"]+=1
            counts["early_changed"]+=int(a["control"]!=a["early"])
            counts["matched_last_changed"]+=int(a["control"]!=a["swapped"])
    return dict(counts)

def main():
    check()
    folder=OUT/"merged/cot"
    assert read_json(folder/"distill_provenance.json")["adapter"]==sha(OUT/"train/cot/final/adapter_model.safetensors")
    network.checkpoint=lambda size:folder
    p=student()
    overall={}
    for split in ("dev","test"):
        rows=make_cases(split,p.tok)
        work=[(r,v,(ids,[ABC.index(c) for c in r["menu"]])) for r in rows for v,ids in r.pop("prompts").items()]
        for idx,_ in plan([len(x[0]) for r,v,x in work],8192,24):
            scores=p.predict([work[j][2] for j in idx],batch=24)
            for j,z in zip(idx,scores,strict=True):
                row,name,x=work[j]
                row["answer"][name]=row["menu"][pick(z[x[1]].tolist(),row["penalty"])]
        failures=[r for r in rows if r["direct_win"] and not r["native_win"]]
        result=dict(all=summarize(rows),losses=summarize(failures))
        overall[split]=dict(summary=result,rows=rows)
        print("Sensitivity",split,result,flush=True)
        save(OUT/"letter-probe.json",dict(script=sha(__file__),sets=overall))
if __name__=="__main__":
    main()
