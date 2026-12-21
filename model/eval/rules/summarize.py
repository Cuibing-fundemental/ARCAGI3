"""Summarize a cached game or new episodes using a trained LoRA adapter."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import numpy as np
from books import INSTRUCTION, changes, display
from formatting import KEYS
from known import trace
from make_data import HERE, load, cue
from score_books import parse


def read_episodes(path):
    obj=json.loads(path.read_text(encoding="utf-8-sig"))
    frames,meta=[],[]
    for k,ep in enumerate(obj["episodes"]):
        raw=np.asarray(ep["frames"])
        acts=ep["actions"]
        if (not acts or raw.shape!=(len(acts)+1,64,64) or raw.dtype.kind not in "iu"
            or raw.min()<0 or raw.max()>15):
            raise ValueError("Each episode needs one more indexed 64x64 frame than actions, palette 0..15.")
        for i,a in enumerate(acts):
            if isinstance(a,dict):
                x,y=a["x"],a["y"]
                if type(x)!=int or type(y)!=int or not (0<=x<64 and 0<=y<64):
                    raise ValueError("Invalid click coordinates.")
                a=4096+64*y+x
            if not (type(a)==int and (1<=a<=7 or 4096<=a<8192)):
                raise ValueError("Use action IDs 1..7 or a click with x and y.")
            end=i==len(acts)-1
            status=("advance" if ep.get("cleared",False) else "end") if end else "running"
            if status=="end" and not ep.get("terminal",False):
                status="running"
            frames.append(raw[i])
            meta.append([k,"input",i,a,None,status])
        frames.append(raw[-1])
        meta.append([k,"input",len(acts),0,None,"sentinel"])
    if not frames:
        raise ValueError("No episodes found.")
    return np.array(frames,dtype=np.uint8),meta


def make_prompts(frames,meta,mode,part,seed):
    levels=defaultdict(list)
    groups=defaultdict(lambda:defaultdict(list))
    rng=random.Random(seed)
    for i,(level,side,t,a,_,status) in enumerate(meta):
        if side not in (part,"input") or status=="sentinel":
            continue
        if status=="end":
            continue
        levels[level].append(i)
        if status=="running":
            for category,k in cue(a,frames[i]):
                groups[category][display(k,KEYS,list(range(16)))].append(i)
    if mode=="guide":
        eps=[ids for ids in levels.values() if meta[ids[-1]][-1]=="advance"]
        if not eps:
            raise ValueError("Known-game mode requires at least one cleared episode. Use open mode instead.")
        eps=[eps[0],eps[-1]] if len(eps)>1 else eps
        user,used=trace(frames,meta,eps,rng)
        return [dict(prompt=user,frames=used)]
    items=[]
    for category,groupset in groups.items():
        controls=sorted([k for k,ids in groupset.items() if len(ids)>=3],key=lambda k:-len(groupset[k]))
        if len(controls)<2:
            continue
        for start in range(0,len(controls),4):
            cs=controls[start:start+4]
            if len(cs)==1:
                cs.append(controls[0])
            sampled=sorted((i,k) for k in cs for i in rng.sample(groupset[k],min(4 if len(cs)<4 else 3,len(groupset[k]))))
            facts=[]
            lines=[]
            levelmap={}
            for i,k in sampled:
                level=levelmap.setdefault(meta[i][0],len(levelmap)+1)
                ev=changes(frames[i],frames[i+1])
                msg=", ".join(f"c{c} {v[0]}" for c,v in ev.items()) or "no visible change"
                lines.append(f"L{level} step {meta[i][2]+1} {k}: {msg}")
                facts.append((k,[(c,v[1]) for c,v in ev.items()]))
            items.append(dict(prompt=INSTRUCTION+"\n"+"\n".join(lines),facts=facts,category=category))
    if not items:
        raise ValueError("Need at least two control groups with three nonterminal observations each.")
    return items


def validate_claims(text,facts):
    audited=[]
    for ctrl,event,count in parse(text):
        pos=[info for k,info in facts if k==ctrl]
        neg=[info for k,info in facts if k!=ctrl]
        if event is None or not pos or not neg:
            continue
        a=sum(event in info for info in pos)
        b=sum(event in info for info in neg)
        audited.append(dict(control=ctrl,color=event[0],effect=event[1],evidence=[a,len(pos)],
                            contrast=[b,len(neg)],count_correct=count==(a,len(pos)),
                            supported=bool(3*a>=2*len(pos) and a*len(neg)>b*len(pos))))
    return audited


def reference_lookup(frames,meta,part,refs=None):
    from retrieve import index,nearest
    if refs is None:
        refs=index()
    groups=defaultdict(list)
    for i,(level,side,_,_,_,status) in enumerate(meta):
        if side in (part,"input") and status!="sentinel":
            groups[level].append(i)
    eps=list(groups.values())
    if not eps or not refs:
        raise ValueError("Need reference replays and input episodes.")
    if len(eps)>1:
        eps=[eps[0],eps[-1]]
    ranking=nearest(frames,meta,eps,refs)
    guess=ranking[0][1]
    return dict(retrieval_candidates=ranking[:3],retrieved_reference_only=json.loads((HERE/"knowledge.json").read_text())[guess],
                reference_warning="Retrieved human notes for a known game. This match can be wrong. Do not treat notes as observations.")


def main():
    p=argparse.ArgumentParser()
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--game",help="Official game in the local replay cache.")
    src.add_argument("--input",type=Path,help="JSON file with an episodes array.")
    p.add_argument("--part",choices=["support","test"],default="support")
    p.add_argument("--mode",choices=["open","guide","reference"],default="open")
    p.add_argument("--adapter")
    p.add_argument("--assist",action="store_true",help="For known games, append an earlier example chosen by trajectory similarity.")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--out",type=Path)
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    if args.seed is None:
        args.seed="guide-23/"+args.game+"/test" if args.game and args.mode=="guide" and args.part=="test" else 4711
    if args.game:
        if not args.game.isalnum() or len(args.game)!=4:
            p.error("Expected a four-character game code.")
        frames,meta=load(HERE/"cache"/f"official-{args.game}.npz")
    else:
        frames,meta=read_episodes(args.input)
    items=make_prompts(frames,meta,args.mode,args.part,args.seed)
    result=dict(mode=args.mode,outputs=[])
    if args.assist:
        if args.mode!="guide":
            p.error("--assist only applies to known-game summaries.")
        from retrieve import index,nearest,assist
        keys={meta[t][0] for t in items[0]["frames"]}
        eps=[[j for j,row in enumerate(meta) if row[0]==key and row[5]!="sentinel"] for key in sorted(keys)]
        refs=index()
        if not refs:
            p.error("Reference replay cache not found. Run replay.py and known.py first.")
        ranking=nearest(frames,meta,eps,refs)
        guess=ranking[0][1]
        result["retrieval_candidates"]=ranking[:3]
        result["retrieved_reference_only"]=json.loads((HERE/"knowledge.json").read_text())[guess]
        items[0]["prompt"]=assist(items[0]["prompt"],guess)
    if args.mode=="reference":
        result.update(reference_lookup(frames,meta,args.part))
    if args.mode!="guide":
        result["action_ids"]={"key "+k:i+1 for i,k in enumerate(KEYS)}
        result["quadrants"]="1 top left, 2 top right, 3 bottom left, 4 bottom right"
    if not args.dry_run:
        from generate_batch import generate
        from runner import torch,AutoTokenizer,Qwen3_5ForCausalLM,PeftModel,BASE
        tok=AutoTokenizer.from_pretrained(BASE)
        net=Qwen3_5ForCausalLM.from_pretrained(BASE,device_map={"":"cuda"},dtype=torch.bfloat16,attn_implementation="sdpa")
        path=args.adapter or str(HERE/"adapters"/("known" if args.mode=="guide" else "general"))
        model=PeftModel.from_pretrained(net,path).eval()
    for item in items:
        answer={"prompt":item["prompt"]}
        if not args.dry_run:
            answer.update(generate(model,tok,[item["prompt"]],200)[0])
            if args.mode!="guide":
                answer["checked_claims"]=validate_claims(answer["generated"],item["facts"])
        result["outputs"].append(answer)
    content=json.dumps(result,indent=2)
    if args.out:
        args.out.write_text(content,encoding="utf-8")
    else:
        print(content)


if __name__=="__main__":
    main()
