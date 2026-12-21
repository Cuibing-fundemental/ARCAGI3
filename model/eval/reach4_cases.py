"""Extract matched wins and losses, replay the raw observations, and render the example grids."""
import sys
from collections import Counter
from reach4_core import *
from reach4_verify import check_action,advance
from reach4_history import pick

sys.path.insert(0,str(HERE/"sft-talk"))
import measure

OUT=HERE/"reach4-study"
CASES={"cn04-c-01":3,"s5i5-c-02":3,"tr87-official-l05":5,"sb26-c-03":3}


def expand(stage,key,last):
    root=ROOT/stage/"test"
    ref=LEVELS[key]["path"]
    history=[]
    series=[]
    for k in range(1,last+1):
        d=load(root/"parts"/f"{k:03}.json.gz")
        event=d["predictions"][list(d["results"]).index(key)]
        state,n,t=d["results"][key]
        if event[0]==ref[-k]:
            history=[event]+history
        else:
            item=next(t for t in d["trials"] if t["key"]==key)
            assert item["events"][0]==event
            history=item["events"]
        assert n==len(history)
        series.append(state)
    agent=Player(key)
    stats=Counter()
    for a in ref[:-last]:advance(agent.e,agent.stream,stats,a)
    records=[]
    for j,event in enumerate(history):
        check_action(agent.e,agent.stream,event,stats)
        q=agent.ask()
        move,text,_,__,rs,ms=event
        i=pick(rs)
        assert text==q.rules[i]
        info=dict(action=move,rule=text,prompt=q.rule_prompt,choices=q.rules,selected=i,
            rule_logits=rs,move_prompt=q.decision(i),options=q.options,logits=ms,
            penalty=q.penalty,frame=digest(agent.e.grid))
        if move>=4096:info["xy"]=[move%64,(move//64)%64]
        records.append(info)
        if key in ("cn04-c-01","s5i5-c-02"):
            if j==0 and stage=="tuned":
                measure.board(key+"-start",agent.e.grid,8)
            elif j and (j==1 and stage=="tuned" or j==2):
                measure.board(key+"-"+stage+"-"+str(j),agent.e.grid,8)
        advance(agent.e,agent.stream,stats,move)
        info["after"]=digest(agent.e.grid)
    observed=agent.e.status if agent.e.status!="running" else "cutoff"
    assert observed==state and state==series[-1]
    return dict(reference=ref,states=series,k=last,status=state,steps=records)


def main():
    measure.IMAGES=OUT/"tex/figures"
    data={}
    for key,k in CASES.items():
        pair={stage:expand(stage,key,k) for stage in ("tuned","rl")}
        assert pair["tuned"]["steps"][0]["frame"]==pair["rl"]["steps"][0]["frame"]
        assert pair["tuned"]["status"]!=pair["rl"]["status"]
        data[key]=pair
        for stage,group in pair.items():
            print(key,stage,group["states"],[rec.get("xy",rec["action"]) for rec in group["steps"]])
    save(OUT/"checked/cases.json",data)


if __name__=="__main__":main()
