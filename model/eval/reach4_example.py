"""Reproduce the two supervised labels on a custom training trajectory."""
from reach4_core import *
from reach4_learning import rule_target,independent_counts,parse
import sys
sys.path.insert(0,str(HERE/"sft-talk"))
import measure

OUT=HERE/"reach4-study"


def run():
    name="ls20-b-01"
    level=LEVELS[name]
    assert level["source"]=="custom" and level["split"]=="train"
    assert level["path"]==[1,1,1,4,4,4]
    measure.IMAGES=OUT/"tex/figures"
    p=Player(name)
    for i,act in enumerate(level["path"]):
        if i==3:
            q=p.ask()
            ids,soft=rule_target(name,q,p.stream)
            external=independent_counts(name,"train")
            assert ids==[2] and soft==[72/78,75/78,1.]
            assert q.rules[ids[0]]=="After U, color 12 moves up."
            assert external["U"]==78 and all(external[parse(r)]==v for r,v in zip(q.rules,[72,75,78]))
            assert p.stream.by_trigger["U"]==3
            assert all(p.stream.hits["U"][parse(r)[1:]]==3 for r in q.rules)
            assert q.options["R"]==act
            row=next(r for r in read_json(DS/"labels_train.json") if r["key"]==name and r["t"]==i)
            assert row["same"]==["R"]
            packet=dict(key=name,t=i,choices=q.rules,question=q.rule_prompt,scores=soft,rule=ids[0],
                    picked=q.rules[ids[0]],decision=q.decision(ids[0]),target=row["same"],after=row["after"])
        if i in (0,3,4):measure.board("ls20-b1-"+str(i),p.e.grid,8)
        p.play(act)
        if i==3:assert digest(p.e.grid)==packet["after"]
    assert p.e.status=="advance"
    packet.update(m=6,actions=level["path"],frames=[digest(g) for g in p.e.frames])
    save(OUT/"checked/supervision.json",packet)
    print("Verified custom training example",name,packet["scores"],packet["target"])


if __name__=="__main__":run()
