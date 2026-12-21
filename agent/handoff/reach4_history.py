"""A causal state for Qwen3.5-4B. The policy never sees the handoff index or target trajectory."""
from collections import Counter,defaultdict
import hashlib
import sys
import re
import weakref
import gc
import numpy as np
from last_reward import observation,EFFECTS
from perception import build,gridmask,action_text
from world import Episode,digest

LETTERS="ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NO_HISTORY="No action observed yet."
NO_EFFECT="No clear effect observed yet."


def sha_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def summary_name(cond,c,effect):
    target=("clicking color "+cond[6:]) if cond.startswith("click-") else cond
    return f"After {target}, color {c} {effect}."


def compress(events):
    """Each token is a native action, optional no-change mark, and its lossless run length."""
    return " ".join(s if k==1 else s+"*"+str(k) for s,k in events) or "none"


class History:
    def __init__(self):
        self.events=[]
        self.changes=[]
        self.n=0
        self.by_trigger=Counter()
        self.hits=defaultdict(Counter)
        self.overall=Counter()
        self.last={}
        self.penalties=Counter()

    def update(self,before,action,after):
        trigger,effects=observation(before,action,after)
        self.n+=1
        self.by_trigger[trigger]+=1
        self.hits[trigger].update(effects)
        self.overall.update(effects)
        self.last[trigger]=self.n
        h=hashlib.sha256(gridmask(before)).digest()
        self.penalties[h,action]+=1
        delta=before!=after
        self.changes.append(format(int(np.bincount(after[delta],minlength=16).argmax()),"X") if delta.any() else ".")
        token=action_text(action)
        if gridmask(before)==gridmask(after):token+="~"
        if self.events and token==self.events[-1][0]:self.events[-1][1]+=1
        else:self.events.append([token,1])

    def rules(self):
        if self.n==0:return "",[NO_HISTORY]
        candidates=[]
        for trigger,total in self.by_trigger.items():
            others=self.n-total
            for (color,effect),matched in self.hits[trigger].items():
                other=self.overall[color,effect]-matched
                contrast=matched/total-(other/others if others else 0.)
                movement=effect.startswith("moves ")
                quality=contrast+0.14*matched/(total+1)+0.09*movement
                candidates.append((quality,self.last[trigger],matched,trigger,color,effect,other))
        if not candidates:return "",[NO_EFFECT]
        ranked=sorted(candidates,reverse=True)
        selected=[]
        for unique in (True,False):
            for row in ranked:
                if len(selected)==3:break
                if row in selected or (unique and any(old[3]==row[3] for old in selected)):continue
                selected.append(row)
        selected.sort(key=lambda item:(item[3],item[4],EFFECTS.index(item[5])))
        texts=[]
        entries=[]
        for i,(_,_,yes,cond,c,effect,other) in enumerate(selected):
            total=self.by_trigger[cond]
            value=summary_name(cond,c,effect)
            texts.append(value)
            entries.append(f"{LETTERS[i]} {value} {yes}/{total} vs {other}/{self.n-total}")
        if len(texts)==1:return "",texts
        q=("Infer one rule from all observed moves. Counts are effect hits/tries for this action vs other actions. "
           "Prefer reliable action-specific effects. Choose one letter.\n"+"\n".join(entries)+"\nRule:")
        return q,texts

    def penalties_for(self,g,options):
        h=hashlib.sha256(gridmask(g)).digest()
        return [2.5*self.penalties[h,v] for v in options.values()]


def decision_text(trace,rule,obs):
    return ("Solve this grid puzzle. U D L R are directions, S activates, Z undoes. Other letters click x,y at color c. "
            "Reply with one legal letter.\nAll moves (*n repeats, ~ unchanged interior): "+trace+
            "\nRule inferred from play history: "+rule+"\n"+obs)


class Question:
    def __init__(self,key,frames,history,legal,stream):
        assert len(frames)==len(history)+1==stream.n+1
        self.rule_prompt,self.rules=stream.rules()
        self.trace=compress(stream.events)
        if stream.changes:self.trace+="\nMost common new color on changed pixels each step (hex, . if none): "+"".join(stream.changes)
        view=build(key,frames,history,legal)
        self.obs=view["obs"]
        self.options=view["options"]
        self.nearest=view["nearest"]
        self.last_action=history[-1] if history else None
        self.penalty=stream.penalties_for(frames[-1],self.options)
        assert len(set(self.options.values()))==len(self.options)>0
        assert len(self.rules)==1 or self.rule_prompt

    def decision(self,index):
        return decision_text(self.trace,self.rules[index],self.obs)


def _detach_modules(items):
    for name,module in items:
        if sys.modules.get(name) is module:
            del sys.modules[name]


def _isolated_game(key):
    # The native loader registers one or two unique modules per episode. Their
    # class definitions must remain isolated, but can be released with the game.
    before=set(sys.modules)
    episode=Episode(key)
    added=[(name,sys.modules[name]) for name in set(sys.modules)-before
           if re.fullmatch(r"generated_[0-9a-f]{32}",name)]
    weakref.finalize(episode,_detach_modules,added)
    return episode


class Player:
    """Retain all pixel arrays and all actions, including the complete replayed prefix."""
    initialized=0

    def __init__(self,key):
        Player.initialized+=1
        if Player.initialized%96==0:gc.collect()
        self.e=_isolated_game(key)
        self.stream=History()

    def play(self,move):
        before=self.e.grid
        self.e.play(move)
        self.stream.update(before,move,self.e.grid)
        return self.e.status

    def ask(self):
        e=self.e
        assert e.status=="running"
        return Question(e.key,e.frames,e.history,e.legal(),self.stream)


def pick(scores,penalties=None):
    assert scores
    if penalties is None:return max(range(len(scores)),key=scores.__getitem__)
    assert len(scores)==len(penalties)
    return max(range(len(scores)),key=lambda i:scores[i]-penalties[i])


def greedy(question,rule_logits,move_logits):
    idx=pick(rule_logits)
    move=pick(move_logits,question.penalty)
    return list(question.options.values())[move],question.rules[idx]
