"""Prepare observed training histories. Never pass reference actions to the teacher."""
from collections import Counter
from common9 import DS, OUT, SUFFIX, LEVELS, check, keys, save, read_json, sha
from reach4_history import Player, LETTERS
from reach4_learning import rule_target
from world import digest

def prepare():
    check()
    labels = {(d["key"],d["t"]):d for d in read_json(DS / "labels_train.json")}
    assert len(labels) == 3602
    manifest = read_json(DS / "manifest.json")
    counts = Counter()
    rows = []
    for key in keys("train"):
        path = LEVELS[key]["path"]
        p = Player(key)
        for t, action in enumerate(path):
            k = len(path) - t
            lab = labels[key,t]
            assert digest(p.e.grid) == manifest[key]["frames"][t]
            if k <= SUFFIX:
                counts["suffix"] += 1
                if lab["same"]:
                    q = p.ask()
                    rule, quality = rule_target(key,q,p.stream)
                    target = lab["same"]
                    assert set(target) <= q.options.keys()
                    example = dict(key=key,t=t,k=k,source=LEVELS[key]["source"],
                        text=q.decision(rule[0]),choices="".join(q.options),target=target,
                        rule_prompt=q.rule_prompt,rule_choices=LETTERS[:len(q.rules)],
                        rule_target=[LETTERS[i] for i in rule] if max(quality)>0 and len(rule)<len(q.rules) else [],
                        penalty=q.penalty, switch=t>0 and path[t-1]!=action,
                        direct=next((c for c,v in q.options.items() if v==action),None))
                    rows.append(example)
                    counts["eligible"] += 1
                    counts[example["source"]] += 1
                    counts["last"] += int(k==1)
                    counts["switch"] += int(example["switch"])
                    counts["one_choice"] += int(len(q.options)==1)
                else:
                    counts["no_target_in_menu"] += 1
            status = p.play(action)
            assert digest(p.e.grid)==lab["after"]
            assert status==("advance" if k==1 else "running")
    counts["levels"] = len({r["key"] for r in rows})
    counts["distinct_prompts"] = len({r["text"] for r in rows})
    assert counts["suffix"] == sum(min(SUFFIX,len(LEVELS[k]["path"])) for k in keys("train"))
    assert len(rows)==len(set((r["key"],r["t"]) for r in rows))
    save(OUT/"suffix.json",rows)
    save(OUT/"counts.json",dict(counts))
    print("Training suffix",dict(counts),sha(OUT/"suffix.json"),flush=True)

if __name__=="__main__":
    prepare()
