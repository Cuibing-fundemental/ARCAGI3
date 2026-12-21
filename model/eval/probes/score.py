"""Calculate matched macro scores and paired game-cluster bootstrap intervals."""
import collections
import hashlib
import json
import statistics

import numpy as np
from evaluate import HERE, MODELS, path_for, save


def answer(model, stem, name):
    obj = json.loads(path_for(model,stem,name).read_text())
    return [int(a == "Y") for a in obj["answer"]]


def read(path):
    return json.loads(path.read_text())


def macro(rows, values):
    by = collections.defaultdict(list)
    for row, v in zip(rows,values,strict=True):
        by[row["rule"]].append(v)
    return statistics.mean(statistics.mean(s) for s in by.values())


def accuracy(rows, preds):
    return 100 * macro(rows, [r["correct"] == p for r,p in zip(rows,preds,strict=True)])


def grouped(vals):
    matrix = np.array(vals)
    rng = np.random.default_rng(173)
    indices = rng.integers(0,len(matrix),size=(20000,len(matrix)))
    boot = np.mean(matrix[indices],axis=1)
    return dict(score=round(float(matrix.mean()),3), ci=[round(float(v),3) for v in np.quantile(boot,[.025,.975])])


def main():
    games, notes, outputs = [],{},{}
    item_files = sorted((HERE/"items").glob("*.json"))
    assert len(item_files) == 38
    for p in item_files:
        d = read(p)
        rows = d["test"]
        raw = read(HERE/"data"/p.name)
        record = dict(game=d["game"], source=d["source"], paths=raw["levels"], branches=raw["branch_count"],
                      rules=len(d["fields"]), questions=len(rows), fields=d["fields"])
        games.append(record)
        if not rows:
            continue
        assert len(set((r["rule"],r["frame"],r["action"]) for r in rows)) == len(rows)
        lookup = {(r["rule"],r["cue"]):r["correct"] for r in d["support"]}
        local = [r for r in rows if d["fields"][r["rule"]]!="level advances"]
        record["lookup"] = accuracy(local,[lookup[r["rule"],r["cue"]] for r in local]) if local else None
        record["yes_rate"] = accuracy(rows,[1]*len(rows))
        for model in MODELS:
            base = accuracy(rows,answer(model,p.stem,"none"))
            direct = accuracy(rows,answer(model,p.stem,"direct"))
            transfer = {}
            for reader in MODELS:
                stripped = model.replace(":","-")
                acc = accuracy(rows,answer(reader,p.stem,"book-"+stripped))
                reader_base = accuracy(rows,answer(reader,p.stem,"none"))
                transfer[reader] = {"book":acc,"base":reader_base,"gain":acc-reader_base}
            t = statistics.mean(r["gain"] for r in transfer.values())
            ind = direct-base
            record[model] = dict(base=base,direct=direct,I=ind,T=t,G=(ind+t)/2,
                                 book=statistics.mean(r["book"] for r in transfer.values()),
                                 reader_base=statistics.mean(r["base"] for r in transfer.values()),readers=transfer)
            for label in ("goal","local"):
                ids=[i for i,r in enumerate(rows) if (d["fields"][r["rule"]]=="level advances")==(label=="goal")]
                if not ids:
                    continue
                def acc(m, name):
                    preds=answer(m,p.stem,name)
                    return accuracy([rows[i] for i in ids],[preds[i] for i in ids])
                record[model][label] = dict(I=acc(model,"direct")-acc(model,"none"),
                    T=statistics.mean(acc(m,"book-"+model.replace(":","-"))-acc(m,"none") for m in MODELS))
    overlap = {g["game"] for g in games if g["source"]=="official" and g["rules"]} & {g["game"] for g in games if g["source"]=="custom" and g["rules"]}
    for source in ("official","custom"):
        all_games = [g for g in games if g["source"] == source]
        for matched in (False,True):
            group = [g for g in all_games if g["questions"] and (not matched or g["game"] in overlap)]
            tag = source + ("-matched" if matched else "")
            results = dict(games=len(group),inventory=len(all_games),rules=sum(g["rules"] for g in group),
                           questions=sum(g["questions"] for g in group),excluded=[g["game"] for g in all_games if not g["questions"]],
                           lookup=grouped([g["lookup"] for g in group if g["lookup"] is not None]), positive_rate=grouped([g["yes_rate"] for g in group]))
            for model in MODELS:
                results[model] = {k:grouped([g[model][k] for g in group]) for k in ("base","direct","book","reader_base","I","T","G")}
                results[model]["readers"] = {r:grouped([g[model]["readers"][r]["gain"] for g in group]) for r in MODELS}
                for label in ("goal","local"):
                    available=[g for g in group if label in g[model]]
                    results[model][label] = {k:grouped([g[model][label][k] for g in available]) for k in ("I","T")}
            results["model_difference_G_gemma_minus_qwen"] = grouped([g[MODELS[1]]["G"]-g[MODELS[0]]["G"] for g in group])
            outputs[tag] = results
    digest = hashlib.sha256()
    for p in item_files:
        digest.update(p.name.encode()+b"\0"+p.read_bytes())
    save(HERE/"scores.json",{"items_sha256":digest.hexdigest(),"benchmarks":outputs,"games":games})
    for key, d in outputs.items():
        print(key,d["games"],d["questions"],[(m,{k:d[m][k] for k in ("I","T","G")}) for m in MODELS])


if __name__ == "__main__":
    main()
