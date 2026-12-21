"""Recheck the supervised comparisons and export only the requested arms."""
from pathlib import Path
import csv
from world import HERE, DS, LEVELS, keys, read_json, save
from audit_results import manual, probes, eval_stage, rollout, actions, sha
from analyze import OUT, summarize, compare, action_summary
from effects import contrast, vector

RUNS=HERE/"runs"

def check_training(root):
    config=read_json(root/"sft-config.json")
    assert config["args"]["seed"]==4711 and config["args"]["precision"]=="bf16"
    log=read_json(root/"sft-log.json")
    assert len(log)==1167 and log[-1]["epoch"]==3
    scores=[]
    for i in (1,2,3):
        epoch=root/f"epoch{i}"
        a,r=probes(epoch,"dev")
        full=rollout(epoch,"dev-full.json","dev")
        tail=rollout(epoch,"dev-tail3.json","dev",3)
        scores.append([full["wins"],tail["wins"],a,r])
    choice=scores.index(max(scores))+1
    assert read_json(root/"selection.json")==dict(scores=scores,epoch=choice)
    folder=root/f"epoch{choice}"
    assert manual(folder)==manual(root/"sft")
    print("Epoch selection verified",root.name,choice,scores)
    return dict(epoch=choice,scores=scores,counts=config["counts"],seed=config["args"]["seed"],
                adapter_sha256=sha(folder/"adapter_model.safetensors"))

def main():
    models={}
    train={}
    versions={}
    comparisons={}
    for n in ("4","9"):
        base="main"+n
        root=RUNS/base
        train[base]=check_training(root)
        for stage in ("base","sft"):
            versions[base+"-"+stage]=root/stage
        comparisons[base]=compare([root/"sft",root/"base"],[1,-1])
    comparisons["size-sft"]=compare([RUNS/"main9/sft",RUNS/"main4/sft"],[1,-1])
    comparisons["size-gain"]=compare([RUNS/f"main{n}"/part for n in ("9","4") for part in ("sft","base")],[1,-1,-1,1])
    for name in ("random","nearest"):
        versions[name]=RUNS/"controls"/name
    verified={}
    cols=["key","source","budget","reference_steps"]
    table={k:[k,LEVELS[k]["source"],LEVELS[k]["budget"],len(LEVELS[k]["path"])] for k in keys("test")}
    for name,folder in versions.items():
        verified[name]=eval_stage(folder,name.startswith("main"))
        models[name]=summarize(folder)
        for mode in ("full","tail1","tail3","tail5"):
            records=read_json(folder/f"test-{mode}.json")
            cols.extend([f"{name}_{mode}_won",f"{name}_{mode}_moves"])
            for r in records:
                table[r["key"]].extend([int(r["status"]=="advance"),len(r["steps"])])
    aux={}
    f=RUNS/"main4/checks/sft"
    if (f/"verified.json").exists() and (f/"no-rules.json").exists():
        aux["no_rules"]=rollout(f,"no-rules.json","test",0,True)
        aux["no_rules_vs_own"]=contrast(vector(RUNS/"main4/sft/test-full.json"),vector(f/"no-rules.json"))
        if (f/"train-actions.json").exists():
            actions(f/"train-actions.json","train")
            aux["train_actions"]=action_summary(read_json(f/"train-actions.json"))
    with (OUT/"sft-levels.csv").open("w",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(cols)
        for row in table.values():
            assert len(row)==len(cols)
            w.writerow(row)
    save(OUT/"sft-results.json",dict(training=train,scores=models,comparisons=comparisons,verification=verified,auxiliary=aux))
    print("Verified full runs",[(label,v["full"]["wins"]) for label,v in verified.items()])
    print("Model test actions",sum(v["full"]["steps"] for label,v in verified.items() if label.startswith("main")))
    print("Scale contrast",comparisons["size-gain"]["full"])

if __name__=="__main__":
    main()
