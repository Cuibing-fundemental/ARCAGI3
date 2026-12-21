"""Post-hoc native label checks for the frozen-action intervention."""
from common9 import DS, LEVELS, OUT, read_json, sha, HOME, save

def main():
    src=read_json(OUT/"letter-probe.json")
    assert src["script"]==sha(HOME/"letter_probe9.py")
    audit={}
    for split in ("dev","test"):
        data=src["sets"][split]
        targets={r["key"]:r["same"] for r in read_json(DS/f"labels_{split}.json")
                 if r["t"]==len(LEVELS[r["key"]]["path"])-1}
        results={}
        for name,fn in [("all",lambda r:True),("single",lambda r:r["one_token"]),
                        ("early_pair",lambda r:"early" in r["answer"]),
                        ("losses",lambda r:r["direct_win"] and not r["native_win"]),
                        ("same",lambda r:r["same_prompt"])]:
            group=[r for r in data["rows"] if fn(r)]
            assert all((r["chosen"] in targets[r["key"]])==r["native_win"] for r in group)
            totals={v:sum(r["answer"][v] in targets[r["key"]] for r in group)
                    for v in ["direct","original","control","swapped","masked"]}
            totals["n"]=len(group)
            totals["followed"]=sum(r["answer"]["control"]==r["letter"] and r["answer"]["swapped"]==r["alternative"] for r in group)
            totals["vllm_original"]=sum(r["native_win"] for r in group)
            totals["vllm_direct"]=sum(r["direct_win"] for r in group)
            results[name]=totals
        audit[split]=results
        print(split,data["summary"])
        print(split,results)
    save(OUT/"letter-probe-audit.json",audit)
if __name__=="__main__":
    main()
