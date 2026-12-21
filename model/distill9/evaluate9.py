"""Native adaptive handoff evaluation. Identical history, budget and scoring for all arms."""
import argparse
from common9 import OUT, HASHES, check, initial, keys, student, sha, save, read_json, provenance, write_once
from reach4_core import dump
from reach4_jump import process
from reach4_infer import Driver
from network import info

def evaluate(p, path, label, split, dest=None, driver=None):
    folder = dest or (OUT / "eval" / label / split)
    meta = dict(model="Qwen3.5-9B", adapter=sha(path / "adapter_model.safetensors") if path else None,
                arm=label, split=split, ids=keys(split), dataset=HASHES, sources=provenance(),
                runtime=info(), stride=5, budget="k", start=1, cap=8192, batch=32)
    if driver is not None:
        meta["decoder"] = driver.settings()
    write_once(folder / "protocol.json", meta)
    summary = folder / "summary.json"
    trace = folder / "rollouts.json.gz"
    if summary.is_file():
        result = read_json(summary)
        assert result["rollouts"] == sha(trace) and result["protocol"] == sha(folder / "protocol.json")
        return result
    p.model.eval()
    driver = driver if driver is not None else Driver(p, cap=8192, batch=32)
    result, logs = process(driver, keys(split), label + "/" + split)
    assert len(result["records"]) == len(keys(split))
    dump(trace, logs)
    save(summary, result | dict(rollouts=sha(trace), protocol=sha(folder / "protocol.json")))
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("--splits", nargs="+", default=["dev","test"], choices=["dev","test"])
    args = parser.parse_args()
    check()
    path = None if args.arm == "base" else initial() if args.arm == "sft" else OUT / "train" / args.arm / "final"
    p = student(path)
    for split in args.splits:
        evaluate(p, path, args.arm, split)
