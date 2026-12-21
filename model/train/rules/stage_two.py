"""Select the phase-one checkpoint by validation transfer, then learn open books."""
from pathlib import Path
import subprocess
import sys
import json
from score import read,aggregate


def run(*args):
    print("Running",*args,flush=True)
    subprocess.run([sys.executable,"-u",*args],check=True)


def main():
    rows=[json.loads(l) for l in Path("data/dev.jsonl").read_text().splitlines()]
    scores={}
    for ep in (1,2):
        path=f"panels/epoch{ep}"
        scores[path]=aggregate(rows,read(Path(path)/"dev.json"))["mean"]["transfer"]
    start=max(scores,key=scores.get)
    print("Validation transfer",scores,"Starting from",start,flush=True)
    Path("start.json").write_text(json.dumps(dict(scores=scores,start=start),indent=2))
    run("runner.py","train","--data","mixed","--adapter",start,"--batch","2","--accum","8",
        "--lr","0.00005","--epochs","2","--out","mixed")
    for folder in ("mixed/epoch1","mixed/epoch2"):
        run("blind.py","--task","dev","--adapter",folder,"--out",folder)
    run("blind.py","--task","dev","--out","base")
    print("Completed",flush=True)


if __name__=="__main__":
    main()
