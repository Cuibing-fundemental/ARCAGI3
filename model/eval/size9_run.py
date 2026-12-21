"""Run a reproducible serial comparison on one GPU with fixed final checkpoints."""
import argparse
import json
import os
import hashlib
import subprocess
from pathlib import Path
import sys
import time

ROOT=Path("runs/last-rule9")
ARMS={"terminal":0.0,"bonus":0.25}


def run(arm,*args):
    out=ROOT/arm if arm else ROOT
    command=[sys.executable,"-u","size9_rl.py","--out",str(out),"--inference","48",
             "--batch","2","--bonus",str(ARMS.get(arm,0.0)),*args]
    print("Command",*command,time.asctime(),flush=True)
    subprocess.run(command,check=True)


def finished(arm):
    path=ROOT/arm/"rl/latest.json"
    if not path.is_file():return False
    meta=json.loads(path.read_text())
    if meta["adapter"]!="final":return False
    buf=(path.parent/"final/adapter_model.safetensors").read_bytes()
    assert hashlib.sha256(buf).hexdigest()==meta["sha"]
    return True


def eval_jobs():
    for windows,extra in [((5,7,10,3),[]),((6,8,9),["--blind"]),((0,),[])]:
        for arm in ("","terminal","bonus"):
            stage="rl" if arm else "sft"
            out=ROOT/arm/"evaluation"/stage
            targets=[out/"language"/("test-tail"+str(n)+".json" if n else "test-full.json") for n in windows]
            if extra:
                targets.extend(out/"blind"/f"test-tail{n}.json" for n in (5,7,10))
            if all(p.exists() for p in targets):continue
            run(arm,"--eval",stage,"--windows",*map(str,windows),*extra)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--resume",action="store_true")
    cfg=p.parse_args()
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))==1
    for arm in ARMS:
        if cfg.resume and finished(arm):continue
        run(arm,*(["--resume"] if cfg.resume else []))
        assert finished(arm)
    eval_jobs()
    print("All study phases complete",time.asctime(),flush=True)
