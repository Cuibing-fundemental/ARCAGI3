"""Run the two 9B training arms, three fixed policy evaluations and frozen probes on GPU 0."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from size9_plan import check_inputs
from size9_run import run, finished, eval_jobs, ARMS, ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="0"
    assert not ROOT.exists() or args.resume
    check_inputs()
    for arm in ARMS:
        if args.resume and finished(arm):continue
        run(arm,*(["--resume"] if args.resume else []))
        assert finished(arm)
        meta=json.loads((ROOT/arm/"protocol.json").read_text())
        prior=json.loads((Path("runs/last-rule4")/arm/"protocol.json").read_text())
        assert meta["jobs"]==prior["jobs"]
        assert meta["checkpoints"]==prior["checkpoints"]
        assert all(prior["args"][k]==v for k,v in meta["args"].items()
                   if k not in {"size","batch","out","resume"})
        print("Training protocol matched",arm,time.asctime(),flush=True)
    eval_jobs()
    print("All 9B evaluation files ready",time.asctime(),flush=True)
    subprocess.run([sys.executable,"-u","size9_flip.py","--size","9B"],check=True)
    print("All 9B phases complete",time.asctime(),flush=True)


if __name__=="__main__":
    main()
