"""Run successive local processes on the one GPU owned by the enclosing experiment."""
import argparse
import os
import sys
from pathlib import Path
import subprocess
import time


def task(*args):
    root=Path(__file__).resolve().parent
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="0"
    print("Starting",*args,time.asctime(),flush=True)
    subprocess.run([sys.executable,"-u",*args],cwd=root,check=True)
    print("Completed",*args,time.asctime(),flush=True)


def evaluate(*stages,through=0):
    for stage in stages:
        task("reach4_eval.py","--stages",stage,"--through",str(through))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("part",nargs="+",choices=["pilot","existing","learn","fresh","full","old"])
    args=p.parse_args()
    for part in args.part:
        if part=="pilot":
            task("reach4_eval.py","--pilot","--stages","base")
        elif part=="existing":
            evaluate("base","sft","old",through=10)
        elif part=="learn":
            task("reach4_train.py","tuned")
            evaluate("tuned",through=10)
            task("reach4_train.py","rl")
        elif part=="fresh":
            evaluate("rl",through=10)
        elif part=="full":
            evaluate("base","sft","tuned","rl")
        elif part=="old":
            evaluate("old")
    print("Completed all phases",*args.part,flush=True)


if __name__=="__main__":main()
