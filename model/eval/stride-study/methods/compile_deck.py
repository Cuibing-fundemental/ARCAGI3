"""Render the Chinese maximum handoff evaluation with the existing verified XeLaTeX build."""
from pathlib import Path
import sys
import argparse

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/"sft-talk"))
import build


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--plugin",type=Path,required=True)
    p.add_argument("--scratch",type=Path)
    args=p.parse_args()
    build.SOURCE=ROOT/"tex"
    build.PREVIEW=ROOT/"tmp/pdfs"
    build.OUTPUT=ROOT/"output/pdf"
    build.build("ARCAGI3-4B-methods",args.plugin,args.scratch)


if __name__=="__main__":
    main()
