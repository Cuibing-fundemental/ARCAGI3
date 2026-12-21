"""Assemble the historical flat Python modules in an isolated work directory."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

MODEL = Path(__file__).resolve().parent
ROOT = MODEL.parent
BENCH = ROOT / "benchmark"
AGENT = ROOT / "agent"
WORK = MODEL / "work"


def stage():
    # The studies introspect sibling paths and hash the source of each run.
    groups = {
        "pass-study": [MODEL / "train", MODEL / "eval", BENCH / "samples", AGENT / "handoff"],
        "rule-sft": [MODEL / "train/rules", MODEL / "eval/rules", AGENT / "rules"],
        "rule-evaluation": [BENCH / "probes", MODEL / "eval/probes"],
    }
    for suite, sources in groups.items():
        dest = WORK / suite
        dest.mkdir(parents=True, exist_ok=True)
        copied = set()
        for src in sources:
            for file in src.iterdir():
                if not file.is_file():
                    continue
                if file.name in copied:
                    raise ValueError(f"Duplicate module: {file.name}")
                copied.add(file.name)
                shutil.copy2(file, dest / file.name)
    for name in ("knowledge.json", "sources.json"):
        shutil.copy2(BENCH / "data/annotations" / name, WORK / "rule-sft" / name)
    for folder in [*(MODEL / "eval").glob("*-study"), MODEL / "eval/sft-talk"]:
        shutil.copytree(folder, WORK / "pass-study" / folder.name, dirs_exist_ok=True)
    for group in ("visual-sets", "visual-pilots"):
        shutil.copytree(BENCH / "generators" / group, WORK / "generators" / group, dirs_exist_ok=True)
    shutil.copy2(BENCH / "data/runtime/resources/visual-sets/official_counts.json",
                 WORK / "generators/visual-sets/official_counts.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["pass-study", "rule-sft", "rule-evaluation"], default="pass-study")
    parser.add_argument("entry", help="prepare, samples, test, stage, or a script filename")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not (BENCH / "data/annotations/official_paths.json").is_file():
        parser.error("Restore the dataset under benchmark/data first.")
    stage()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    def run(*argv):
        subprocess.run([sys.executable, "-B", *argv], cwd=WORK / args.suite, check=True)
    if args.entry == "stage":
        return
    if args.entry in ("prepare", "samples", "test"):
        if args.suite != "pass-study":
            parser.error("Use the default suite for this command.")
        if args.entry == "test":
            run("-m", "unittest", "reach4_test", "reach4_jump_test")
            return
        run("pack.py")
        run("-m", "zipfile", "-e", "inputs.zip", ".")
        run("world.py")
        run("induction.py")
        run("perception.py")
        if args.entry == "samples":
            run("branches.py")
            run("test_integrity.py")
            run("verify.py", "--split")
    else:
        if not args.entry.endswith(".py") or not (WORK / args.suite / args.entry).is_file():
            parser.error("Expected an available Python script.")
        run(args.entry, *args.args)


if __name__ == "__main__":
    main()
