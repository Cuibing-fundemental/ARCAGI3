"""Rebuild custom sets in a scratch tree without modifying the source dataset."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from export import HERE, PIPE, manifest, portable

DATA = HERE / "data"
COUNTS = json.loads((DATA / "runtime/resources/visual-sets/official_counts.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", nargs="*", help="Family names (default: all)")
    parser.add_argument("--verify", action="store_true", help="Solve maps, verify, and package playable games")
    parser.add_argument("--output", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    games = args.games or sorted(COUNTS)
    if not set(games) <= COUNTS.keys():
        parser.error(f"Choose from {sorted(COUNTS)}")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    pipe = root / "pipeline-new"
    local = pipe / ".local"
    registry = root / "Kaggle-Starter/environment_files"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "checks")
    for folder in ("pipeline_new", "vendor", "schemas", "templates", "prompts"):
        shutil.copytree(PIPE / folder, pipe / folder, ignore=ignore)
    shutil.copy2(PIPE / "uv.lock", pipe / "uv.lock")
    shutil.copytree(DATA / "runtime/resources", local, ignore=ignore)
    shutil.copytree(HERE / "generators", local, dirs_exist_ok=True, ignore=ignore)
    shutil.copytree(DATA, registry, ignore=ignore)
    env = dict(os.environ, PYTHONPATH=str(pipe), PYTHONDONTWRITEBYTECODE="1")
    def run(script, *argv):
        subprocess.run([sys.executable, "-B", str(local / "visual-sets" / script), *argv],
                       env=env, cwd=pipe, check=True)
    for g in games:
        path = local / "visual-sets" / g / "sets.json"
        previous = json.loads(path.read_text())
        path.unlink()
        run(f"{g}/build.py")
        result = json.loads(path.read_text())
        sets = result["sets"]
        if [s["id"] for s in sets] != list("abc") or any(len(s["levels"]) != COUNTS[g] for s in sets):
            raise ValueError(f"Unexpected sets: {g}")
        print(g, "levels", 3 * COUNTS[g], "matches original", result == previous, flush=True)
        if args.verify:
            run("verify_sets.py", g)
            run("publish.py", g)
            for v in "abc":
                portable(registry / "custom" / g / ("set" + v) / (g + ".py"))
    if args.verify:
        for original in (registry / "runtime/resources").rglob("*"):
            if original.is_file():
                source = local / original.relative_to(registry / "runtime/resources")
                shutil.copy2(source, original)
        manifest(registry)
        print("Playable export:", registry)
    else:
        print("Generated layouts:", local / "visual-sets")


if __name__ == "__main__":
    main()
