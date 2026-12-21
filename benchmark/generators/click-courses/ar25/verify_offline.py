"""Run the current Pipeline New fixed workers against Codex-authored files."""
from pathlib import Path

from check_design_paths import check_design_paths
import shutil
import sys

from pipeline_new.agent import REQUIRED_FILES
from pipeline_new.common import ROOT, digest, file_hash, read_json, runtime_inventory, write_json
from pipeline_new.models import Budget
from pipeline_new.processes import run_helper
from pipeline_new.visual_assets import required_files

OUTPUT = Path(__file__).resolve().parent
BUDGET = Budget(search_seconds=30, max_expansions=100000, memory_mb=3072).model_dump()

def file_inventory(folder):
    return {path.relative_to(folder).as_posix(): file_hash(path)
            for path in sorted(folder.rglob("*")) if path.is_file() and "__pycache__" not in path.parts}

def context(stage):
    work = OUTPUT / f"stage{stage}"
    work.mkdir(exist_ok=True)
    source = {}
    if stage == 1:
        folder = ROOT.parent / "Kaggle-Starter" / "environment_files" / "official" / "ar25" / "0c556536"
        manifest = [{"path": name, "sha256": checksum} for name, checksum in file_inventory(folder).items()]
        source = {"source_root": str(folder), "source_manifest": manifest}
        source_digest = digest(manifest)
    else:
        source_digest = read_json(OUTPUT / "stage1" / "provenance.json")["source_digest"]
    upstream = {str(index): str(OUTPUT / f"stage{index}") for index in range(1, stage)}
    provenance = {number: file_inventory(Path(directory)) for number, directory in upstream.items()}
    engine = ROOT / "vendor" / "arcengine"
    return {"stage": stage, "game_id": "ar25", "require_traced_game": True, "require_visual_assets": True,
            "require_reference_contract": True, "require_search_actions": True, "reference_preview": False, **source,
            "source_digest": source_digest, "inputs": upstream, "input_hashes": provenance,
            "runtime": runtime_inventory(), "work": str(work), "budget": BUDGET,
            "engine_digest": digest({p.relative_to(engine).as_posix(): file_hash(p) for p in engine.rglob("*.py")})}

def worker(mode, stage, ctx):
    key = OUTPUT / "checks" / f"stage{stage}-{mode}.json"
    write_json(key, ctx)
    timeout = 600 if mode in {"search", "replay"} else BUDGET["check_seconds"]
    run_helper(mode, key, timeout=timeout, memory_mb=BUDGET["memory_mb"])
    return read_json(key.with_suffix(".result.json"))

def main():
    for stage in map(int, sys.argv[1:]):
        ctx = context(stage)
        work = Path(ctx["work"])
        if stage == 1:
            worker("script", stage, {**ctx, "script": "extract_reference_summary.py"})
        if stage == 3:
            shutil.copyfile(OUTPUT / "stage1" / "visual_assets.json", work / "visual_assets.json")
        if stage in REQUIRED_FILES:
            for filename in required_files(ctx, REQUIRED_FILES):
                if not (work / filename).is_file():
                    raise FileNotFoundError(filename)
        if stage == 5:
            check_design_paths(ctx)
            worker("search", stage, {**ctx, "budget": {**BUDGET, "search_seconds": 5, "max_expansions": 10000}})
        mode = {6: "search", 7: "replay"}.get(stage, "validate")
        result = worker(mode, stage, ctx)
        write_json(work / "check_result.json", result)
        write_json(work / "provenance.json", {
            "stage": stage, "origin": "codex_subagent" if stage <= 5 else "deterministic",
            "model_api_requests": 0, "reference_preview": False, "source_digest": ctx["source_digest"],
            "runtime": ctx["runtime"], "engine_digest": ctx["engine_digest"],
            "input_hashes": ctx["input_hashes"],
        })
        print(f"Stage {stage}: {result['status']}", flush=True)

if __name__ == "__main__":
    main()