"""Validate handwritten r11l artifacts with the pinned pipeline and ARC engine."""
import argparse
from pathlib import Path
import shutil

from pipeline_new.common import ROOT, read_json, write_json
from pipeline_new.manager import Manager, make_context
from pipeline_new.models import Budget
from pipeline_new.processes import run_helper
from pipeline_new.store import Store

OUTPUT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter" / "environment_files" / "official" / "r11l" / "495a7899"
RUN_ID = "codex-r11l-offline"
BUDGET = Budget(search_seconds=45, max_expansions=120_000).model_dump()


def project_for(store):
    projects = store.projects()
    if projects:
        return projects[0]
    manager = Manager(store)
    try:
        return manager.create_project("R11L offline tutorial", "r11l", SOURCE, reference_preview=False)
    finally:
        manager.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, choices=range(1, 8), default=7)
    parser.add_argument("--start", type=int, choices=range(1, 8), default=1)
    args = parser.parse_args()
    store = Store(OUTPUT / "workbench")
    project = project_for(store)
    summary = {}
    for stage in range(args.start, args.through + 1):
        work = OUTPUT / f"stage{stage}"
        ctx = make_context(store, project, stage, work, BUDGET)
        context_file = OUTPUT / f"context_stage{stage}.json"

        def helper(mode):
            log = run_helper(mode, context_file, timeout=180 if mode != "search" else 600, memory_mb=2048)
            (OUTPUT / f"stage{stage}_{mode}.log").write_text(log, encoding="utf-8")
            return read_json(context_file.with_suffix(".result.json"))

        scripts = {1: "extract_source.py", 2: "author_spec.py", 4: "author_curriculum.py", 5: "author_levels.py"}
        if stage in scripts:
            write_json(context_file, {**ctx, "script": scripts[stage]})
            helper("script")
        if stage == 3:
            source_stage = Path(ctx["inputs"]["1"])
            shutil.copyfile(source_stage / "visual_assets.json", work / "visual_assets.json")
            shutil.copyfile(source_stage / "SOURCE_LICENSE.txt", work / "SOURCE_LICENSE.txt")

        write_json(context_file, ctx)
        if stage == 5:
            helper("search")
        mode = {6: "search", 7: "replay"}.get(stage, "validate")
        result = helper(mode)
        if stage == 7:
            write_json(context_file, {**ctx, "script": "audit_frames.py"})
            helper("script")
            write_json(context_file, ctx)
            write_json(context_file.with_suffix(".result.json"), result)
        write_json(work / "check_result.json", result)
        write_json(work / "provenance.json",
                   {"stage": stage, "origin": "codex_subagent" if stage <= 5 else "deterministic",
                    "model_api_requests": 0, "source_digest": ctx["source_digest"],
                    "engine_digest": ctx["engine_digest"], "runtime": ctx["runtime"],
                    "input_heads": store.heads(project["id"])})
        store.publish(project["id"], stage, work, RUN_ID,
                      origin="codex_subagent" if stage <= 5 else "deterministic")
        summary[str(stage)] = result
        print(f"Stage {stage}: {result['status']}", flush=True)
    summary_file = OUTPUT / "summary.json"
    existing = read_json(summary_file) if summary_file.is_file() else {}
    write_json(summary_file, {**existing, **summary})


if __name__ == "__main__":
    main()


