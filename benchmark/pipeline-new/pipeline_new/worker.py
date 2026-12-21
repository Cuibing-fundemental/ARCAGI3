from __future__ import annotations

from pathlib import Path
import shutil
import sys
import time

from .agent import STAGE_NAMES
from .dsh_agent import DshAgent
from .common import confined, file_hash, read_json, write_json
from .manager import make_context
from .processes import run_helper
from .secrets import Credentials
from .store import Store, new_id, now


def copy_search_feedback(prior_work: Path, feedback: Path):
    """Keep counterexample paths usable by the map repair agent."""
    source = prior_work / "search_results.json"
    if not source.is_file() or (feedback / source.name).exists():
        return False
    package = read_json(source)
    feedback.mkdir(parents=True, exist_ok=True)
    for row in package["results"]:
        reference = row.get("actions_file")
        if reference:
            origin = confined(prior_work, reference, existing=True)
            destination = confined(feedback, reference)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, destination)
    shutil.copyfile(source, feedback / source.name)
    return True


def write_report(work: Path, ctx):
    replay = read_json(work / "replay_results.json")
    rule_check = read_json(Path(ctx["inputs"]["2"]) / "check_result.json")
    lines = ["# 七步关卡生成验证报告", "", f"游戏：{ctx['game_id']}", "", "## 验证范围", "",
             "前五步由 API Agent 生成；第六步使用从根重放的前缀树 BFS；第七步通过真实 ARC 引擎执行动作。", "",
             "第二步检查游戏实现与规则用例的一致性；第七步验证游戏到 ARC 的适配。验收不要求与原脚本完全一致。", "",
             f"规则用例：{len(rule_check.get('cases', []))} 个。用例通过不代表已独立证明全部自然语言规则。", "",
             f"逐关引擎回放：{len(replay['levels'])} 关通过。", "",
             "三条连续课程均完成所有关卡、达到引擎胜利状态，并通过重置检查。", "",
             "## 结果", "", "| 课程 | 关卡数 | 结果 |", "| --- | ---: | --- |"]
    for campaign in replay["campaigns"]:
        lines.append(f"| {campaign['variant']} | {campaign['levels_completed']} | 通过 |")
    lines += ["", "可通关与教学有效性是不同结论；当前结果没有证明学习收益，需要另行设计对照实验。", ""]
    (work / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_stage(store, task_id, stage, repair=None):
    task = store.task(task_id)
    project = store.project(task["project_id"])
    credentials = Credentials(store.root)
    task = store.task(task_id)
    if task["status"] in {"cancelled", "cancelling"}:
        return
    store.update_task(task_id, stage=stage)
    directory = store.root / "tasks" / task_id / f"stage{stage}-{new_id()}"
    work = directory / "work"; work.mkdir(parents=True)
    previous = [attempt for attempt in task["attempts"] if attempt["stage"] == stage]
    if task.get("review_feedback"):
        head = store.heads(project["id"]).get(str(stage))
        if not previous and head:
            for name, expected in head["hashes"].items():
                if file_hash(confined(Path(head["directory"]), name, existing=True)) != expected:
                    raise ValueError(f"Published review input was modified: {name}")
            shutil.copytree(head["directory"], work, dirs_exist_ok=True)
        (work / "review_feedback.txt").write_text(task["review_feedback"], encoding="utf-8")
    if previous and stage <= 5:
        prior = Path(previous[-1]["directory"])
        if (prior / "work").exists():
            shutil.copytree(prior / "work", work, dirs_exist_ok=True)
        if (prior / "agent").exists():
            shutil.copytree(prior / "agent", directory / "agent")
        if (prior / "dsh-home").exists():
            shutil.copytree(prior / "dsh-home", directory / "dsh-home")
        if (prior / "dsh-session.json").exists():
            shutil.copyfile(prior / "dsh-session.json", directory / "dsh-session.json")
    if repair:
        head = store.heads(project["id"]).get(str(stage))
        if not previous and head:
            for name, expected in head["hashes"].items():
                if file_hash(confined(Path(head["directory"]), name, existing=True)) != expected:
                    raise ValueError(f"Published repair input was modified: {name}")
            shutil.copytree(head["directory"], work, dirs_exist_ok=True)
        (work / "review_feedback.txt").write_text(repair["feedback"], encoding="utf-8")
        session = directory / "dsh-session.json"
        if session.exists():
            session.unlink()
    for scaffold in {2: ["game.py", "map_protocol.json", "example_maps.json", "rule_cases.json"], 3: ["adapter.py"]}.get(stage, []):
        if not (work / scaffold).exists():
            shutil.copyfile(Path(__file__).resolve().parents[1] / "templates" / scaffold, work / scaffold)
    attempts = task["attempts"] + [{"stage": stage, "directory": str(directory), "started_at": now()}]
    store.update_task(task_id, attempts=attempts)
    remaining = max(1, int(task.get("deadline", time.time() + 18000) - time.time()))
    used = task.get("usage", {}).get(str(stage), {}).get("seconds", 0)
    effective_budget = {**task["budget"], "max_seconds": min(task["budget"]["max_seconds"], int(used + remaining))}
    ctx = make_context(store, project, stage, work, effective_budget)
    if repair and repair.get("frozen_levels") and stage == 5:
        ctx["frozen_levels"] = repair["frozen_levels"]
    if repair and repair.get("search_multiplier") and stage == 6:
        ctx["budget"] = {**ctx["budget"], "search_seconds": task["budget"]["search_seconds"] * repair["search_multiplier"],
                         "max_expansions": task["budget"]["max_expansions"] * repair["search_multiplier"]}
    if repair and repair.get("source_work"):
        feedback = directory / "feedback"
        copy_search_feedback(Path(repair["source_work"]), feedback)
        if feedback.exists():
            ctx["feedback_root"] = str(feedback)
    if stage == 5:
        feedback = directory / "feedback"
        for previous_task in store.tasks(project["id"]):
            if previous_task["id"] == task_id:
                continue
            for attempt in reversed(previous_task.get("attempts", [])):
                if attempt["stage"] not in {6, 7}:
                    continue
                prior_work = Path(attempt["directory"]) / "work"
                copy_search_feedback(prior_work, feedback)
                for name in ("replay_results.json",):
                    if (prior_work / name).is_file() and not (feedback / name).exists():
                        feedback.mkdir(exist_ok=True)
                        shutil.copyfile(prior_work / name, feedback / name)
            if feedback.exists():
                write_json(feedback / "context.json", {"scope": "historical_validation_feedback", "task_id": previous_task["id"],
                           "error": credentials.redact(previous_task.get("error") or ""),
                           "note": "These results refer to prior generated maps, not to the current new variants."})
                ctx["feedback_root"] = str(feedback)
                break
    if stage == 3 and ctx.get("require_visual_assets"):
        shutil.copyfile(Path(ctx["inputs"]["1"]) / "visual_assets.json", work / "visual_assets.json")
    context_path = directory / "context.json"; write_json(context_path, ctx)
    store.event(task_id, "stage_started", stage=stage, name=STAGE_NAMES[stage], directory=str(directory))
    cancelled = lambda: store.task(task_id)["status"] in {"cancelled", "cancelling"}
    if stage <= 5:
        profile = credentials.get(task["profiles"][str(stage)])
        receipt = DshAgent(store, task_id, ctx, profile, cancelled).run()
        # Re-run checks after the Agent's last finish call, before publication.
        run_helper("validate", context_path, timeout=task["budget"]["check_seconds"],
                   memory_mb=task["budget"]["memory_mb"], cancelled=cancelled)
        check = read_json(context_path.with_suffix(".result.json"))
        write_json(work / "check_result.json", check)
        write_json(work / "api_receipt.json", receipt)
    else:
        mode = "search" if stage == 6 else "replay"
        if stage == 6:
            count = len(read_json(Path(ctx["inputs"]["5"]) / "campaigns.json")["levels"])
            timeout = count * ctx["budget"]["search_seconds"] + 60
        else:
            timeout = task["budget"]["max_seconds"]
        def progress(line):
            import json
            try:
                data = json.loads(line)
                if "level_id" in data:
                    store.event(task_id, "runtime_progress", stage=stage, progress=data)
            except ValueError:
                pass
        timeout = min(timeout, max(1, task.get("deadline", time.time() + timeout) - time.time()))
        run_helper(mode, context_path, timeout=timeout, memory_mb=task["budget"]["memory_mb"], cancelled=cancelled, on_output=progress)
        check = read_json(context_path.with_suffix(".result.json"))
        write_json(work / "check_result.json", check)
        if stage == 7:
            write_report(work, ctx)
    write_json(work / "provenance.json", {"source_digest": ctx["source_digest"], "engine_digest": ctx["engine_digest"],
               "runtime": ctx["runtime"], "input_heads": store.heads(project["id"]), "stage": stage, "task_id": task_id})
    verified = make_context(store, project, stage, work, task["budget"])
    if verified["engine_digest"] != ctx["engine_digest"]:
        raise ValueError("Bound engine source changed while the stage was running")
    if verified["runtime"] != ctx["runtime"]:
        raise ValueError("Bound runtime changed while the stage was running")
    if cancelled():
        return
    store.publish(project["id"], stage, work, task_id, origin="api_agent" if stage <= 5 else "deterministic")
    store.event(task_id, "stage_complete", stage=stage, result=check)


def repair_plan(stage, work, error, round_number):
    """Classify observed evidence; resource exhaustion never becomes a bad map."""
    search = work / "search_results.json"
    rows = read_json(search)["results"] if search.is_file() else []
    failed = [row for row in rows if row.get("status") != "candidate"]
    model_errors = {"impure_transition", "nondeterministic", "nondeterministic_transition", "nondeterministic_model"}
    resource_errors = {"time_limit", "expansion_limit", "max_expansions", "max_seconds"}
    if stage == 6 and failed:
        if any(row.get("reason") in model_errors for row in failed):
            target, kind = 2, "game_contract"
        elif any(row.get("reason") in resource_errors for row in failed):
            target, kind = 6, "search_pending"
        else:
            target, kind = 5, "map_or_teaching"
    elif stage == 6:
        if isinstance(error, TimeoutError):
            target, kind = 6, "search_pending"
        else:
            target, kind = 2, "game_contract"
    else:
        # Stage 2 is independently rechecked by the controller before routing replay failures.
        target, kind = 3, "adapter_replay"
    return {"target": target, "kind": kind, "source_work": str(work),
            "search_multiplier": min(4, 2 ** round_number) if kind == "search_pending" else 1,
            "feedback": "Automatic validation failure. Repair the root cause and preserve all required rules.\n"
                        + str(error)[-12000:] + "\nRead feedback/search_results.json and binary counterexamples when present."}


def run(store, task_id):
    task = store.task(task_id)
    stage = task["stage"]
    last = 7 if task["continuous"] else stage
    if not task.get("deadline"):
        store.update_task(task_id, deadline=time.time() + task["budget"].get("total_seconds", 18000))
    repair = task.get("repair_plan")
    rounds = task.get("repair_rounds", 0)
    while stage <= last:
        task = store.task(task_id)
        if task["status"] in {"cancelled", "cancelling"}:
            return
        if time.time() >= task["deadline"]:
            raise TimeoutError("Cumulative automatic pipeline time budget exhausted")
        try:
            run_stage(store, task_id, stage, repair)
        except Exception as exc:
            if stage < 6 or rounds >= task["budget"].get("max_repair_rounds", 6):
                raise
            if store.task(task_id)["status"] in {"cancelled", "cancelling"}:
                return
            rounds += 1
            work = Path(store.task(task_id)["attempts"][-1]["directory"]) / "work"
            repair = repair_plan(stage, work, exc, rounds)
            if stage == 7:
                project = store.project(task["project_id"])
                game_work = Path(store.heads(project["id"])["2"]["directory"])
                check_context = work.parent / "repair-game-check.json"
                write_json(check_context, make_context(store, project, 2, game_work, task["budget"]))
                try:
                    run_helper("validate", check_context, timeout=task["budget"]["check_seconds"],
                               memory_mb=task["budget"]["memory_mb"])
                except Exception as game_error:
                    repair.update(target=2, kind="game_contract", feedback=str(game_error)[-12000:])
            if repair["target"] == 5:
                from .common import digest
                package = read_json(Path(store.heads(task["project_id"])["5"]["directory"]) / "campaigns.json")
                accepted = {r["level_id"] for r in read_json(work / "search_results.json")["results"] if r["status"] == "candidate"}
                repair["frozen_levels"] = {entry["map"]["id"]: digest(entry) for entry in package["levels"] if entry["map"]["id"] in accepted}
                repair["feedback"] += "\nDo not change accepted maps: " + ", ".join(sorted(accepted))
            store.update_task(task_id, repair_plan=repair, repair_rounds=rounds, stage=repair["target"])
            store.event(task_id, "automatic_repair", failed_stage=stage, target_stage=repair["target"],
                        classification=repair["kind"], round=rounds)
            stage = repair["target"]
            continue
        stage += 1
        repair = None
        store.update_task(task_id, repair_plan=None)
    store.update_task(task_id, status="complete", completed_at=now())
    store.event(task_id, "task_complete", stage=last)


def main():
    store = Store(Path(sys.argv[1])); task_id = sys.argv[2]
    try:
        run(store, task_id)
    except Exception as exc:
        error = Credentials(store.root).redact(str(exc))[-16000:]
        if store.task(task_id)["status"] not in {"cancelled", "cancelling"}:
            store.update_task(task_id, status="failed", error=error)
            store.event(task_id, "task_failed", error=error, stage=store.task(task_id)["stage"])
        sys.exit(1)


if __name__ == "__main__":
    main()
