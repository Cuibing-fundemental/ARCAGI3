"""Publish and verify a Codex-authored curriculum using the current local pipeline."""
from collections import deque
from pathlib import Path
import shutil

from pipeline_new.actions import encode_click
from pipeline_new.common import ROOT, read_json, write_json
from pipeline_new.manager import Manager, make_context
from pipeline_new.models import Budget
from pipeline_new.processes import run_helper
from pipeline_new.runtime import load_game
from pipeline_new.store import Store, new_id, now

from source_analysis import main as extract_source

HERE = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/cd82/fb555c5d"


def run_check(operation, ctx, path, timeout):
    write_json(path, ctx)
    run_helper(operation, path, timeout=timeout, memory_mb=2048)
    return read_json(path.with_suffix(".result.json"))


def reachable_without_fine(game, level, seed):
    initial = game.initial_game(level, seed)
    queue = deque([initial])
    seen = {(initial.panel, initial.station, initial.ink)}
    while queue:
        state = queue.popleft()
        if game.is_goal(state):
            return True
        box = state.detail_box()
        omitted = None
        if box is not None:
            left, top, width, height = box
            omitted = encode_click(left + width // 2, top + height // 2)
        for action in game.search_actions(state):
            if action == omitted:
                continue
            after = game.transition(state, action)
            key = (after.panel, after.station, after.ink)
            if key not in seen:
                seen.add(key)
                queue.append(after)
    return False


def audit_teaching_necessity(ctx):
    work = Path(ctx["work"])
    package = read_json(work / "campaigns.json")
    game = load_game(ctx)
    rows = []
    for entry in package["levels"]:
        required = entry["required_rules"]
        if not required:
            continue
        level = entry["map"]
        if reachable_without_fine(game, level, package["seed"]):
            raise ValueError(f"Tool omission still allows a win for {level['id']}")
        unreachable_ignored_targets = sorted(
            cell for cell, target in enumerate(level["target"])
            if cell not in level.get("match_cells", range(len(level["target"])))
            and target != level["initial"][cell] and target not in level["palette"]
        )
        if "masked_goal" in required and not unreachable_ignored_targets:
            raise ValueError(f"An inspection bypass is possible for {level['id']}")
        rows.append({"level_id": level["id"], "win_without_fine_tool": False,
                     "ignored_cells_with_unattainable_target": unreachable_ignored_targets})
    write_json(work / "teaching_necessity.json", {"levels": rows})


def write_report(work, rule_result):
    replay = read_json(work / "replay_results.json")
    lines = [
        "# CD82 七步关卡生成验证报告", "",
        "前五步由 Codex 子代理直接分析、设计并写入文件，模型 API 请求为 0。第六步运行当前流水线的前缀树 BFS，第七步通过固定 ARC 引擎动作接口执行。", "",
        "## 来源与生成范围", "",
        "- 来源分析核对公开版本 cd82-fb555c5d 的六关，提取调色板、目标尺寸、被比较目标像素的颜色计数、局部工具开关与动作基准。未进行原版地图布局和素材的逐像素复刻。",
        "- 生成关卡使用原创 4×4 面板、目标图案和图标。沿用选色、按方向覆盖半区或三角区、局部印章、动作预算耗尽时先判负的机制。局部印章写入一个可见标记位置。",
        "- A/B/C 各含三关。前两关先练习压印和局部修正，最终关把两条对角线排除在比较范围，以稳定可见的标记引入该条件。公开原版六关均应用该规则。",
        "- 生成版以动作 1 至 4 沿工位环移动，动作 5 压印整块模板。动作 6 通过真实画布坐标点击色板或局部印章。", "",
        "## 验证结果", "",
        f"- {len(rule_result['cases'])} 个规则用例通过，覆盖 {len(rule_result['tested_logic_rules'])} 条逻辑规则。",
        f"- {len(replay['levels'])} 张原创教学地图通过寻路、单关真实引擎回放和逐步状态核对。",
        "- 所有局部印章教学关在移除局部操作后均无法求解。三张带掩码关卡的被忽略位置含有无法调出的参考颜色。",
        "- A、B、C 三条课程均在连续回放中达到引擎 WIN，并通过重置检查。", "",
        "验证覆盖生成游戏和交互适配。没有执行原版引擎逐步等价、原图像素比对或教学收益实验。", "",
    ]
    (work / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    store = Store(HERE / "workbench")
    manager = Manager(store)
    try:
        project = manager.create_project("CD82 click-enabled signal panels", "cd82", SOURCE, reference_preview=False)
        task_id = new_id()
        budget = Budget(teaching_stages=3, search_seconds=12).model_dump()
        task = {"id": task_id, "project_id": project["id"], "stage": 1, "status": "running",
                "attempts": [], "budget": budget, "created_at": now(), "origin": "codex_subagent",
                "profiles": {}, "usage": {}}
        store.save_task(task)
        diagnostics = HERE / "checks" / task_id
        diagnostics.mkdir(parents=True)
        checks = {}
        try:
            for stage in range(1, 8):
                work = HERE / f"stage{stage}"
                work.mkdir(exist_ok=True)
                stage_dir = diagnostics / f"stage{stage}"
                stage_dir.mkdir()
                ctx = make_context(store, project, stage, work, budget)
                task["attempts"].append({"stage": stage, "directory": str(stage_dir), "started_at": now()})
                store.update_task(task_id, stage=stage, attempts=task["attempts"])
                store.event(task_id, "stage_started", stage=stage, directory=str(work))
                if stage == 1:
                    extract_source(Path(ctx["source_root"]), work)
                elif stage == 3:
                    shutil.copyfile(Path(ctx["inputs"]["1"]) / "visual_assets.json", work / "visual_assets.json")
                elif stage == 5:
                    probe_ctx = {**ctx, "budget": {**ctx["budget"], "search_seconds": 5, "max_expansions": 10000}}
                    run_check("search", probe_ctx, stage_dir / "probe.json", 60)
                    audit_teaching_necessity(ctx)
                operation = {6: "search", 7: "replay"}.get(stage, "validate")
                checks[str(stage)] = run_check(operation, ctx, stage_dir / "context.json", 120)
                if stage == 7:
                    write_report(work, checks["2"])
                origin = "codex_subagent" if stage <= 5 else "deterministic"
                write_json(work / "check_result.json", checks[str(stage)])
                inputs = store.heads(project["id"])
                write_json(work / "provenance.json",
                           {"stage": stage, "origin": origin, "task_id": task_id,
                            "model_api_requests": 0, "source_digest": ctx["source_digest"],
                            "engine_digest": ctx["engine_digest"], "runtime": ctx["runtime"], "input_heads": inputs})
                store.publish(project["id"], stage, work, task_id, origin=origin)
                store.event(task_id, "stage_complete", stage=stage, result=checks[str(stage)])
                print(f"Stage {stage} passed", flush=True)
        except Exception as error:
            store.update_task(task_id, status="failed", error=str(error), updated_at=now())
            raise
        store.update_task(task_id, status="complete", updated_at=now())
        write_json(HERE / "run_summary.json", {"status": "passed", "contract_version": project["contract_version"], "project_id": project["id"],
                   "task_id": task_id, "model_api_requests": 0, "checks": checks})
    finally:
        manager.close()


if __name__ == "__main__":
    main()
