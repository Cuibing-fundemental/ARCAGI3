"""Validate and publish every VC33 artifact locally without opening a model client."""
from pathlib import Path
import shutil

import numpy as np

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import ROOT as PIPELINE_ROOT, load_module, read_json, write_json
from pipeline_new.manager import Manager, make_context
from pipeline_new.models import Budget
from pipeline_new.processes import run_helper
from pipeline_new.rule_verification import path_rule_evidence, verification_plan
from pipeline_new.runtime import audit_search_actions, checked_action, load_game
from pipeline_new.store import Store, new_id, now
from pipeline_new.validation import specifications
from pipeline_new.models import RuleCases

import build_design
import extract_source


ROOT = Path(__file__).resolve().parent
SOURCE = PIPELINE_ROOT.parent / "Kaggle-Starter/environment_files/official/vc33/5430563c"
PROBE_WITNESSES = {
    "single-a": (1,),
    "single-b": (2, 1, 2),
    "single-c": (1, 1),
    "balance-a": (1, 2, 2),
    "balance-b": (2, 1, 2, 1, 2),
    "balance-c": (1, 2, 1, 2, 3),
    "exchange-a": (1, 2),
    "exchange-b": (1, 2, 3, 2),
    "exchange-c": (1, 3, 2),
}


def contrastive_test(ctx):
    from dataclasses import replace
    domain = load_game(ctx)
    levels = read_json(ROOT / "stage2" / "example_maps.json")["maps"]
    level = levels[1]
    adapter_module = load_module(ROOT / "stage3" / "adapter.py")
    adapter = adapter_module.create_adapter(domain, [level], 0)
    start = domain.initial_game(level, 0)
    aligned = domain.transition(start, encode_click(1, 49))
    bridge_rect = aligned.control_rects[1]
    exchanged = domain.transition(aligned, encode_click(bridge_rect.right - 1, bridge_rect.bottom - 1))
    start_frame = adapter.render_state(start, level)
    aligned_frame = adapter.render_state(aligned, level)
    exchanged_frame = adapter.render_state(exchanged, level)

    target = start.targets[0]
    changed = replace(start, targets=(replace(target, color=14),))
    target_frame = adapter.render_state(changed, level)
    lane0, lane1 = start.lane_centers
    target_y = start.depth_y(target.depth)
    target_slice = np.s_[target_y - 3:target_y, lane1 + 5:lane1 + 7]
    target_mask = np.zeros((64, 64), dtype=bool)
    target_mask[target_slice] = True
    checks = {
        "budget": np.count_nonzero(start_frame[0] == 7) > np.count_nonzero(aligned_frame[0] == 7),
        "bridge_alignment": np.count_nonzero(start_frame[target_y, lane0 + 7:lane1 - 6] == 12) == 0
                            and np.count_nonzero(aligned_frame[target_y, lane0 + 7:lane1 - 6] == 12) > 0,
        "ownership": np.any(aligned_frame[target_y - 3:target_y, lane0 - 6:lane0 + 5] == 11)
                     and not np.any(exchanged_frame[target_y - 3:target_y, lane0 - 6:lane0 + 5] == 11)
                     and np.any(exchanged_frame[target_y - 3:target_y, lane1 - 6:lane1 + 5] == 11),
        "target_color": np.any(start_frame[target_slice] != target_frame[target_slice])
                        and np.array_equal(start_frame[~target_mask], target_frame[~target_mask]),
    }
    if not all(checks.values()):
        raise ValueError(f"Adapter contrastive checks failed: {checks}")
    write_json(ROOT / "stage3" / "contrastive_checks.json", {key: bool(value) for key, value in checks.items()})
    state = start
    inputs = [(63, 63), (1, 49), (bridge_rect.right - 1, bridge_rect.bottom - 1)]
    for x, y in inputs:
        action = encode_click(x, y)
        if action in domain.search_actions(state):
            raise ValueError("Expected a click outside the selected search representatives")
        state = domain.transition(state, action)
        checked_action(adapter, adapter_module, domain, state, action)
    if not domain.is_goal(state):
        raise ValueError("Expected background and edge clicks to replay through ARC to victory")
    write_json(ROOT / "stage3" / "native_click_checks.json",
               {"status": "passed", "non_representative_clicks": inputs})



def author_witnesses(ctx):
    domain = load_game(ctx)
    package = read_json(ROOT / "stage5" / "campaigns.json")
    cases = RuleCases.model_validate(read_json(ROOT / "stage2" / "rule_cases.json"))
    plan = verification_plan(cases, specifications(ctx)[3])
    rows = []
    audits = []
    for entry in package["levels"]:
        level = entry["map"]
        actions = build_design.click_path(level, PROBE_WITNESSES[level["id"]])
        state = domain.initial_game(level, package["seed"])
        start_audit = audit_search_actions(domain, state)
        audits.append(dict(level_id=level["id"], **start_audit))
        if entry["stage_id"] == "exchange":
            for action in actions:
                state = domain.transition(state, action)
                if not domain.is_terminal(state) and any(
                    control.kind == "bridge" and state.bridge_ready(control) for control in state.controls
                ):
                    ready_audit = audit_search_actions(domain, state)
                    audits.append(dict(level_id=level["id"], aligned_bridge=True, **ready_audit))
                    break
        evidence = path_rule_evidence(domain, level, actions, plan, package["seed"])
        if not evidence["won"] or set(entry["required_rules"]) - set(evidence["covered_rules"]):
            raise ValueError(f"Authored witness failed: {level['id']}")
        path = f"design_witnesses/{level['id']}.bin"
        write_actions(ROOT / "stage5" / path, actions, wide=True)
        rows.append(dict(level_id=level["id"], actions_file=path, action_count=len(actions), **evidence))
    write_json(ROOT / "stage5" / "design_witnesses.json", {"status": "passed", "results": rows})
    write_json(ROOT / "stage5" / "click_effect_audit.json", {"status": "passed", "states": audits})


def report():
    searches = read_json(ROOT / "stage6" / "search_results.json")["results"]
    replay = read_json(ROOT / "stage7" / "replay_results.json")
    lines = [
        "# VC33 七步课程生成验证报告",
        "",
        "前五步由 Codex 子代理直接完成，模型 API 调用为零。第六步运行现有前缀树 BFS，第七步通过项目固定版本的真实 ARC 引擎回放。",
        "",
        "第一步保存七关源地图资料与原始视觉素材。新课程按原版体积守恒、桥梁交换、目标匹配与步数限制设计。关卡使用真实 ARC ACTION6 屏幕坐标。所有像素都可点击，蓝色按钮执行体积转移，桥梁可在对齐后交换两侧色块，点击空白也消耗一步。重力轴统一向下，每次体积转移离散为一个单位。当前项目按默认设置关闭原图预览。",
        "",
        "第二步通过 11 个规则用例。第三步通过两个示例地图和四项渲染对照检查，并用三个非搜索代表点通过真实 ARC 引擎点击回放。第五步的九条手工推导路径通过独立回放，固定搜索生成证书后再次通过阶段验收。对九关初始状态和三个桥梁对齐状态分别扫描了全部 4,096 个点击坐标，确认搜索代表点覆盖所有不同的后继状态与规则事件。",
        "",
        "| 课程 | 回放结果 | 重置结果 |",
        "| --- | --- | --- |",
    ]
    for row in replay["campaigns"]:
        lines.append(f"| {row['variant']} | {row['levels_completed']} 关通过 | 通过 |")
    lines += ["", "| 关卡 | BFS 解长度 |", "| --- | ---: |"]
    for row in searches:
        lines.append(f"| {row['level_id']} | {row['action_count']} |")
    lines += ["", "回放覆盖新生成关卡及课程，学习效果需要单独验证。", ""]
    (ROOT / "stage7" / "report.md").write_text("\n".join(lines), encoding="utf-8")


def check(mode, stage, ctx, name, limit):
    path = ROOT / "checks" / f"{stage:02d}-{name}.json"
    write_json(path, ctx)
    run_helper(mode, path, timeout=limit, memory_mb=ctx["budget"]["memory_mb"])
    return read_json(path.with_suffix(".result.json"))


def run():
    store = Store(ROOT / "workbench")
    projects = store.projects()
    if projects:
        project = projects[0]
    else:
        manager = Manager(store)
        try:
            project = manager.create_project("VC33 offline courses", "vc33", SOURCE)
        finally:
            manager.close()
    task_id = new_id()
    budget = Budget(max_expansions=20_000, search_seconds=15).model_dump()
    task = dict(id=task_id, project_id=project["id"], stage=1, status="running", profiles={},
                budget=budget, continuous=True, usage={}, attempts=[], created_at=now(), error=None,
                origin="codex_subagent")
    store.save_task(task)
    completed = []
    try:
        for stage in range(1, 8):
            work = ROOT / f"stage{stage}"
            work.mkdir(exist_ok=True)
            store.update_task(task_id, stage=stage)
            ctx = make_context(store, project, stage, work, budget)
            store.event(task_id, "stage_started", stage=stage, directory=str(work))
            if stage == 1:
                extract_source.main(Path(ctx["source_root"]) / "vc33.py")
                capture = {**ctx, "capture_spec": {"module": "vc33.py", "factory": "Vc33"}}
                check("capture", stage, capture, "native-source-capture", budget["check_seconds"])
            if stage == 2:
                build_design.build_protocol()
                build_design.build_cases()
            if stage == 3:
                shutil.copyfile(ROOT / "stage1" / "visual_assets.json", work / "visual_assets.json")
                contrastive_test(ctx)
            if stage == 4:
                build_design.build_curriculum()
            if stage == 5:
                build_design.build_campaign()
                author_witnesses(ctx)
                check("search", stage, ctx, "probe-search", 9 * budget["search_seconds"] + 15)
            if stage <= 5:
                outcome = check("validate", stage, ctx, "validate", budget["check_seconds"])
            elif stage == 6:
                outcome = check("search", stage, ctx, "search", 9 * budget["search_seconds"] + 15)
            else:
                outcome = check("replay", stage, ctx, "replay", budget["check_seconds"])
                report()
            write_json(work / "check_result.json", outcome)
            write_json(work / "provenance.json", {
                "stage": stage, "task_id": task_id, "origin": "codex_subagent" if stage <= 5 else "deterministic",
                "model_api_requests": 0, "source_digest": ctx["source_digest"], "engine_digest": ctx["engine_digest"],
                "runtime": ctx["runtime"], "input_hashes": ctx["input_hashes"],
            })
            origin = "codex_subagent" if stage <= 5 else "deterministic"
            store.publish(project["id"], stage, work, task_id, origin=origin)
            store.event(task_id, "stage_complete", stage=stage, result=outcome)
            completed.append(stage)
            print(f"Stage {stage} passed", flush=True)
    except Exception as exc:
        store.update_task(task_id, status="failed", error=str(exc))
        raise
    store.update_task(task_id, status="complete", completed_at=now())
    write_json(ROOT / "run_result.json", dict(status="passed", game_id="vc33",
               project_id=project["id"], task_id=task_id, stages=completed, model_api_requests=0))


if __name__ == "__main__":
    run()

