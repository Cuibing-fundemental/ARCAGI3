"""Credential-free subprocess entrypoints for generated Python and engine work."""
from __future__ import annotations

import copy
import inspect
from pathlib import Path
import sys
import traceback

from .common import ROOT, canonical, confined, digest, file_hash, load_module, read_json, runtime_inventory, write_json
from .actions import ACTION_ENCODING, action_id, action_kind, decode_click, encode_click, encoding_for, read_actions, write_actions
from .game_base import GameBase, action_available, checked_actions, checked_search_actions, validate_game, TracedGameBase, transition_outcome
from .adapter_base import validate_adapter
from .models import RuleCases, RuleFile
from .processes import set_memory_limit
from .search import prefix_bfs
from .validation import (artifact, campaigns, check_domain_source, check_rule_label_independence, curriculum,
                         specifications, supported_rules)


def load_game(ctx):
    path = artifact(ctx, 2, "game.py")
    check_domain_source(path)
    try:
        module = load_module(path)
    except TypeError as exc:
        raise ValueError(f"Game contract violation: {exc}") from exc
    factory = getattr(module, "create_game", None)
    if not callable(factory):
        raise ValueError("game.py must export create_game()")
    try:
        if (inspect.signature(factory).parameters or inspect.iscoroutinefunction(factory)
                or inspect.isgeneratorfunction(factory) or inspect.isasyncgenfunction(factory)):
            raise TypeError("Unexpected factory parameters")
    except TypeError as exc:
        raise ValueError("Game factory must be create_game() with no arguments. "
                         "Use initial_game(level, seed), get_actions(state), transition(state, action), "
                         "exposed_rules(level), and triggered_rules(state, action, next_state); "
                         "do not bind a single map to the Domain instance.") from exc
    try:
        game = validate_game(factory())
        if ctx.get("require_search_actions") and type(game).search_actions is GameBase.search_actions:
            raise TypeError("New games must implement search_actions(self, state)")
        return game
    except TypeError as exc:
        raise ValueError(f"Game contract violation: {exc}") from exc


def state_difference(expected, observed, *, allow_subset=False):
    """Show the first differing field instead of two identical truncated prefixes."""
    import json
    def locate(left, right, path):
        if type(left) is not type(right):
            return f"{path}: expected {canonical(left)[:250]}, observed {canonical(right)[:250]}"
        if isinstance(left, dict):
            if allow_subset and not left and right:
                return f"{path}: expected an empty object, observed {canonical(right)[:250]}"
            if left.keys() - right.keys() or (not allow_subset and right.keys() - left.keys()):
                return f"{path}: missing keys {sorted(left.keys() - right.keys())}, extra keys {sorted(right.keys() - left.keys())}"
            for key in sorted(left):
                if result := locate(left[key], right[key], path + "." + key):
                    return result
        elif isinstance(left, list):
            if len(left) != len(right):
                return f"{path}: expected length {len(left)}, observed length {len(right)}"
            for index, (a, b) in enumerate(zip(left, right)):
                if result := locate(a, b, f"{path}[{index}]"):
                    return result
        elif left != right:
            return f"{path}: expected {canonical(left)[:250]}, observed {canonical(right)[:250]}"
        return None
    return locate(json.loads(expected), json.loads(observed), "$")


def audit_search_actions(domain, state):
    """Compare representative effects with all legal inputs on one diagnostic state."""
    original = domain.fingerprint(state)
    representatives = checked_search_actions(domain, state)
    def effect(action):
        outcome = transition_outcome(domain, state, action)
        return domain.fingerprint(outcome.state), outcome.events

    effects = {effect(action) for action in representatives}
    omitted = set()
    count = 0
    example = None
    for kind in checked_actions(domain, state):
        inputs = (kind,)
        if kind == 6 and domain.coordinate_clicks:
            inputs = (encode_click(x, y) for y in range(64) for x in range(64))
        for action in inputs:
            count += 1
            key = effect(action)
            if key not in effects:
                if example is None:
                    example = action
                omitted.add(key)
    if domain.fingerprint(state) != original:
        raise ValueError("Search candidate generation or transition mutated the sampled state")
    if omitted and domain.search_actions_complete:
        raise ValueError(f"search_actions_complete misses {len(omitted)} distinct successor/event effects "
                         f"on the sampled state; example action {example}")
    return {"inputs": count, "representatives": len(representatives), "distinct_effects": len(effects | omitted),
            "missing_effects": len(omitted)}


def validate_rule_game(ctx, domain, core, extra, maps):
    """Check explicit rule examples without loading or executing the original game."""
    if ctx.get("require_traced_game") and not isinstance(domain, TracedGameBase):
        raise ValueError("New games must inherit TracedGameBase and implement resolve_transition")
    package = RuleCases.model_validate(read_json(artifact(ctx, 2, "rule_cases.json")))
    levels = {level["id"]: copy.deepcopy(level) for level in maps.maps}
    rules = {rule.id: rule for rule in core.rules + extra.rules}
    from .rule_verification import verification_plan, validate_evidence
    plan = verification_plan(package, rules)
    results = []
    changed_any = won_any = False
    won_examples = set()
    case_ids = set()
    audit_states = []

    def rule_ids(value, label):
        if not isinstance(value, tuple) or any(not isinstance(item, str) for item in value):
            raise TypeError(f"{label} must return a tuple of rule IDs")
        if len(set(value)) != len(value) or set(value) - rules.keys():
            raise ValueError(f"{label} reports duplicate or unknown rules")
        return set(value)

    def initial(level, seed):
        maps.validate(level)
        check_rule_label_independence(domain, level, seed)
        domain.reset(copy.deepcopy(level), seed)
        before = canonical(level)
        session = domain.fingerprint(domain.get_state())
        state = domain.initial_game(level, seed)
        repeated = domain.initial_game(copy.deepcopy(level), seed)
        if canonical(level) != before:
            raise ValueError("initial_game must not mutate its input level")
        if domain.fingerprint(state) != domain.fingerprint(repeated):
            raise ValueError("initial_game must be deterministic")
        if domain.fingerprint(domain.get_state()) != session:
            raise ValueError("initial_game must not mutate the current session")
        checked_actions(domain, state)
        exposed = rule_ids(domain.exposed_rules(copy.deepcopy(level)), "exposed_rules")
        if exposed != maps.exposed_rules(level):
            raise ValueError("Game exposure disagrees with map protocol")
        return state, session

    for level in levels.values():
        sample, _ = initial(copy.deepcopy(level), 0)
        if ctx.get("require_search_actions") and not audit_states and not domain.is_terminal(sample):
            audit_states.append(sample)

    for case in package.cases:
        if case.id in case_ids:
            raise ValueError(f"Duplicate rule case ID: {case.id}")
        case_ids.add(case.id)
        if len(set(case.rule_ids)) != len(case.rule_ids) or set(case.rule_ids) - rules.keys():
            raise ValueError(f"Rule case references duplicate or unknown rules: {case.id}")
        if case.level is not None:
            level = copy.deepcopy(case.level)
        else:
            if case.map_id not in levels:
                raise ValueError(f"Rule case references an unknown map: {case.id}")
            level = copy.deepcopy(levels[case.map_id])
        actions = read_actions(confined(artifact(ctx, 2, "game.py").parent, case.actions_file, existing=True), case.action_count)
        state, session = initial(level, case.seed)
        exposed = maps.exposed_rules(level)
        observed_rules, changed = set(), False
        for index, expected in enumerate(case.expectations):
            if index:
                action = actions[index - 1]
                if not action_available(domain, state, action):
                    raise ValueError(f"Rule case uses an unavailable action: {case.id}, action {index}")
                before = canonical(domain.serialize_state(state))
                outcome = transition_outcome(domain, state, action)
                next_state = outcome.state
                repeated = transition_outcome(domain, copy.deepcopy(state), action)
                replay = repeated.state
                if repeated.events != outcome.events:
                    raise ValueError("Transition events are not deterministic")
                if canonical(domain.serialize_state(state)) != before:
                    raise ValueError("Game transition mutates its input")
                if domain.fingerprint(replay) != domain.fingerprint(next_state):
                    raise ValueError("Game transition is not deterministic")
                next_before = domain.fingerprint(next_state)
                actual_rules = rule_ids(outcome.events, "triggered_rules")
                if actual_rules - exposed:
                    raise ValueError(f"Rule case triggers mechanisms absent from its map: {case.id}, action {index}; "
                                     f"unexposed rules {sorted(actual_rules - exposed)}. "
                                     "Report the actual physical cause, not every possible blocker or modifier.")
                if canonical(domain.serialize_state(state)) != before or domain.fingerprint(next_state) != next_before:
                    raise ValueError("triggered_rules must not mutate its input states")
                observed_rules.update(actual_rules)
                changed |= canonical(domain.serialize_state(next_state)) != before
                state = next_state
                if (ctx.get("require_search_actions") and len(audit_states) == 1 and not domain.is_terminal(state)
                        and domain.fingerprint(state) != domain.fingerprint(audit_states[0])):
                    audit_states.append(copy.deepcopy(state))
            else:
                actual_rules = set()
            available = checked_actions(domain, state)
            if expected.available_actions is not None and set(available) != set(expected.available_actions):
                raise ValueError(f"Available action mismatch: {case.id}, state {index}; "
                                 f"expected {expected.available_actions}, observed {available}")
            if domain.fingerprint(domain.get_state()) != session:
                raise ValueError("Pure game hooks must not mutate the current session")
            actual = canonical(domain.serialize_state(state))
            wanted = canonical(expected.state)
            difference = state_difference(wanted, actual, allow_subset=True)
            if difference:
                raise ValueError(f"Rule expectation mismatch: {case.id}, state {index}; " + difference)
            if domain.get_status(state).value != expected.status:
                raise ValueError(f"Rule status mismatch: {case.id}, state {index}")
            if len(set(expected.triggered_rules)) != len(expected.triggered_rules) or set(expected.triggered_rules) - rules.keys():
                raise ValueError(f"Expectation references duplicate or unknown rules: {case.id}, state {index}")
            if actual_rules != set(expected.triggered_rules):
                raise ValueError(f"Rule trigger mismatch: {case.id}, state {index}; "
                                 f"expected {sorted(expected.triggered_rules)}, observed {sorted(actual_rules)}")
            won_any |= domain.is_goal(state)
        for rule_id in case.rule_ids:
            if case.kind == "trigger" and rule_id not in observed_rules:
                raise ValueError(f"Trigger case did not trigger its declared rule: {case.id}/{rule_id}")
            if case.kind == "non_trigger" and rule_id in observed_rules:
                raise ValueError(f"Non-trigger case triggered its declared rule: {case.id}/{rule_id}")
        if case.kind == "interaction" and len(set(case.rule_ids) & observed_rules) < 2:
            raise ValueError(f"Interaction case must exercise at least two declared rules: {case.id}")
        changed_any |= changed
        if case.map_id is not None and changed and domain.is_goal(state):
            won_examples.add(case.map_id)
        results.append({"id": case.id, "action_count": len(actions), "triggered_rules": sorted(observed_rules),
                        "state_changed": changed, "status": "passed"})
    evidence = validate_evidence(package, plan, results)
    if not changed_any or not won_any:
        raise ValueError("Rule cases must demonstrate a state-changing transition and a winning path")
    if not won_examples:
        raise ValueError("Rule cases must demonstrate a winning path on an example map")
    return {"scope": "rule_game_consistency", "status": "passed", "source_equivalence_checked": False,
            "tested_logic_rules": sorted(evidence), "rule_evidence": evidence,
            "verification_plan_independently_proven": False,
            "state_change_observed": changed_any, "winning_path_observed": won_any,
            "assumptions": package.assumptions, "cases": results,
            "search_action_audits": [audit_search_actions(domain, sample) for sample in audit_states]}


def load_adapter(ctx):
    try:
        module = load_module(artifact(ctx, 3, "adapter.py"), "adapter")
        factory = getattr(module, "create_adapter", None)
        if not callable(factory):
            raise TypeError("adapter.py must export create_adapter(game, levels, seed)")
        signature = inspect.signature(factory)
        if tuple(signature.parameters) != ("game", "levels", "seed"):
            raise TypeError("Adapter factory must have signature create_adapter(game, levels, seed)")
        signature.bind(None, [], 0)
        if (inspect.iscoroutinefunction(factory) or inspect.isgeneratorfunction(factory)
                or inspect.isasyncgenfunction(factory)):
            raise TypeError("Adapter factory must return a value synchronously")
        return module
    except TypeError as exc:
        raise ValueError(f"Adapter contract violation: {exc}") from exc


def checked_game(adapter, domain, levels, seed):
    from arcengine import ARCBaseGame
    try:
        game = validate_adapter(adapter.create_adapter(domain, copy.deepcopy(levels), seed))
    except TypeError as exc:
        raise ValueError(f"Adapter contract violation: {exc}") from exc
    if not isinstance(game, ARCBaseGame) or type(game).perform_action is not ARCBaseGame.perform_action:
        raise ValueError("Adapter must use the actual ARCBaseGame.perform_action method")
    if type(game.game_model) is not type(domain) or game.level_specs != levels or game.game_seed != seed:
        raise ValueError("Adapter must use the supplied game, levels, and seed")
    initial = domain.initial_game(copy.deepcopy(levels[0]), seed)
    if canonical(game.snapshot()) != canonical(domain.serialize_state(initial)):
        raise ValueError("Adapter initial state differs from the independent game")
    if canonical(game.snapshot()) != canonical(domain.serialize_state(game.get_state())):
        raise ValueError("Adapter snapshot does not represent its internal Domain state")
    return game


def engine_view(game, adapter, domain, frame=None):
    pixels = frame.frame[-1] if frame and frame.frame else game.camera.render(game.current_level.get_sprites()).tolist()
    if hasattr(pixels, "tolist"):
        pixels = pixels.tolist()
    if len(pixels) != 64 or any(len(row) != 64 for row in pixels) or any(type(p) is not int or not 0 <= p <= 15 for row in pixels for p in row):
        raise ValueError("Engine frame must be a 64x64 palette image")
    pending = bool(getattr(game, "pending_advance", False)) and not game.is_last_level()
    return {"pixels": pixels, "state": game.snapshot(), "engine_state": game._state.value,
            "level_index": game.level_index, "completed": game._score,
            "next_level_pending": pending,
            "actions": list(game.get_actions()), "coordinate_clicks": domain.coordinate_clicks}


def checked_action(game, adapter, domain, expected, action):
    action_id(action)
    original_transition = game.game_model.transition
    calls = 0
    def counted(state, current_action):
        nonlocal calls
        calls += 1
        return original_transition(state, current_action)
    game.game_model.transition = counted
    try:
        encoded = game.to_arc_action(action)
        if domain.coordinate_clicks and action_kind(action) == 6:
            x, y = decode_click(action)
            if encoded.id.value != 6 or encoded.data != {"x": x, "y": y}:
                raise ValueError("ARC coordinate action must preserve the original x and y")
        if game.from_arc_action(encoded) != action:
            raise ValueError("ARC action mapping differs from the requested game action")
        frame = game.perform_action(encoded, raw=True)
    finally:
        del game.game_model.transition
    if calls != 1 or len(frame.frame) != 1 or not game.is_action_complete():
        raise ValueError("ARC adapter must perform exactly one Domain transition and emit one completed final frame")
    if canonical(game.snapshot()) != canonical(domain.serialize_state(expected)):
        raise ValueError("ARC adapter state differs from independently replayed Domain state")
    if canonical(game.snapshot()) != canonical(domain.serialize_state(game.get_state())):
        raise ValueError("ARC snapshot disagrees with the internal state")
    if domain.is_goal(expected):
        if game.is_last_level() and game._state.value != "WIN":
            raise ValueError("Final Domain goal must produce engine WIN")
    elif domain.is_terminal(expected) and game._state.value != "GAME_OVER":
        raise ValueError("Domain loss must produce engine GAME_OVER")
    view = engine_view(game, adapter, domain, frame)
    view["arc_input"] = {"id": encoded.id.value, "data": dict(encoded.data)}
    return view


def check_adapter(ctx, domain, maps):
    from arcengine import ActionInput, GameAction
    from .visual_assets import check_bundled_assets, reference_maps
    check_bundled_assets(ctx)
    adapter = load_adapter(ctx)
    visual_result = {"original_pixel_parity_checked": False}
    if ctx.get("require_course_visual"):
        from .course_visual import check_probe
        visual_result = check_probe(ctx, domain, adapter)
    if ctx.get("reference_preview"):
        frames = []
        reference_rows = reference_maps(ctx, domain, maps)
        for row in reference_rows:
            game = checked_game(adapter, domain, [row["map"]], 0)
            view = engine_view(game, adapter, domain)
            frames.append({"source_id": row["source_id"], "map_id": row["map"]["id"], "pixels": view["pixels"]})
        write_json(Path(ctx["work"]) / "reference_frames.json", {"game_id": ctx["game_id"], "frames": frames})
        from .reference_contract import check_frames
        visual_result = check_frames(ctx, domain, adapter, reference_rows, frames)
    for level in maps.maps:
        wire = copy.deepcopy(level)
        game = checked_game(adapter, domain, [wire], 0)
        state = domain.initial_game(wire, 0)
        engine_view(game, adapter, domain)
        for action in checked_search_actions(domain, state):
            game = checked_game(adapter, domain, [wire], 0)
            expected = domain.transition(state, action)
            checked_action(game, adapter, domain, expected, action)
            reset = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
            if canonical(game.snapshot()) != canonical(domain.serialize_state(state)) or game._score != int(domain.is_goal(state)):
                raise ValueError("ARC reset did not restore the initial state and progress")
    presentation = [rule.id for name in ("core_rules.json", "additional_rules.json")
                    for rule in RuleFile.model_validate(read_json(artifact(ctx, 1, name))).rules
                    if rule.scope == "presentation"]
    return {"status": "passed", "scope": "domain_arc_adapter_smoke", "maps": len(maps.maps),
            "presentation_rules": presentation, **visual_result}


def validate(ctx):
    core, extra, maps, rules = specifications(ctx)
    stage = ctx["stage"]
    if stage == 1:
        reference_result = {}
        from .reference_contract import enabled, validate_capture
        if enabled(ctx):
            reference_result = validate_capture(ctx, maps)
        if ctx.get("require_course_visual"):
            from .course_visual import capture_probe
            reference_result["course_visual_probe"] = capture_probe(ctx)
        if ctx.get("require_visual_assets"):
            from .visual_assets import validate_assets
            validate_assets(Path(ctx["work"]) / "visual_assets.json", ctx["game_id"], {row.id for row in maps.maps},
                            allow_legacy=ctx.get("legacy_asset_palette", False))
        return {"status": "passed", "rules": len(rules), "maps": len(maps.maps), **reference_result,
                "unresolved_rules": [],
                "presentation_rules": [key for key, rule in rules.items() if rule.scope == "presentation"],
                "deferred_presentation_rules": [key for key, rule in rules.items()
                    if rule.scope == "presentation" and rule.status != "supported"]}
    supported_rules(rules)
    domain = load_game(ctx)
    if stage == 2:
        result = validate_rule_game(ctx, domain, core, extra, maps)
        if ctx.get("require_course_visual"):
            probe_map = read_json(Path(ctx["work"]) / "visual_probe_map.json")
            maps.validate(probe_map)
            errors = domain.validate_level(probe_map)
            if errors:
                raise ValueError(f"Invalid course visual probe map: {errors}")
        if ctx.get("reference_preview"):
            from .visual_assets import reference_maps
            result["reference_maps"] = len(reference_maps(ctx, domain, maps))
        return result
    if stage == 3:
        return check_adapter(ctx, domain, maps)
    course = curriculum(ctx, core, extra)
    if stage == 4:
        return {"status": "passed", "teaching_stages": len(course.stages)}
    package = campaigns(ctx, course, rules, maps, domain)
    frozen = ctx.get("frozen_levels", {})
    current = {entry.map["id"]: digest(entry.model_dump(mode="json")) for entry in package.levels}
    if any(current.get(key) != value for key, value in frozen.items()):
        raise ValueError("Automatic map repair changed an already accepted map")
    from .witnesses import verify_witnesses
    verify_witnesses(ctx, domain, package)
    return {"status": "passed", "levels": len(package.levels), "witnesses_verified": True}


def search_all(ctx):
    core, extra, maps, rules = specifications(ctx)
    domain = load_game(ctx)
    course = curriculum(ctx, core, extra)
    package = campaigns(ctx, course, rules, maps, domain)
    from .rule_verification import verification_plan, path_rule_evidence
    plan = verification_plan(RuleCases.model_validate(read_json(artifact(ctx, 2, "rule_cases.json"))), rules)
    rows = []
    for entry in package.levels:
        level = copy.deepcopy(entry.map)
        result = prefix_bfs(domain, level, seed=package.seed,
                            max_expansions=ctx["budget"]["max_expansions"], max_seconds=ctx["budget"]["search_seconds"],
                            progress=lambda data: print(canonical({"level_id": level["id"], **data}), flush=True))
        result["required_rules"] = sorted(entry.required_rules)
        if result["status"] == "candidate":
            evidence = path_rule_evidence(domain, level, result["actions"], plan, package.seed)
            result.update({key: value for key, value in evidence.items() if key != "won"})
            missing = set(entry.required_rules) - set(result["covered_rules"])
            if missing:
                result.update(status="rejected", reason="teaching_objective_bypassed", missing_rules=sorted(missing))
        path_actions = result.pop("actions")
        wide = domain.coordinate_clicks or ctx.get("require_search_actions", False)
        path_ref = None
        if result["status"] in {"candidate", "rejected"}:
            path_ref = f"paths/{len(rows) + 1:04d}.bin"
            write_actions(Path(ctx["work"]) / path_ref, path_actions, wide=wide)
        result.update(actions_file=path_ref, action_count=len(path_actions), action_encoding=encoding_for(path_actions, wide=wide))
        row = {"level_id": level["id"], "stage_id": entry.stage_id, "variant": entry.variant, **result}
        rows.append(row)
        write_json(Path(ctx["work"]) / "search_results.json", {"schema_version": "pipeline-new/search/v1", "results": rows})
        print(canonical({"level_id": level["id"], "status": result["status"], "reason": result["reason"],
                         "expanded_nodes": result["expanded_nodes"], "elapsed_seconds": result["elapsed_seconds"],
                         "max_expansions": ctx["budget"]["max_expansions"], "max_seconds": ctx["budget"]["search_seconds"]}), flush=True)
    failed = [row for row in rows if row["status"] != "candidate"]
    if failed:
        details = "; ".join(f"{row['level_id']}: {row['reason']}"
                            + (f" missing={row['missing_rules']}" if row.get("missing_rules") else "")
                            for row in failed)
        raise ValueError(f"{len(failed)}/{len(rows)} generated levels lack a valid model path covering "
                         f"their teaching objectives: {details}. Inspect search_results.json and its paths. "
                         "Queue exhaustion without complete_finite_model is not a proof of real-game unsolvability.")
    if ctx["stage"] == 5:
        from .witnesses import verify_witnesses
        verify_witnesses(ctx, domain, package, issue=True)
    return {"status": "passed", "scope": "model_paths_only", "levels": len(rows)}


def replay_all(ctx):
    from arcengine import ActionInput, GameAction
    core, extra, maps, rules = specifications(ctx)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    course = curriculum(ctx, core, extra)
    package = campaigns(ctx, course, rules, maps, domain).model_dump(mode="json")
    course = course.model_dump(mode="json")
    searches = {row["level_id"]: row for row in read_json(artifact(ctx, 6, "search_results.json"))["results"]}
    results, campaigns_result = [], []
    frame_root = Path(ctx["work"]) / "frames"
    frame_root.mkdir(exist_ok=True)
    for variant in "ABC":
        entries = [next(entry for entry in package["levels"] if entry["variant"] == variant and entry["stage_id"] == stage["id"])
                   for stage in course["stages"]]
        levels = [entry["map"] for entry in entries]
        campaign_game = checked_game(adapter, domain, levels, package["seed"])
        for level_index, level in enumerate(levels):
            search = searches[level["id"]]
            if search["status"] != "candidate":
                raise ValueError("Cannot replay an unsolved or rejected level")
            action_bytes = read_actions(confined(Path(ctx["inputs"]["6"]), search["actions_file"], existing=True), search["action_count"])
            game = checked_game(adapter, domain, [level], package["seed"])
            expected = domain.initial_game(level, package["seed"])
            frames = [engine_view(game, adapter, domain)]
            for action in action_bytes:
                expected = domain.transition(expected, action)
                frames.append(checked_action(game, adapter, domain, expected, action))
            if not domain.is_goal(expected) or game._state.value != "WIN":
                raise ValueError("Single-level engine replay did not win")
            # A continuous campaign is a separate fresh execution, never state injection.
            expected = domain.initial_game(level, package["seed"])
            campaign_frames = []
            if not action_bytes and level_index:
                raise ValueError("Zero-action intermediate levels are not supported in continuous courses")
            for action in action_bytes:
                expected = domain.transition(expected, action)
                view = checked_action(campaign_game, adapter, domain, expected, action)
                if campaign_game.level_index != level_index:
                    raise ValueError("Continuous engine campaign has an incorrect level index")
                campaign_frames.append(view)
            key = f"{variant}-{level_index + 1}"
            write_json(frame_root / (key + ".json"), {"level_id": level["id"], "frames": frames, "campaign_frames": campaign_frames})
            results.append({"level_id": level["id"], "variant": variant, "status": "solved",
                            "actions_file": search["actions_file"], "actions_stage": 6, "action_count": len(action_bytes),
                            "action_encoding": search.get("action_encoding", ACTION_ENCODING), "frames": "frames/" + key + ".json"})
        if campaign_game._state.value != "WIN" or campaign_game._score != len(levels):
            raise ValueError("Continuous campaign did not reach WIN with every level completed")
        campaign_game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        initial = domain.initial_game(levels[0], package["seed"])
        if canonical(campaign_game.snapshot()) != canonical(domain.serialize_state(initial)) or campaign_game.level_index != 0 or campaign_game._score != 0:
            raise ValueError("Campaign RESET did not restore level one and zero score")
        campaigns_result.append({"variant": variant, "status": "passed", "levels_completed": len(levels), "reset": "passed"})
        write_json(Path(ctx["work"]) / "replay_results.json", {"schema_version": "pipeline-new/replay/v1", "status": "passed" if variant == "C" else "partial",
                   "scope": "domain_arc_integration", "levels": results, "campaigns": campaigns_result})
    return {"status": "passed", "levels": len(results), "campaigns": 3}


def play(ctx):
    from arcengine import ActionInput, GameAction
    core, extra, maps, rules = specifications(ctx)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    course = curriculum(ctx, core, extra)
    package = campaigns(ctx, course, rules, maps, domain).model_dump(mode="json")
    course = course.model_dump(mode="json")
    levels = [next(entry["map"] for entry in package["levels"] if entry["variant"] == ctx["variant"] and entry["stage_id"] == stage["id"])
              for stage in course["stages"]]
    game = checked_game(adapter, domain, levels, package["seed"])
    action_bytes = read_actions(Path(ctx["actions_file"]), ctx["action_count"])
    for action in action_bytes:
        frame = game.perform_action(game.to_arc_action(action), raw=True)
        if len(frame.frame) > 1:
            raise ValueError("Animations are not supported")
    if domain.coordinate_clicks and game.pending_advance and not game.is_last_level():
        # Interactive inputs address the next board immediately. Render the board that will receive the click.
        game.set_level(game.level_index + 1)
    return engine_view(game, adapter, domain)


def main():
    mode, filename, memory = sys.argv[1:]
    handle = set_memory_limit(int(memory))
    ctx = read_json(Path(filename))
    if ctx.get("runtime") and runtime_inventory() != ctx["runtime"]:
        raise ValueError("Python worker runtime does not match the bound runtime")
    if ctx["stage"] == 1:
        for row in ctx.get("source_manifest", []):
            if file_hash(Path(ctx["source_root"]) / row["path"]) != row["sha256"]:
                raise ValueError("Source snapshot changed before Python execution")
    for number, inventory in ctx.get("input_hashes", {}).items():
        for name, expected in inventory.items():
            if file_hash(Path(ctx["inputs"][number]) / name) != expected:
                raise ValueError("Published stage input changed before Python execution")
    if ctx.get("engine_digest"):
        engine = ROOT / "vendor" / "arcengine"
        actual = digest({path.relative_to(engine).as_posix(): file_hash(path) for path in engine.rglob("*.py")})
        if actual != ctx["engine_digest"]:
            raise ValueError("Bound engine source changed before Python execution")
    from .reference_contract import capture_tool
    methods = {"validate": validate, "search": search_all, "replay": replay_all, "play": play, "script": run_script,
               "capture": lambda value: capture_tool(value, **value["capture_spec"])}
    result = methods[mode](ctx)
    write_json(Path(filename).with_suffix(".result.json"), result)
    print(canonical(result), flush=True)


def run_script(ctx):
    import ast
    import os
    import runpy
    path = confined(Path(ctx["work"]), ctx["script"], existing=True)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    blocked = {"subprocess", "socket", "httpx", "requests", "urllib"}
    if ctx["stage"] == 2:
        blocked.add("arcengine")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name.split('.')[0] in blocked for alias in node.names):
            raise ValueError("Extraction/probe scripts cannot import shell or network clients")
        if isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in blocked:
            raise ValueError("Extraction/probe scripts cannot import shell or network clients")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"system", "popen", "spawn", "execv", "execve"}:
            raise ValueError("Shell execution is not available in extraction/probe scripts")
    os.chdir(ctx["work"])
    os.environ["WORK_ROOT"] = ctx["work"]
    script_context = dict(ctx)
    script_globals = {"WORK_ROOT": Path(ctx["work"]), "PIPELINE_CONTEXT": script_context}
    if ctx["stage"] >= 2:
        import shutil
        rules_view = Path(ctx["work"]).parent / "rule_inputs"
        rules_view.mkdir(exist_ok=True)
        from .visual_assets import stage1_files
        for name in stage1_files(ctx):
            shutil.copyfile(Path(ctx["inputs"]["1"]) / name, rules_view / name)
        script_context["inputs"] = {**ctx["inputs"], "1": str(rules_view)}
        script_context["input_hashes"] = {**ctx.get("input_hashes", {}), "1": {
            name: file_hash(rules_view / name) for name in stage1_files(ctx)}}
    if ctx["stage"] >= 2:
        os.environ.pop("SOURCE_ROOT", None)
        script_context.pop("source_root", None)
        script_context.pop("source_manifest", None)
        notice = "Original source is available only in stage 1. Allowed stage1 artifacts: " + ", ".join(sorted(stage1_files(ctx))) + ". "
    else:
        os.environ["SOURCE_ROOT"] = ctx["source_root"]
        script_globals["SOURCE_ROOT"] = Path(ctx["source_root"])
        notice = "SOURCE_ROOT is a Path global and environment variable. "
    print("Script context: " + notice + "WORK_ROOT is a Path global and environment variable; "
          "read upstream files using Path(PIPELINE_CONTEXT['inputs'][stage_number]). "
          "Input directories: " + canonical(script_context["inputs"]), flush=True)
    runpy.run_path(str(path), run_name="__main__", init_globals=script_globals)
    result = {"status": "passed", "script": ctx["script"]}
    from .agent import REQUIRED_FILES
    if ctx["stage"] in REQUIRED_FILES and all((Path(ctx["work"]) / name).is_file() for name in REQUIRED_FILES[ctx["stage"]]):
        try:
            validate(ctx)
            result["stage_check_feedback"] = {"status": "passed", "note": "Call check explicitly before finish"}
        except Exception as exc:
            result["stage_check_feedback"] = {"status": "failed", "error": str(exc)[-4000:]}
        print("Fixed stage check feedback: " + canonical(result["stage_check_feedback"]), flush=True)
    return result


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

