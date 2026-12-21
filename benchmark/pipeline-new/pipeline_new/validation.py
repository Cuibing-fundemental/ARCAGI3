from __future__ import annotations

import ast
import copy
from pathlib import Path

from .common import canonical, digest, read_json
from .models import Campaigns, Curriculum, MapsFile, RuleFile
from .logical_maps import load_logical_maps, without_rule_labels


def artifact(ctx, stage, name):
    root = Path(ctx["work"] if stage == ctx["stage"] else ctx["inputs"][str(stage)])
    return root / name


def specifications(ctx):
    core = RuleFile.model_validate(read_json(artifact(ctx, 1, "core_rules.json")))
    extra = RuleFile.model_validate(read_json(artifact(ctx, 1, "additional_rules.json")))
    if core.kind != "core" or extra.kind != "additional" or not any(rule.scope == "logic" for rule in core.rules):
        raise ValueError("Core and additional rule files must have the correct kind; core rules cannot be empty")
    if {core.game_id, extra.game_id} != {ctx["game_id"]}:
        raise ValueError("Game identity mismatch")
    rules = {rule.id: rule for rule in core.rules + extra.rules}
    if len(rules) != len(core.rules) + len(extra.rules):
        raise ValueError("Rule IDs must be unique across both files")
    core_ids = {rule.id for rule in core.rules}
    if any(set(rule.dependencies) - core_ids for rule in core.rules):
        raise ValueError("Core rules cannot depend on additional rules")
    for rule in rules.values():
        if len(set(rule.dependencies)) != len(rule.dependencies) or set(rule.dependencies) - rules.keys() or rule.id in rule.dependencies:
            raise ValueError(f"Invalid dependencies for {rule.id}")
        if rule.scope == "logic" and any(rules[key].scope != "logic" for key in rule.dependencies):
            raise ValueError(f"Logic rule {rule.id} cannot depend on presentation rules")
    visiting, done = set(), set()
    def visit(rule_id):
        if rule_id in visiting:
            raise ValueError("Rule dependency cycle")
        if rule_id in done:
            return
        visiting.add(rule_id)
        for parent in rules[rule_id].dependencies:
            visit(parent)
        visiting.remove(rule_id); done.add(rule_id)
    for rule_id in rules:
        visit(rule_id)
    supported_rules(rules)
    if ctx["stage"] == 1:
        maps = MapsFile.model_validate(read_json(artifact(ctx, 1, "maps.json")))
        if maps.game_id != ctx["game_id"]:
            raise ValueError("Reference map game identity mismatch")
        if len({level.id for level in maps.maps}) != len(maps.maps):
            raise ValueError("Duplicate original map ID")
        for level in maps.maps:
            validate_map(level, rules, maps.entity_types)
    else:
        maps = load_logical_maps(artifact(ctx, 2, "game.py").parent, ctx["game_id"], rules)
        core = core.model_copy(update={"rules": [rule for rule in core.rules if rule.scope == "logic"]})
        extra = extra.model_copy(update={"rules": [rule for rule in extra.rules if rule.scope == "logic"]})
        rules = {key: rule for key, rule in rules.items() if rule.scope == "logic"}
    return core, extra, maps, rules


def validate_map(level, rules, entity_types):
    if len({entity.id for entity in level.entities}) != len(level.entities):
        raise ValueError(f"Duplicate entity ID in {level.id}")
    if set(level.rule_ids) - rules.keys():
        raise ValueError(f"Unknown rule reference in {level.id}")
    for entity in level.entities:
        if entity.type not in entity_types or set(entity.rule_ids) - rules.keys():
            raise ValueError(f"Unknown entity type or rule in {level.id}")
        x, y = entity.position
        if not 0 <= x < level.width or not 0 <= y < level.height:
            raise ValueError(f"Entity outside map: {level.id}/{entity.id}")


def supported_rules(rules):
    unresolved = [key for key, rule in rules.items() if rule.scope == "logic" and rule.status != "supported"]
    if unresolved:
        raise ValueError(f"Resolve logic rules in stage 1 before implementation: {unresolved}; "
                         "downstream stages cannot edit published upstream rules")


def check_domain_source(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    allowed = {"__future__", "dataclasses", "typing", "enum", "math", "copy", "collections",
               "hashlib", "json", "itertools", "random", "functools", "operator", "heapq", "numpy", "abc"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module == "pipeline_new.game_base" and not node.level:
                contract_names = {"GameBase", "TracedGameBase", "TransitionOutcome", "GameStatus", "StateBase", "Action", "LevelSpec", "JSONValue",
                                  "encode_click", "decode_click", "action_kind"}
                if any(alias.name not in contract_names for alias in node.names):
                    raise ValueError("Import only public game contract types and coordinate action helpers")
                continue
            roots = [alias.name.split(".")[0] for alias in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            if isinstance(node, ast.Import):
                roots = [alias.name.split(".")[0] for alias in node.names if alias.name != "pipeline_new.game_base"]
            if isinstance(node, ast.ImportFrom) and node.level:
                raise ValueError("Domain cannot import relative modules")
            if set(roots) - allowed:
                raise ValueError(f"Domain imports must be engine-independent: {roots}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "open", "__import__", "compile"}:
            raise ValueError("Domain must be a self-contained transition model")


def check_rule_label_independence(domain, level, seed=0):
    physical = without_rule_labels(level)
    original_state = domain.initial_game(copy.deepcopy(level), seed)
    physical_state = domain.initial_game(copy.deepcopy(physical), seed)
    if canonical(domain.serialize_state(original_state)) != canonical(domain.serialize_state(physical_state)):
        raise ValueError("Domain physics depends on declarative rule_ids labels. Parse physical logical map fields and "
                         "actual map conditions; rules stay active when annotation labels are absent.")
    if set(domain.exposed_rules(copy.deepcopy(level))) != set(domain.exposed_rules(physical)):
        raise ValueError("exposed_rules trusts declarative rule_ids labels. Determine exposure from physical logical "
                         "map fields and trigger conditions, not rule_ids annotations.")


def curriculum(ctx, core, extra):
    course = Curriculum.model_validate(read_json(artifact(ctx, 4, "curriculum.json")))
    required_count = ctx.get("budget", {}).get("teaching_stages", 0)
    if required_count and len(course.stages) != required_count:
        raise ValueError(f"Task requires exactly {required_count} teaching stages")
    if course.game_id != ctx["game_id"]:
        raise ValueError("Curriculum game identity mismatch")
    core_ids = {r.id for r in core.rules}
    target = {r.id for r in extra.rules if r.status == "supported" and r.reachable}
    seen_stages, introduced = set(), set()
    for stage in course.stages:
        new, review, available = set(stage.new_rules), set(stage.review_rules), set(stage.available_rules)
        if stage.id in seen_stages or set(stage.prerequisites) - seen_stages:
            raise ValueError("Curriculum has duplicate stages or forward prerequisites")
        if new - target or new & introduced or review - introduced:
            raise ValueError(f"Invalid new/review rules in {stage.id}: "
                             f"unknown_or_core_new={sorted(new - target)}, "
                             f"already_introduced_new={sorted(new & introduced)}, "
                             f"unintroduced_or_core_review={sorted(review - introduced)}. "
                             "Core logic rules belong in available_rules only; new/review lists are additional rules.")
        if available != core_ids | introduced | new:
            expected_available = core_ids | introduced | new
            raise ValueError(f"Rules must accumulate through map exposure: {stage.id}; "
                             f"missing={sorted(expected_available - available)}, "
                             f"extra={sorted(available - expected_available)}. "
                             "Include all core rules and all additional rules introduced up to this stage, "
                             "even when they are not review objectives.")
        for rule in extra.rules:
            if rule.id in new and set(rule.dependencies) - available:
                raise ValueError(f"Unsatisfied rule dependency: {rule.id}")
        introduced |= new; seen_stages.add(stage.id)
    if introduced != target:
        raise ValueError("The final teaching stage must include every supported reachable additional rule")
    return course


def campaigns(ctx, course, rules, maps, domain):
    package = Campaigns.model_validate(read_json(artifact(ctx, 5, "campaigns.json")))
    if package.game_id != ctx["game_id"]:
        raise ValueError("Campaign game identity mismatch")
    stage_map = {stage.id: stage for stage in course.stages}
    seen, identities, shapes = set(), set(), {}
    for entry in package.levels:
        level = copy.deepcopy(entry.map)
        maps.validate(level)
        if entry.stage_id not in stage_map:
            raise ValueError("Generated level references an unknown teaching stage")
        pair = (entry.stage_id, entry.variant)
        if pair in seen or level['id'] in identities:
            raise ValueError("Duplicate stage variant or level ID")
        seen.add(pair); identities.add(level['id'])
        stage = stage_map[entry.stage_id]
        required = set(stage.new_rules) | set(stage.review_rules)
        if set(entry.required_rules) != required:
            raise ValueError("Required rules must equal the teaching stage's new and review rules")
        check_rule_label_independence(domain, level, package.seed)
        errors = domain.validate_level(level)
        if errors:
            raise ValueError(f"Invalid generated map {level['id']}: {errors}")
        if domain.is_terminal(domain.initial_game(level, package.seed)):
            raise ValueError("Generated teaching maps must start in a nonterminal state")
        exposed = set(domain.exposed_rules(level))
        if exposed - set(stage.available_rules) or required - exposed:
            raise ValueError(f"Map exposes future rules or omits required rules: {level['id']}")
        declared_exposure = maps.exposed_rules(level)
        if declared_exposure != exposed:
            raise ValueError(f"Game exposure disagrees with map protocol: {level['id']}")
        if declared_exposure - set(stage.available_rules):
            raise ValueError(f"Future mechanism present according to map protocol: {level['id']}")
        key = digest(maps.structural_map(level))
        prior = shapes.setdefault(entry.stage_id, set())
        if key in prior:
            raise ValueError("A/B/C variants must have different non-decorative map structures")
        prior.add(key)
    expected = {(stage.id, variant) for stage in course.stages for variant in "ABC"}
    if seen != expected:
        raise ValueError("Every teaching stage must have exactly A, B, and C variants")
    return package
