"""Generate and verify the TR87 visual course locally."""
from pathlib import Path
import shutil

from pipeline_new.actions import write_actions
from pipeline_new.common import ROOT, file_hash, load_module, read_json, write_json
from pipeline_new.reference_contract import compare_frame
from pipeline_new.runtime import checked_action, checked_game, engine_view, load_adapter, load_game, validate
from pipeline_new.search import prefix_bfs, rule_coverage
from pipeline_new.validation import specifications
from pipeline_new.visual_assets import PALETTE


PILOT = Path(__file__).resolve().parent
OFFICIAL = ROOT.parent / "Kaggle-Starter/environment_files/official/tr87/cd924810/tr87.py"
OLD = ROOT.parent / "Kaggle-Starter/environment_files/custom/tr87/custom"
RULES = {
    "budget": ("Every direction keystroke costs a move.", "A final correct edit can win on the budget boundary."),
    "choose_edit": ("Left and right select the previous or next unit in the cyclic editable row.", "The cursor wraps between the first and last editable unit."),
    "cycle_symbol": ("Up or down cycles the selected symbol or the entire selected rule side through seven values.", "Symbol colors and alphabet identity are invariant during cycling."),
    "complete_translation": ("Consume the source using the first rule that matches the next input prefix.", "The first matching rule is binding and excess target suffix symbols are allowed."),
    "chain_alphabets": ("Convert each intermediate B symbol with the second table to obtain a final C sequence.", "A missing intermediate rule prevents that first-stage mapping from applying."),
}


def context(stage):
    ctx = {"stage": stage, "game_id": "tr87", "work": str(PILOT / f"stage{stage}"),
           "inputs": {str(i): str(PILOT / f"stage{i}") for i in range(1, stage)},
           "require_course_visual": True, "require_search_actions": True,
           "require_traced_game": True, "require_visual_assets": True}
    if stage == 1:
        ctx["source_root"] = str(OFFICIAL.parent)
    return ctx


def write_stage1():
    root = PILOT / "stage1"
    source = load_module(OFFICIAL)
    old_art = load_module(OLD / "glyphs.py").GLYPHS
    art = {}
    for name in old_art:
        native = source.sprites[f"nxkictbbvzt{name}"].pixels.tolist()
        if native != old_art[name]:
            raise ValueError(f"Normalized legacy symbol {name} differs from the official motif")
        art[name] = native
    for role, native_name in {"panel": "background", "arrow": "iqrduxrukrk",
                              **{f"cursor{i}": f"qvtymdcqear{i}" for i in range(1, 4)}}.items():
        art[role] = source.sprites[native_name].pixels.tolist()
    package = {role: {"description": f"Native role {role}", "roles": [role],
                      "usage": "Render from the symbol value and the board layout.", "pixels": pixels}
               for role, pixels in art.items()}
    write_json(root / "visual_assets.json", {
        "schema_version": "pipeline-new/visual-assets/v1", "game_id": "tr87", "palette": PALETTE,
        "summary": "Reusable source glyphs, budget colors, and translation-sheet treatments.",
        "assets": package, "bindings": [{"role": role, "asset_ids": [role], "usage": "Native glyph artwork."}
                                        for role in package],
    })
    maps = []
    for index, layout in enumerate(source.levels, 1):
        glyphs = layout.get_sprites_by_tag("nxkictbbvzt")
        maps.append({"id": f"official-{index}", "width": 64, "height": 64,
                     "initial": {"edit_rule_sides": bool(layout.get_data("alter_rules"))},
                     "goals": [{"kind": "translation"}], "rule_ids": [],
                     "entities": [{"id": f"glyph-{i}", "type": "glyph", "position": [g.x, g.y],
                                   "properties": {"symbol": g.name[-2:]}} for i, g in enumerate(glyphs)]})
    write_json(root / "maps.json", {"schema_version": "pipeline-new/maps/v1", "game_id": "tr87",
                                   "maps": maps, "entity_types": {"glyph": {}}, "assets": {}})
    for kind, keys in (("core", tuple(RULES)[:-1]), ("additional", ("chain_alphabets",))):
        rows = []
        for index, key in enumerate(keys):
            description, boundary = RULES[key]
            rows.append(dict(id=key, description=description, condition=description, state_changes=[description],
                             execution_order=index, boundary_cases=[boundary], status="supported", reachable=True,
                             scope="logic"))
        write_json(root / f"{kind}_rules.json", {"schema_version": "pipeline-new/rules/v1",
                   "game_id": "tr87", "kind": kind, "rules": rows})
    write_json(root / "visual_probe.json", {"module": OFFICIAL.name, "factory": "Tr87",
               "action": {"id": 2, "data": {}}, "region": [15, 52, 20, 57],
               "purpose": "Cycle the selected output glyph and observe the changed pattern in its existing pink tile."})
    shutil.copyfile(OLD / "LICENSE", root / "LICENSE")
    result = validate(context(1))
    write_json(root / "check_result.json", {**result, "source_sha256": file_hash(OFFICIAL)})


def glyph_slot(sprite):
    return [sprite["x"], sprite["y"], sprite["rotation"]]


def value(sprite):
    return int(sprite["name"][-1]) - 1


def visual_fixture():
    reference = read_json(PILOT / "stage1/visual_probe_layout.json")
    scene = reference["instances"]
    panel = next(sprite for sprite in scene if sprite["name"] == "background")
    glyphs = [sprite for sprite in scene if "nxkictbbvzt" in sprite["tags"]]
    data_rows = sorted({g["y"] for g in glyphs if g["y"] > panel["y"]})
    source, output = [[g for g in sorted(glyphs, key=lambda g: g["x"]) if g["y"] == y]
                      for y in data_rows]
    pairs = []
    arrows = sorted((g for g in scene if g["name"] == "iqrduxrukrk"), key=lambda g: (g["y"], g["x"]))
    for arrow in arrows:
        x, y = arrow["x"], arrow["y"] - 2
        left = [g for g in glyphs if g["y"] == y and g["x"] == x - 2]
        right = [g for g in glyphs if g["y"] == y and g["x"] == x + len(arrow["pixels"][0]) - 3]
        if len(left) != 1 or len(right) != 1:
            raise ValueError("Unexpected first-board rule geometry")
        pairs.append((left, right))
    backdrop = [("panel", panel), *(("arrow", arrow) for arrow in arrows)]
    return {"id": "private-visual-fixture", "puzzle": {
                "rules": [[[value(g) for g in row] for row in pair] for pair in pairs],
                "source": [value(g) for g in source], "target": [value(g) for g in output],
                "budget": 128, "mode": "target", "split": 0,
            }, "layout": {
                "source": [glyph_slot(g) for g in source], "target": [glyph_slot(g) for g in output],
                "rules": [[[glyph_slot(g) for g in row] for row in pair] for pair in pairs],
                "decoration": [[asset, g["x"], g["y"], g["layer"], g["rotation"], g["scale"]]
                               for asset, g in backdrop],
                "cursor": {"style": "brace", "offsets": [[0, -4, 0], [0, 7, 180]]},
                "round_up": True,
            }}


def sheet(identifier, rules, source, target, *, chain=0, mode="target", decoration=False):
    def positions(length, x, y):
        return [[x + 7 * index, y, 0] for index in range(length)]

    rows = []
    artwork = [["panel", 0, 38, -2, 0, 32]] if decoration else []
    for index, (left, right) in enumerate(rules):
        y = (3 + index * 9 if chain else 4 + index * 11)
        rows.append([positions(len(left), 4, y), positions(len(right), 33, y)])
        if decoration:
            artwork.append(["arrow", 20, y + 2, -2, 0, 1])
    return {"id": identifier, "puzzle": {"rules": rules, "source": source, "target": target,
                "mode": mode, "split": chain, "budget": 128},
            "layout": {"rules": rows, "source": positions(len(source), 4, 44),
                       "target": positions(len(target), 4, 54), "decoration": artwork,
                       "cursor": {"style": "line", "offsets": [[-1, -3, 0], [-1, 7, 0]]},
                       "round_up": False}}


def stage2():
    root = PILOT / "stage2"
    write_json(root / "visual_probe_map.json", visual_fixture())
    tiny = sheet("single-cycle", [[[0], [1]]], [0], [0])
    pair = sheet("choose-second", [[[0], [0]], [[1], [1]]], [0, 1], [0, 0])
    chain = sheet("single-chain", [[[0], [1]], [[1], [1]]], [0], [0], chain=1)
    write_json(root / "example_maps.json", {"schema_version": "pipeline-new/example-maps/v1",
                                           "game_id": "tr87", "maps": [tiny, pair, chain]})
    def integer(low, high):
        return {"type": "integer", "minimum": low, "maximum": high}
    def array(items, low, high):
        return {"type": "array", "items": items, "minItems": low, "maxItems": high}
    def fields(*items):
        return {"type": "array", "prefixItems": list(items), "items": False, "minItems": len(items)}
    def record(**properties):
        return {"type": "object", "properties": properties, "required": list(properties),
                "additionalProperties": False}
    sequence = array(integer(0, 6), 1, 8)
    angle = {"enum": [0, 90, 180, 270]}
    slot = fields(integer(0, 59), integer(0, 58), angle)
    slots = array(slot, 1, 8)
    motif = fields({"enum": ["panel", "arrow"]}, integer(0, 63), integer(0, 63), integer(-2, 2),
                   angle, integer(1, 32))
    schema = record(id={"type": "string", "minLength": 1}, puzzle=record(
        rules=array(fields(sequence, sequence), 1, 12), source=sequence, target=sequence,
        mode={"enum": ["rules", "target"]}, split=integer(0, 11), budget=integer(1, 256)),
        layout=record(rules=array(fields(slots, slots), 1, 12), source=slots, target=slots,
                      decoration=array(motif, 0, 13), round_up={"type": "boolean"},
                      cursor=record(style={"enum": ["brace", "line"]},
                                    offsets=array(fields(integer(-8, 8), integer(-8, 8), angle), 2, 2))))
    bindings = {key: {"description": description, "exposure_schema": {}}
                for key, (description, _) in RULES.items()}
    bindings["chain_alphabets"]["exposure_schema"] = {"properties": {
        "puzzle": {"properties": {"split": {"minimum": 1}}}}}
    write_json(root / "map_protocol.json", {"schema_version": "pipeline-new/map-protocol/v1", "game_id": "tr87",
               "description": "Ordered rewrite rules and a data-driven glyph/layout sheet.",
               "map_schema": schema, "rule_bindings": bindings, "variant_fields": ["/puzzle"], "unordered_fields": []})
    cases = []
    def expect(state, events=(), status="running"):
        return {"state": state, "triggered_rules": list(events), "status": status}
    def case(identifier, board, actions, trace, rules):
        filename = f"paths/{identifier}.bin"
        write_actions(root / filename, actions)
        cases.append({"id": identifier, "description": identifier.replace("-", " ") + ".",
                      "kind": "trigger", "map_id": board["id"], "rule_ids": rules,
                      "actions_file": filename, "action_count": len(actions), "expectations": trace})
    begin = expect({"selected": 0, "remaining": 128})
    case("cycle-wins", tiny, [2], [begin, expect({"values": [1], "remaining": 127},
         ("budget", "cycle_symbol", "complete_translation"), "won")],
         ["budget", "cycle_symbol", "complete_translation"])
    case("choose-next", pair, [4, 2], [begin, expect({"selected": 1}, ("budget", "choose_edit")),
         expect({"values": [0, 1]}, ("budget", "cycle_symbol", "complete_translation"), "won")], ["choose_edit"])
    case("chain-wins", chain, [2], [begin, expect({"values": [1]}, ("budget", "cycle_symbol",
         "chain_alphabets", "complete_translation"), "won")], ["chain_alphabets"])
    write_json(root / "rule_cases.json", {"schema_version": "pipeline-new/rule-cases/v2", "cases": cases,
               "verification": {key: {"mode": "transition", "rationale": desc}
                                for key, (desc, _) in RULES.items()}, "assumptions": []})
    write_json(root / "check_result.json", validate(context(2)))


def stage3():
    source = PILOT / "stage1/visual_assets.json"
    destination = PILOT / "stage3/visual_assets.json"
    shutil.copyfile(source, destination)
    result = validate(context(3))
    write_json(PILOT / "stage3/check_result.json", result)
    print("Native TR87 full-frame visual check passed.", result["region_changed_pixels"],
          "changed pixels.", flush=True)


def course_levels():
    original = load_module(OLD / "tr87_rules.py").LEVELS[0]
    rules = [[list(left), list(right)] for left, right in original["rules"]]
    first = sheet("legacy-level-1", rules, list(original["source"]), list(original["target"]),
                  mode=original["mode"])
    second = sheet("variable-length", [[[0, 1], [3]], [[2], [4, 6]], [[3], [3]]],
                   [0, 1, 2, 3], [0, 0, 0, 0], decoration=True)
    third = sheet("relay-alphabet", [[[0], [0, 1]], [[2], [1, 0]], [[0], [3]], [[1], [4]]],
                  [0, 2], [0, 0, 0, 5], chain=2, decoration=True)
    return [first, second, third]


def legacy_check(actions, frames):
    import sys

    from arcengine import ActionInput, GameAction

    sys.path.insert(0, str(OLD))
    try:
        model = load_module(OLD / "tr87.py")
    finally:
        sys.path.remove(str(OLD))
    game = model.Tr87()
    begin = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    compare_frame(frames[0]["pixels"], begin.frame[-1].tolist(), "legacy reset")
    for index, action in enumerate(actions, 1):
        result = game.perform_action(ActionInput(id=GameAction.from_id(action)), raw=True)
        if index < len(actions):
            compare_frame(frames[index]["pixels"], result.frame[-1].tolist(), f"legacy step {index}")
            if game._score != 0:
                raise ValueError("Legacy board won before the saved minimal path ended")
        elif game._score != 1:
            raise ValueError("Legacy first board did not advance on the new course's final edit")
    historical = read_json(OLD / "bfs_results.json")[0]
    if historical["level"] != 1 or historical["optimal_steps"] != len(actions):
        raise ValueError("Prior BFS evidence does not match the selected original board")
    write_json(PILOT / "stage7/legacy_parity.json", {
        "status": "passed", "old_entry": "tr87-custom", "old_level": 1,
        "matched_start_and_nonfinal_frames": len(actions), "same_final_edit_advances": True,
        "old_rules_sha256": file_hash(OLD / "tr87_rules.py"),
        "old_result_sha256": file_hash(OLD / "bfs_results.json"), "old_record": historical,
    })


def verify_course():
    from arcengine import ActionInput, GameAction

    ctx = context(7)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    _, _, maps, _ = specifications(ctx)
    levels = course_levels()
    summaries, replays = [], []
    for i, level in enumerate(levels):
        maps.validate(level)
        if errors := domain.validate_level(level):
            raise ValueError(errors)
        result = prefix_bfs(domain, level, max_expansions=500_000, max_seconds=180)
        if result["status"] != "candidate":
            raise ValueError({**result, "level_id": level["id"]})
        actions = result.pop("actions")
        folder = PILOT / "stage6"
        filename = f"{level['id']}.bin"
        write_actions(folder / filename, actions)
        events = rule_coverage(domain, level, actions)
        if i == 2 and "chain_alphabets" not in events:
            raise ValueError("The third lesson must exercise both alphabets")
        summaries.append({"id": level["id"], **result, "action_count": len(actions), "actions_file": filename,
                          "covered_rules": events})
        game = checked_game(adapter, domain, [level], 0)
        state = domain.initial_game(level, 0)
        game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        frames = [engine_view(game, adapter, domain)]
        for action in actions:
            state = domain.transition(state, action)
            frames.append(checked_action(game, adapter, domain, state, action))
        if frames[-1]["engine_state"] != "WIN" or not domain.is_goal(state):
            raise ValueError("A teaching level did not win in the fixed ARC engine")
        reset = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        compare_frame(reset.frame[-1].tolist(), frames[0]["pixels"], level["id"] + " reset")
        if i == 0:
            legacy_check(actions, frames)
        replays.append({"id": level["id"], "frames": frames, "action_count": len(actions),
                        "terminal_state": "WIN", "reset": "passed"})
        print(level["id"], len(actions), result["expanded_nodes"], flush=True)
    lengths = [row["action_count"] for row in summaries]
    if not 0 < lengths[0] < lengths[1] < lengths[2]:
        raise ValueError(f"Course depths must strictly increase: {lengths}")
    write_json(PILOT / "stage5/course.json", {"title": "TR87 · Translation Workshop", "levels": levels})
    write_json(PILOT / "stage6/search_results.json", {"status": "passed", "levels": summaries})
    write_json(PILOT / "stage7/replay_results.json", {"status": "passed", "levels": replays})


if __name__ == "__main__":
    import sys

    write_stage1()
    stage2()
    stage3()
    if "--reference-only" not in sys.argv:
        verify_course()
