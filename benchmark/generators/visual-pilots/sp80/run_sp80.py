"""Author, check, search and replay the local SP80 mini-course."""
from pathlib import Path
import shutil

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import ROOT, file_hash, load_module, read_json, write_json
from pipeline_new.reference_contract import compare_frame
from pipeline_new.runtime import (audit_search_actions, checked_action, checked_game, engine_view,
                                  load_adapter, load_game, validate)
from pipeline_new.search import prefix_bfs, rule_coverage
from pipeline_new.validation import specifications
from pipeline_new.visual_assets import PALETTE


PILOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/sp80/589a99af/sp80.py"
MOTIFS = {"cup": "repwkzbkhxl", "source": "sowlljgtjvn", "droplet": "liolfvkveqg"}
RULES = {
    "select_baffle": ("Click inside a movable piece to select it.", "A missed click does not change selection."),
    "move_baffle": ("Move the selected piece one grid cell with a direction key.", "Walls and cup clearance block movement."),
    "spend_move": ("Spend one unit of the action budget.", "Blocked moves and click misses also spend one unit."),
    "release_spill": ("Release all source droplets and resolve the flow to rest.", "A baffle splits a flow around its sides."),
    "collect_all": ("A centered flow fills a cup, and every cup must fill without spilling.", "An edge contact is not a centered arrival."),
    "recover_attempt": ("A spill at the drain or a missed cup returns to setup.", "Baffle placement persists after a failed test."),
    "end_attempts": ("A release when the retry budget is spent ends the puzzle.", "A failed release with no moves also ends the puzzle."),
    "rotate_view": ("Direction keys and coordinate clicks follow the rotated screen.", "The flow still follows the gravity of its unrotated board."),
}


def part(kind, x, y, width, height, rotation=0):
    return dict(kind=kind, x=x, y=y, width=width, height=height, rotation=rotation)


def board(identifier, *, baffles, sources, cups, turns=0, size=16, moves=20, retakes=4):
    emitters = [part("source", x, 0, 1, 1) for x in sources]
    droplets = [part("droplet", x, 1, 1, 1) for x in sources]
    collectors = [part("cup", x - 1, y, 3, 2) for x, y in cups]
    pieces = [part("frame", -1, -1, size + 2, size + 2), *droplets,
              *baffles, *collectors, *emitters, part("drain", 0, size - 1, size, 1)]
    return dict(id=identifier, size=size, moves=moves, retakes=retakes, turns=turns, parts=pieces)


def context(stage):
    work = PILOT / f"stage{stage}"
    ctx = dict(stage=stage, game_id="sp80", work=str(work),
               inputs={str(n): str(PILOT / f"stage{n}") for n in range(1, stage)},
               require_course_visual=True, require_traced_game=True, require_visual_assets=True,
               require_search_actions=True)
    if stage == 1:
        ctx["source_root"] = str(SOURCE.parent)
    return ctx


def write_stage1():
    root = PILOT / "stage1"
    module = load_module(SOURCE)
    role = {"plzwjbfyfli": "baffle", "liolfvkveqg": "droplet", "repwkzbkhxl": "cup",
            "sowlljgtjvn": "source", "tuvkdkhdokr": "bend", "waoewejnqzc": "drain"}
    maps = []
    for i, level in enumerate(module.levels, 1):
        width, height = level.grid_size
        entities = []
        for j, sprite in enumerate(level.get_sprites(), 1):
            if 0 <= sprite.x < width and 0 <= sprite.y < height:
                kind = next((role[tag] for tag in sprite.tags if tag in role), "scenery")
                entities.append(dict(id=f"{kind}-{j}", type=kind, position=[sprite.x, sprite.y],
                                     properties=dict(width=sprite.width, height=sprite.height,
                                                     rotation=sprite.rotation, sprite=sprite.name)))
        maps.append(dict(id=f"official-{i}", width=width, height=height, entities=entities,
                         goals=[dict(type="fill_cups", avoid="drains")], initial={},
                         rule_ids=[*tuple(RULES)[:-1], *(["rotate_view"] if level.get_data("dojfslwbg") else [])],
                         data={"turns": level.get_data("dojfslwbg") // 90,
                               "moves": level.get_data("steps")}))
    write_json(root / "maps.json", dict(schema_version="pipeline-new/maps/v1", game_id="sp80",
               maps=maps, entity_types={key: {} for key in (*role.values(), "scenery")}, assets={}))
    for kind, ids in (("core", tuple(RULES)[:-1]), ("additional", ("rotate_view",))):
        rows = []
        for number, identifier in enumerate(ids):
            description, boundary = RULES[identifier]
            rows.append(dict(id=identifier, description=description, condition=description,
                             state_changes=[description], execution_order=number, dependencies=[],
                             boundary_cases=[boundary], status="supported", scope="logic", reachable=True))
        write_json(root / f"{kind}_rules.json", dict(schema_version="pipeline-new/rules/v1",
                   game_id="sp80", kind=kind, rules=rows))
    assets = {}
    for semantic, source in MOTIFS.items():
        sprite = module.sprites[source]
        assets[semantic] = dict(description=f"Native {semantic} motif", roles=[semantic],
                                usage=RULES["release_spill"][0], pixels=sprite.pixels.tolist(),
                                applicable_maps=[], metadata={"native_name": source})
    write_json(root / "visual_assets.json", dict(schema_version="pipeline-new/visual-assets/v1",
               game_id="sp80", summary="Live flow, outlets, and cup geometry use ARC native colors.",
               palette=PALETTE, assets=assets,
               bindings=[dict(role=role, asset_ids=[role], usage="Placed from its live semantic part.")
                         for role in assets], notes=["MIT source revision 589a99af."]))
    write_json(root / "visual_probe.json", dict(module=SOURCE.name, factory="Sp80",
               action={"id": 4, "data": {}}, region=[12, 16, 36, 20],
               purpose="Slide the active blue baffle right by one grid cell beneath the water outlet."))
    license_text = SOURCE.read_text(encoding="utf-8").split("\n\n", 1)[0]
    (root / "SOURCE_LICENSE.txt").write_text(license_text + "\n", encoding="utf-8")
    result = validate(context(1))
    write_json(root / "check_result.json", {**result, "source_sha256": file_hash(SOURCE)})


def fixture():
    layout = read_json(PILOT / "stage1/visual_probe_layout.json")
    roles = {"repwkzbkhxl": "cup", "sowlljgtjvn": "source", "waoewejnqzc": "drain",
             "liolfvkveqg": "droplet", "bodekplurlf16": "frame", "plzwjbfyfli-5": "bar"}
    parts = [part(roles[sprite["name"]], sprite["x"], sprite["y"],
                  len(sprite["pixels"][0]), len(sprite["pixels"]), sprite["rotation"] // 90)
             for sprite in layout["instances"]]
    return dict(id="native-diagnostic", size=layout["grid_size"][0],
                moves=layout["parameters"]["steps"], retakes=4,
                turns=layout["parameters"]["dojfslwbg"] // 90, parts=parts)


def integer(low, high):
    return dict(type="integer", minimum=low, maximum=high)


def record(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def write_stage2():
    root = PILOT / "stage2"
    visual_map = fixture()
    write_json(root / "visual_probe_map.json", visual_map)
    parts = record(kind={"enum": ["frame", "bar", "outlet_bar", "bend_left", "bend_right",
                                  "drain", "source", "droplet", "cup"]},
                   x=integer(-1, 31), y=integer(-1, 31), width=integer(1, 34),
                   height=integer(1, 34), rotation=integer(0, 3))
    schema = record(id=dict(type="string", minLength=1), size=integer(9, 32), turns=integer(0, 3),
                    moves=integer(1, 200), retakes=integer(0, 4),
                    parts=dict(type="array", items=parts, minItems=6, maxItems=24))
    rule_bindings = {rule: dict(description=description, exposure_schema={})
                     for rule, (description, _) in RULES.items()}
    rule_bindings["rotate_view"]["exposure_schema"] = {"properties": {"turns": {"minimum": 1}}}
    write_json(root / "map_protocol.json", dict(schema_version="pipeline-new/map-protocol/v1", game_id="sp80",
               description="Movable baffles, emitters, collector cups and hazardous drains on an axis-rotated grid.",
               map_schema=schema, rule_bindings=rule_bindings, variant_fields=["/parts", "/turns"], unordered_fields=[]))

    controls = dict(baffles=[part("bar", 3, 6, 3, 1)], sources=[7], cups=[(5, 11), (9, 11)])
    exercise = board("exercise-flow", **controls)
    short_budget = board("no-rehearsal", **controls, retakes=0)
    rotated = board("rotate-exercise", **controls, turns=1)
    examples = [exercise, short_budget, rotated]
    write_json(root / "example_maps.json", dict(schema_version="pipeline-new/example-maps/v1",
               game_id="sp80", maps=examples))

    cases = []
    def before(**fields):
        return dict(state=fields, status="running", triggered_rules=[])

    def after(events, status="running", **state):
        return dict(state=state, status=status, triggered_rules=["spend_move", *events])

    def case(identifier, description, kind, level, actions, expectations, *rules):
        file_name = f"paths/{identifier}.bin"
        write_actions(root / file_name, actions)
        cases.append(dict(id=identifier, description=description, map_id=level["id"], kind=kind,
                          rule_ids=list(rules), actions_file=file_name, action_count=len(actions),
                          expectations=expectations))

    case("split-and-catch", "Center a three-cell baffle to send both flanks into separate cups.", "interaction",
         exercise, [4, 4, 4, 5], [before(positions=[[3, 6]], remaining=20),
         after(["move_baffle"], positions=[[4, 6]], remaining=19),
         after(["move_baffle"], positions=[[5, 6]], remaining=18),
         after(["move_baffle"], positions=[[6, 6]], remaining=17),
         after(["release_spill", "collect_all"], "won", remaining=16, failed=0, filled=[3, 4])],
         "move_baffle", "spend_move", "release_spill", "collect_all")
    case("spill-and-recover", "A spill across the drain consumes an attempt and restores edit mode.", "trigger",
         exercise, [5], [before(failed=0), after(["release_spill", "recover_attempt"], failed=1, remaining=19)],
         "recover_attempt")
    case("spent-attempts", "No test releases remain.", "trigger", short_budget, [5],
         [before(failed=0), after(["release_spill", "end_attempts"], "lost", remaining=19)], "end_attempts")
    case("rotated-up", "Screen up is one cell right in an unrotated coordinate grid.", "trigger",
         rotated, [1], [before(positions=[[3, 6]]), after(["rotate_view", "move_baffle"], positions=[[4, 6]])],
         "rotate_view")
    case("click-baffle", "Click directly on the body of the baffle.", "trigger", exercise, [encode_click(13, 25)],
         [before(selected=0), after(["select_baffle"], selected=0, remaining=19)], "select_baffle")
    case("click-miss", "An empty click leaves selection unchanged.", "non_trigger", exercise, [encode_click(2, 2)],
         [before(selected=0), after([], selected=0, remaining=19)], "select_baffle")
    write_json(root / "rule_cases.json", dict(schema_version="pipeline-new/rule-cases/v2", cases=cases,
               assumptions=["Release resolution records the settled state and preserves the visible game roles."],
               verification={rule: dict(mode="transition", rationale=description)
                             for rule, (description, _) in RULES.items()}))
    write_json(root / "check_result.json", validate(context(2)))


def verify_reference():
    write_stage1()
    write_stage2()
    shutil.copyfile(PILOT / "stage1/visual_assets.json", PILOT / "stage3/visual_assets.json")
    result = validate(context(3))
    write_json(PILOT / "stage3/check_result.json", result)
    print("Native SP80 full-frame visual check passed.", result["region_changed_pixels"], "changed pixels.",
          flush=True)


def verify_native_recovery():
    from arcengine import ActionInput, GameAction

    ctx = context(7)
    domain = load_game(ctx)
    adapter = load_adapter(ctx)
    reference = read_json(PILOT / "stage2/visual_probe_map.json")
    official = load_module(SOURCE).Sp80()
    generated = checked_game(adapter, domain, [reference], 0)
    records = []
    sequences = (
        (("left", 3, {}),),
        (("up", 1, {}),),
        (("down", 2, {}),),
        (("select", 6, {"x": 13, "y": 17}),),
        (("failed_release", 5, {}),),
    )
    for sequence in sequences:
        for arc in (official, generated):
            arc.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        for description, kind, data in sequence:
            action = ActionInput(id=GameAction.from_id(kind), data=data)
            source_frame = official.perform_action(action, raw=True)
            observed = generated.perform_action(action, raw=True)
            compare_frame(observed.frame[-1].tolist(), source_frame.frame[-1].tolist(), description)
            records.append({"action": {"id": kind, "data": data}, "description": description,
                            "differing_pixels": 0, "source_engine_frames": len(source_frame.frame),
                            "generated_engine_frames": len(observed.frame)})
    write_json(PILOT / "stage3/alternate_actions.json", {"status": "passed", "probes": records})


def make_course():
    from course_design import make_levels

    from arcengine import ActionInput, GameAction

    ctx = context(7)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    _, _, maps, _ = specifications(ctx)
    levels = make_levels()
    search_rows, replay_rows = [], []
    for level in levels:
        maps.validate(level)
        if errors := domain.validate_level(level):
            raise ValueError(errors)
        result = prefix_bfs(domain, level, max_expansions=250_000, max_seconds=120)
        if result["status"] != "candidate":
            raise ValueError(result)
        path = result.pop("actions")
        target = PILOT / "stage6" / f"{level['id']}.bin"
        write_actions(target, path)
        coverage = rule_coverage(domain, level, path)
        if not {"release_spill", "move_baffle", "collect_all"} <= set(coverage):
            raise ValueError(f"The solution bypasses the core mechanics of {level['id']}")
        search_rows.append({"id": level["id"], **result, "action_count": len(path), "actions_file": target.name,
                            "path_sha256": file_hash(target), "covered_rules": coverage})
        game = checked_game(adapter, domain, [level], 0)
        state = domain.initial_game(level, 0)
        frames = [engine_view(game, adapter, domain)]
        audits = [audit_search_actions(domain, state)]
        for action in path:
            state = domain.transition(state, action)
            frames.append(checked_action(game, adapter, domain, state, action))
            if not domain.is_terminal(state):
                audits.append(audit_search_actions(domain, state))
        if frames[-1]["engine_state"] != "WIN" or not domain.is_goal(state):
            raise ValueError(f"Engine replay failed on {level['id']}")
        reset = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        compare_frame(reset.frame[-1].tolist(), frames[0]["pixels"], level["id"] + " reset")
        replay_rows.append({"id": level["id"], "frames": frames, "terminal_state": "WIN",
                            "action_count": len(path), "reset": "passed", "audits": audits})
        print(level["id"], len(path), coverage, flush=True)
    lengths = [row["action_count"] for row in search_rows]
    if any(a >= b for a, b in zip(lengths, lengths[1:])):
        raise ValueError(f"Expected increasing shortest solutions, observed {lengths}")
    write_json(PILOT / "stage5/course.json", {"title": "SP80 · Splitstream Workshop", "levels": levels})
    write_json(PILOT / "stage6/search_results.json", {"status": "passed", "levels": search_rows})
    write_json(PILOT / "stage7/replay_results.json", {"status": "passed", "levels": replay_rows})


if __name__ == "__main__":
    import sys
    verify_reference()
    verify_native_recovery()
    if "--reference-only" not in sys.argv:
        make_course()
