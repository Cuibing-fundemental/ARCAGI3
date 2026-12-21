"""Capture the official reference and run independent pilot verification offline."""
import argparse
import os
from pathlib import Path
import runpy
import shutil

import numpy as np

from pipeline_new.actions import WIDE_ACTION_ENCODING, encode_click, write_actions
from pipeline_new.common import ROOT, file_hash, load_module, read_json, write_json
from pipeline_new.reference_contract import compare_frame
from pipeline_new.runtime import checked_action, checked_game, engine_view, validate
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications

from author_contract import author_schema_and_cases, author_source_scope

PILOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter" / "environment_files" / "official" / "r11l" / "495a7899"


def sprite_center(item):
    return [item["x"] + len(item["pixels"][0]) // 2, item["y"] + len(item["pixels"]) // 2]


def context(stage):
    return {
        "stage": stage, "game_id": "r11l", "work": str(PILOT / f"stage{stage}"),
        "source_root": str(SOURCE) if stage == 1 else None,
        "inputs": {str(number): str(PILOT / f"stage{number}") for number in range(1, stage)},
        "require_course_visual": True, "require_search_actions": True,
        "require_reference_contract": True, "require_visual_assets": True,
        "require_traced_game": True, "reference_preview": False,
    }


def capture():
    path = PILOT / "stage1"
    variables = {"SOURCE_ROOT": str(SOURCE), "WORK_ROOT": str(path)}
    previous = {key: os.environ.get(key) for key in variables}
    os.environ.update(variables)
    try:
        runpy.run_path(str(path / "extract_source.py"), run_name="__main__")
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key)
            else:
                os.environ[key] = value
    author_source_scope()
    info = validate(context(1))
    write_json(path / "check_result.json", {**info, "source_sha256": file_hash(SOURCE / "r11l.py")})
    capture_alternate(path)


def capture_alternate(path):
    from arcengine import ActionInput, GameAction

    original = load_module(SOURCE / "r11l.py").R11l()
    original.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    action = {"id": 6, "data": {"x": 20, "y": 35}}
    result = original.perform_action(ActionInput(id=GameAction.ACTION6, data=action["data"]), raw=True)
    assert original.level_index == 0 and result.frame
    write_json(path / "alternate_probe_expected.json", {"action": action, "pixels": result.frame[-1].tolist()})


def opacity(sprite):
    pixels = np.asarray(sprite["pixels"])
    quarter_turns = (-sprite["rotation"] % 360) // 90
    pixels = np.rot90(pixels, k=quarter_turns)
    if sprite["mirror_ud"]:
        pixels = np.flipud(pixels)
    if sprite["mirror_lr"]:
        pixels = np.fliplr(pixels)
    if sprite["scale"] != 1:
        raise ValueError("The source collision audit expects first-level unscaled layers")
    return {(int(x), int(y)) for y, x in np.argwhere(pixels != -1)}


def landing_surface(walls, handle):
    terrain = {(wall["x"] + x, wall["y"] + y) for wall in walls for x, y in opacity(wall)}
    cx, cy = len(handle["pixels"][0]) // 2, len(handle["pixels"]) // 2
    footprint = [(x - cx, y - cy) for x, y in opacity(handle)]
    return [[x, y] for y in range(64) for x in range(64)
            if all((x + dx, y + dy) not in terrain for dx, dy in footprint)]


def bind_fixture():
    scene = read_json(PILOT / "stage1" / "visual_probe_layout.json")
    sprites = scene["instances"]
    bodies = [index for index, item in enumerate(sprites) if item["name"].startswith("roefwu-")]
    if len(bodies) != 1:
        raise ValueError("The visual fixture requires one source centroid body")
    body = bodies[0]
    key = sprites[body]["name"].removeprefix("roefwu-")
    dock = next(index for index, item in enumerate(sprites) if item["name"] == "flkdtg-" + key)
    handles = [index for index, item in enumerate(sprites)
               if item["name"] == "roefwulewcui-" + key]
    positions = [sprite_center(sprites[index]) for index in handles]
    first = min(range(len(positions)),
                key=lambda index: sum(axis ** 2 for axis in (sprites[handles[index]]["x"], sprites[handles[index]]["y"])))
    walls = [sprite for sprite in sprites if sprite["name"].startswith("wakneh-")]
    anchors = landing_surface(walls, sprites[handles[first]])
    for index in handles:
        sprite = sprites[index]
        sprite["pixels"] = [[3 if cell == 0 else cell for cell in row] for row in sprite["pixels"]]
    level = {
        "id": "official-frame-fixture",
        "action_limit": 60,
        "snap": False,
        "selected": [0, first],
        "anchors": anchors,
        "groups": [{"key": "frame-probe", "handles": positions, "target": sprite_center(sprites[dock])}],
        "visual": {
            "scene": {key: scene[key] for key in ("camera", "instances")},
            "bindings": [{"body": body, "dock": dock, "handles": handles, "handle_color": 3,
                          "selected_color": 0, "dock_color": 15, "matched_color": 11}],
            "links": {"color": 1, "backgrounds": [5, 10]},
            "meter": {"background": 5, "fill": 0},
        },
    }
    write_json(PILOT / "stage2" / "visual_probe_map.json", level)
    write_json(PILOT / "stage2" / "landing_surface_audit.json",
               {"source_wall_instances": len(walls), "permitted_landing_centers": len(anchors),
                "derivation": "Whole 64x64 screen scanned against initial handle footprint and source wall masks"})


def verify_reference(domain, adapter):
    stage1 = PILOT / "stage1"
    stage2 = PILOT / "stage2"
    stage3 = PILOT / "stage3"
    shutil.copyfile(stage1 / "visual_assets.json", stage3 / "visual_assets.json")
    result = validate(context(3))
    probe = read_json(stage2 / "visual_probe_map.json")
    action_data = result["action"]["data"]
    action = encode_click(action_data["x"], action_data["y"])
    game = checked_game(adapter, domain, [probe], 0)
    before = engine_view(game, adapter, domain)
    next_state = domain.transition(domain.initial_game(probe, 0), action)
    after = checked_action(game, adapter, domain, next_state, action)
    assert before["state"]["groups"][0]["body"] != after["state"]["groups"][0]["body"]
    write_json(stage3 / "visual_probe_observed.json", {"initial": before, "after": after})
    alternate = read_json(stage1 / "alternate_probe_expected.json")
    point = alternate["action"]["data"]
    click = encode_click(point["x"], point["y"])
    game = checked_game(adapter, domain, [probe], 0)
    alternate_state = domain.transition(domain.initial_game(probe, 0), click)
    observed = checked_action(game, adapter, domain, alternate_state, click)
    compare_frame(observed["pixels"], alternate["pixels"], "alternate safe source action")
    assert observed["state"]["groups"][0]["body"] != before["state"]["groups"][0]["body"]
    write_json(stage3 / "check_result.json", {**result, "alternate_probe": {
        "action": alternate["action"], "differing_pixels": 0}})
    print(f"Reference: pixels differing {result['differing_pixels']}; region changed {result['region_changed_pixels']}")


def search_and_replay(domain, adapter, level):
    from arcengine import ActionInput, GameAction

    initial = domain.initial_game(level, 0)
    if errors := domain.validate_level(level):
        raise ValueError(errors)
    _, _, maps, _ = specifications(context(2))
    maps.validate(level)
    write_json(PILOT / "stage5" / "check_result.json",
               {"status": "passed", "scope": "single_pilot_map_schema", "level_id": level["id"]})

    result = prefix_bfs(domain, level, max_seconds=90, max_expansions=250_000)
    if result["status"] != "candidate":
        raise RuntimeError(result)
    actions = result.pop("actions")
    write_actions(PILOT / "stage6" / "solution.bin", actions, wide=True)
    write_json(PILOT / "stage6" / "search_results.json",
               {**result, "actions_file": "solution.bin", "action_count": len(actions),
                "action_encoding": WIDE_ACTION_ENCODING})
    game = checked_game(adapter, domain, [level], 0)
    game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    expected = initial
    frames = [engine_view(game, adapter, domain)]
    for action in actions:
        expected = domain.transition(expected, action)
        frames.append(checked_action(game, adapter, domain, expected, action))
    if frames[-1]["engine_state"] != "WIN" or not domain.is_goal(expected):
        raise ValueError("Fresh ARC replay failed to finish the pilot")

    game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    reset = engine_view(game, adapter, domain)
    assert reset == frames[0]
    # Also verify a valid landing through a noncanonical pixel and a blocked origin click.
    landing = encode_click(19, 19)
    expected = domain.transition(game.get_state(), landing)
    checked_action(game, adapter, domain, expected, landing)
    assert game.get_state().groups[0].handles[0] == (20, 20)
    blocked = encode_click(0, 47)
    expected = domain.transition(game.get_state(), blocked)
    checked_action(game, adapter, domain, expected, blocked)
    assert game.get_state().groups[0].handles[0] == (20, 20)
    write_json(PILOT / "stage7" / "replay_results.json",
               {"status": "passed", "level_id": level["id"], "actions_stage": 6,
                "actions_file": "solution.bin", "action_encoding": WIDE_ACTION_ENCODING,
                "action_count": len(actions), "reset": "passed",
                "arbitrary_pointer_checks": ["snapped_post", "blocked_position"], "frames": frames})
    print(f"Playable: {len(actions)} native clicks, {result['expanded_nodes']} expanded nodes, WIN and RESET")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    capture()
    bind_fixture()
    level_path = PILOT / "stage5" / "level.json"
    level = read_json(level_path)
    if "visual" not in level:
        level = load_module(PILOT / "stage4" / "build_art.py").build_level(level)
        write_json(level_path, level)
    author_schema_and_cases(level)
    write_json(PILOT / "stage2" / "check_result.json", validate(context(2)))
    domain = load_module(PILOT / "stage2" / "game.py").create_game()
    adapter = load_module(PILOT / "stage3" / "adapter.py")
    verify_reference(domain, adapter)
    if not args.reference_only:
        search_and_replay(domain, adapter, level)


if __name__ == "__main__":
    main()

