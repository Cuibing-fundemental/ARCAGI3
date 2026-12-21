"""Validate a course renderer against two independently captured source frames."""
from pathlib import Path

from .actions import encode_click
from .common import confined, digest, file_hash, load_module, read_json, write_json
from .reference_contract import _pixels, _sprite, compare_frame, json_value


def capture_probe(ctx):
    from arcengine import ARCBaseGame, ActionInput, GameAction

    if ctx["stage"] != 1:
        raise ValueError("Only stage one can capture the course visual probe")
    work = Path(ctx["work"])
    if "published_probe_hashes" in ctx:
        # Manual revisions can edit rule/map descriptions only. Reuse the source
        # capture only when all three artifacts still match the published head.
        for name in ("visual_probe.json", "visual_probe_layout.json", "visual_probe_expected.json"):
            if ctx["published_probe_hashes"].get(name) != file_hash(work / name):
                raise ValueError(f"Published source capture changed: {name}")
        expected = read_json(work / "visual_probe_expected.json")
        return {key: expected[key] for key in ("action", "region", "region_changed_pixels")}
    spec = read_json(work / "visual_probe.json")
    region = spec["region"]
    if (len(region) != 4 or any(type(i) is not int for i in region)
            or not (0 <= region[0] < region[2] <= 64 and 0 <= region[1] < region[3] <= 64)):
        raise ValueError("Choose a nonempty decision-relevant region on the 64x64 screen")
    purpose = spec["purpose"]
    if not isinstance(purpose, str) or not purpose.strip():
        raise ValueError("Explain the observable decision-relevant effect of the reference action")
    module = load_module(confined(Path(ctx["source_root"]), spec["module"], existing=True))
    game = getattr(module, spec["factory"])()
    if not isinstance(game, ARCBaseGame):
        raise ValueError("Use the source ARC game factory")
    reset = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    initial = _pixels(reset.frame[-1])
    level = game.current_level
    action = spec["action"]
    action_id, data = action["id"], action.get("data", {})
    if type(action_id) is not int or action_id not in range(1, 8) or action_id not in reset.available_actions:
        raise ValueError("Choose an available ordinary ARC action")
    if action_id == 6 and data:
        if set(data) != {"x", "y"}:
            raise ValueError("Provide the native x and y coordinates for a click")
        encode_click(data["x"], data["y"])
    elif data != {}:
        raise ValueError("Unexpected action data for the reference action")
    native = {"id": action_id, "data": data}
    layout = {"id": "level_1", "name": level.name, "parameters": json_value(level._data),
              "grid_size": json_value(level.grid_size),
              "camera": {key: getattr(game.camera, "_" + key) for key in
                         ("x", "y", "width", "height", "background", "letter_box")},
              "instances": [_sprite(sprite) for sprite in level.get_sprites()],
              "action": native, "purpose": purpose, "region": region}
    response = game.perform_action(ActionInput(id=GameAction.from_id(action_id), data=data), raw=True)
    if not response.frame or game.level_index != 0:
        raise ValueError("Choose a visible in-level action on the first source map")
    after = _pixels(response.frame[-1])
    x0, y0, x1, y1 = region
    changed = sum(initial[y][x] != after[y][x] for y in range(y0, y1) for x in range(x0, x1))
    if not changed:
        raise ValueError("The source action has no visible effect inside the declared region")
    write_json(work / "visual_probe_layout.json", layout)
    write_json(work / "visual_probe_expected.json", {"initial": initial, "after": after,
               "action": native, "region": region, "region_changed_pixels": changed})
    return {"action": native, "region": region, "region_changed_pixels": changed}


def check_probe(ctx, domain, adapter):
    from arcengine import ActionInput, GameAction
    from .runtime import checked_game

    expected = read_json(Path(ctx["inputs"]["1"]) / "visual_probe_expected.json")
    level = read_json(Path(ctx["inputs"]["2"]) / "visual_probe_map.json")
    game = checked_game(adapter, domain, [level], 0)
    reset = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    before = _pixels(reset.frame[-1])
    compare_frame(before, expected["initial"], "first level after reset")
    action = expected["action"]
    if action["id"] not in reset.available_actions:
        raise ValueError("The reference action is unavailable on the generated map")
    result = game.perform_action(ActionInput(id=GameAction.from_id(action["id"]), data=action["data"]), raw=True)
    if not result.frame:
        raise ValueError("The adapter produced no frame for the reference action")
    after = _pixels(result.frame[-1])
    compare_frame(after, expected["after"], "first level after the reference action")
    return {"original_pixel_parity_checked": True, "reference_maps": 1, "frames_compared": 2,
            "differing_pixels": [0, 0], "action": action, "region": expected["region"],
            "region_changed_pixels": expected["region_changed_pixels"],
            "frame_hashes": [digest(before), digest(after)]}
