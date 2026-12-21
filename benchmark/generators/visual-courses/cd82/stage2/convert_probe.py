"""Derive the visual reference map and independent, auditable rule fixtures."""
from copy import deepcopy
from pathlib import Path

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import read_json, write_json

HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent / "stage1"


def position(sprite):
    return [sprite["x"], sprite["y"]]


def reference_map():
    layout = read_json(STAGE1 / "visual_probe_layout.json")
    station_layout = read_json(STAGE1 / "station_layout.json")
    sprites = layout["instances"]
    target = next(item for item in sprites if item["name"].startswith("eoqnvkspoa-"))
    panel = next(item for item in sprites if item["name"] == "xytrjjbyib")
    chrome = next(item for item in sprites if item["name"] == "gkyfnkvrty")
    cursor = next(item for item in sprites if item["name"] == "ydiwkzjkgl")
    swatches = [item for item in sprites if item["name"].startswith("pqkenviek")]
    selected = next(index for index, item in enumerate(swatches) if item["x"] == cursor["x"])
    return {
        "id": "official-first-board-calibration", "grid_size": layout["grid_size"], "panel_size": len(panel["pixels"]),
        "target": [value for row in target["pixels"] for value in row],
        "initial": [value for row in panel["pixels"] for value in row],
        "target_position": position(target), "panel_position": position(panel), "chrome_position": position(chrome),
        "swatch_size": [len(swatches[0]["pixels"][0]), len(swatches[0]["pixels"])],
        "swatches": [{"position": position(item), "color": item["pixels"][2][2]} for item in swatches],
        "initial_swatch": selected, "cursor_offset": [0, cursor["y"] - swatches[selected]["y"]],
        "initial_station": 0, "detail_enabled": False, "budget": station_layout["budget"],
        "stations": station_layout["stations"], "camera_colors": station_layout["camera_colors"],
        "budget_colors": station_layout["budget_colors"],
    }


def flatten(color_fn):
    return [color_fn(x, y) for y in range(10) for x in range(10)]


def expected(state, status="running", events=None):
    return {"state": state, "status": status, "triggered_rules": events or []}


def rule_cases(reference):
    reference_id = reference["id"]
    north_pattern = flatten(lambda x, y: 15 if y < 5 else 0)
    detail_pattern = flatten(lambda x, y: 15 if y < 3 and 3 <= x < 7 else 0)
    training = deepcopy(reference)
    training.update(id="uniform-hat", target=north_pattern.copy())
    detail = deepcopy(reference)
    detail.update(id="top-edge-strip", target=detail_pattern.copy(), detail_enabled=True)
    masked = deepcopy(training)
    masked["id"] = "diagonal-ignored"
    masked["target"][0] = 4
    terminal = deepcopy(training)
    terminal.update(id="cap-before-paint", budget=1)
    cases = []

    def record(name, detail, level, rule_ids, actions, checks, kind="trigger"):
        path = f"rule_paths/{name}.bin"
        write_actions(HERE / path, actions, wide=True)
        row = {"id": name, "description": detail, "seed": 0, "kind": kind, "rule_ids": rule_ids,
               "actions_file": path, "action_count": len(actions), "expectations": checks}
        if isinstance(level, str):
            row["map_id"] = level
        else:
            row["level"] = level
        cases.append(row)

    record("choose-swatch", "The white swatch changes the selected color and a miss does not change it.",
           reference_id, ["select_ink"], [encode_click(37, 4), encode_click(63, 63)],
           [expected({"selected": 1, "turns": 0}), expected({"selected": 0, "turns": 1}, events=["select_ink"]),
            expected({"selected": 0, "turns": 2, "panel": [0] * 100})])
    record("follow-ring", "North and center are blocked. An east move reaches the northeast station.",
           reference_id, ["move_station"], [1, 2, 4, 2],
           [expected({"station": 0}), expected({"station": 0}), expected({"station": 0}),
            expected({"station": 1}, events=["move_station"]), expected({"station": 2}, events=["move_station"])])
    record("match-half", "A north broad stamp paints only the upper half and solves the reference pattern.",
           training["id"], ["stamp_panel", "match_pattern"], [5],
           [expected({"panel": [0] * 100}), expected({"panel": north_pattern}, "won", ["stamp_panel", "match_pattern"])],
           kind="interaction")
    record("match-ignoring-diagonal", "A discrepant target corner does not block the source comparison.",
           masked, ["masked_goal", "match_pattern"], [5],
           [expected({"panel": [0] * 100}),
            expected({"panel": north_pattern}, "won", ["stamp_panel", "masked_goal", "match_pattern"])], kind="interaction")
    record("edge-stamp", "The visible detail tool writes a 3 by 4 strip at the active edge.",
           detail["id"], ["fine_stencil", "match_pattern"], [encode_click(32, 20)],
           [expected({"panel": [0] * 100}), expected({"panel": detail_pattern}, "won", ["fine_stencil", "match_pattern"])],
           kind="interaction")
    record("turn-cap", "At exhaustion the pending press has no effect on the panel.",
           terminal, ["turn_cap"], [5],
           [expected({"panel": [0] * 100, "turns": 0}), expected({"panel": [0] * 100, "turns": 1}, "lost", ["turn_cap"])])

    plan = {
        "turn_cap": "The exhausting action prevents paint and sets the loss condition.",
        "move_station": "The position updates for traversable compass neighbors.",
        "select_ink": "The swatch changes the active ink through coordinates.",
        "stamp_panel": "An active broad geometry writes a region.",
        "match_pattern": "The painting action makes inspection enter a won state.",
        "masked_goal": "A diagonal mismatch is present but excluded during an otherwise successful comparison.",
        "fine_stencil": "A detail click writes a strip and preserves the rest of the board.",
    }
    write_json(HERE / "rule_cases.json", {"schema_version": "pipeline-new/rule-cases/v2",
               "assumptions": ["The independent course takes one completed render per action. Source animation intermediates do not change paint order.",
                               "The course uses its native 64 by 64 canvas and disjoint tool hitboxes."],
               "verification": {key: {"mode": "transition", "rationale": rationale} for key, rationale in plan.items()},
               "cases": cases})
    write_json(HERE / "example_maps.json", {"schema_version": "pipeline-new/example-maps/v1", "game_id": "cd82",
                                          "maps": [reference, training, detail]})


def main():
    reference = reference_map()
    write_json(HERE / "visual_probe_map.json", reference)
    rule_cases(reference)


if __name__ == "__main__":
    main()
