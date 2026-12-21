"""Generate action files and rule cases for the LS20 game."""
import json, sys
from pathlib import Path

work = Path(".")
sys.path.insert(0, str(work))
from game import create_game
from pipeline_new.game_base import GameStatus

game = create_game()

paths_dir = work / "rule_paths"
paths_dir.mkdir(exist_ok=True)

def status_str(status):
    if status == GameStatus.RUNNING:
        return "running"
    elif status == GameStatus.WON:
        return "won"
    else:
        return "lost"

def make_level(level_id, width, height, start, walls=None, targets=None,
               shape_switches=None, color_switches=None, rotation_switches=None,
               time_bonuses=None, conveyors=None, step_max=10, step_dec=1, fog=False):
    return {
        "id": level_id,
        "width": width, "height": height,
        "player_start": start,
        "walls": walls or [],
        "targets": targets or [],
        "shape_switches": shape_switches or [],
        "color_switches": color_switches or [],
        "rotation_switches": rotation_switches or [],
        "time_bonuses": time_bonuses or [],
        "conveyors": conveyors or [],
        "step_counter_max": step_max,
        "step_decrement": step_dec,
        "fog_enabled": fog,
    }

def run_path(level, actions_str):
    state = game.reset(level, seed=0)
    s = state.to_json()
    expectations = [
        {"state": {"x": s["x"], "y": s["y"], "step_counter": s["step_counter"], "lives": s["lives"]}, 
         "status": status_str(game.get_status(state)), "triggered_rules": []}
    ]
    for ch in actions_str:
        action = int(ch)
        outcome = game.resolve_transition(state, action)
        state = outcome.state
        s = state.to_json()
        events = list(outcome.events)
        expectations.append({
            "state": {"x": s["x"], "y": s["y"], "step_counter": s["step_counter"], "lives": s["lives"]},
            "status": status_str(game.get_status(state)),
            "triggered_rules": events
        })
    return expectations

def make_case(case_id, description, kind, rule_ids, level, actions_str, expectations):
    filename = f"{case_id}.bin"
    filepath = paths_dir / filename
    with open(filepath, "wb") as f:
        for ch in actions_str:
            f.write(bytes([int(ch)]))
    return {
        "id": case_id, "description": description, "kind": kind,
        "rule_ids": rule_ids, "seed": 0,
        "actions_file": f"rule_paths/{filename}",
        "action_count": len(actions_str),
        "level": level, "expectations": expectations,
    }

# ============================================================
# Common wall patterns
# ============================================================
BOX4 = [{"x":0,"y":0},{"x":1,"y":0},{"x":2,"y":0},{"x":3,"y":0},
        {"x":0,"y":1},{"x":3,"y":1},{"x":0,"y":2},{"x":3,"y":2},
        {"x":0,"y":3},{"x":1,"y":3},{"x":2,"y":3},{"x":3,"y":3}]

BOX5 = [{"x":0,"y":0},{"x":1,"y":0},{"x":2,"y":0},{"x":3,"y":0},{"x":4,"y":0},
        {"x":0,"y":1},{"x":4,"y":1},{"x":0,"y":2},{"x":4,"y":2},
        {"x":0,"y":3},{"x":4,"y":3},
        {"x":0,"y":4},{"x":1,"y":4},{"x":2,"y":4},{"x":3,"y":4},{"x":4,"y":4}]

BOX6 = [{"x":0,"y":0},{"x":1,"y":0},{"x":2,"y":0},{"x":3,"y":0},{"x":4,"y":0},{"x":5,"y":0},
        {"x":0,"y":1},{"x":5,"y":1},{"x":0,"y":2},{"x":5,"y":2},
        {"x":0,"y":3},{"x":5,"y":3},{"x":0,"y":4},{"x":5,"y":4},
        {"x":0,"y":5},{"x":1,"y":5},{"x":2,"y":5},{"x":3,"y":5},{"x":4,"y":5},{"x":5,"y":5}]

all_cases = []

# ============================================================
# Case 1: Simple movement (trigger - player_movement, step_counter)
# ============================================================
print("=== Case 1: Simple movement ===")
level1 = make_level("case-move", 4, 4, {"x": 1, "y": 1}, walls=BOX4)
exp1 = run_path(level1, "4")
all_cases.append(make_case("simple-move", "Player moves right one cell", "trigger",
    ["player_movement", "step_counter"], level1, "4", exp1))

# ============================================================
# Case 2: Wall collision (non_trigger - target_matching not triggered)
# ============================================================
print("\n=== Case 2: Wall collision ===")
level2 = make_level("case-wall", 4, 4, {"x": 1, "y": 1},
    walls=[{"x":0,"y":0},{"x":1,"y":0},{"x":2,"y":0},{"x":3,"y":0},
           {"x":0,"y":1},{"x":2,"y":1},{"x":3,"y":1},
           {"x":0,"y":2},{"x":3,"y":2},
           {"x":0,"y":3},{"x":1,"y":3},{"x":2,"y":3},{"x":3,"y":3}],
    targets=[{"x":3,"y":2,"required_shape":0,"required_color":0,"required_rotation":0}])
exp2 = run_path(level2, "4")
all_cases.append(make_case("wall-collision", "Player tries to move right into a wall - target not reached", "non_trigger",
    ["target_matching"], level2, "4", exp2))

# ============================================================
# Case 3: Target matching (trigger)
# ============================================================
print("\n=== Case 3: Target matching ===")
level3 = make_level("case-target", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    targets=[{"x":2,"y":1,"required_shape":0,"required_color":0,"required_rotation":0}])
exp3 = run_path(level3, "4")
all_cases.append(make_case("target-match", "Player moves onto target and matches it", "trigger",
    ["player_movement", "step_counter", "target_matching", "level_progression"], level3, "4", exp3))

# ============================================================
# Case 4: Shape switch (trigger)
# ============================================================
print("\n=== Case 4: Shape switch ===")
level4 = make_level("case-shape-switch", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    shape_switches=[{"x":2,"y":1}])
exp4 = run_path(level4, "4")
all_cases.append(make_case("shape-switch", "Player steps on shape switch", "trigger",
    ["player_movement", "step_counter", "shape_switching"], level4, "4", exp4))

# ============================================================
# Case 5: Color switch (trigger)
# ============================================================
print("\n=== Case 5: Color switch ===")
level5 = make_level("case-color-switch", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    color_switches=[{"x":2,"y":1}])
exp5 = run_path(level5, "4")
all_cases.append(make_case("color-switch", "Player steps on color switch", "trigger",
    ["player_movement", "step_counter", "color_switching"], level5, "4", exp5))

# ============================================================
# Case 6: Rotation switch (trigger)
# ============================================================
print("\n=== Case 6: Rotation switch ===")
level6 = make_level("case-rotation-switch", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    rotation_switches=[{"x":2,"y":1}])
exp6 = run_path(level6, "4")
all_cases.append(make_case("rotation-switch", "Player steps on rotation switch", "trigger",
    ["player_movement", "step_counter", "rotation_switching"], level6, "4", exp6))

# ============================================================
# Case 7: Time bonus (trigger)
# ============================================================
print("\n=== Case 7: Time bonus ===")
level7 = make_level("case-time-bonus", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    time_bonuses=[{"x":2,"y":1}])
exp7 = run_path(level7, "4")
all_cases.append(make_case("time-bonus", "Player collects time bonus", "trigger",
    ["player_movement", "step_counter", "time_bonus"], level7, "4", exp7))

# ============================================================
# Case 8: Life loss (boundary)
# ============================================================
print("\n=== Case 8: Life loss ===")
level8 = make_level("case-life-loss", 4, 4, {"x": 1, "y": 1}, walls=BOX4, step_max=2)
exp8 = run_path(level8, "44")
all_cases.append(make_case("life-loss", "Step counter reaches zero and player loses a life", "boundary",
    ["player_movement", "step_counter", "lives"], level8, "44", exp8))

# ============================================================
# Case 9: Conveyor belt (trigger)
# ============================================================
print("\n=== Case 9: Conveyor belt ===")
level9 = make_level("case-conveyor", 6, 4, {"x": 1, "y": 2},
    walls=[{"x":0,"y":0},{"x":1,"y":0},{"x":2,"y":0},{"x":3,"y":0},{"x":4,"y":0},{"x":5,"y":0},
           {"x":0,"y":1},{"x":5,"y":1},{"x":0,"y":2},{"x":5,"y":2},
           {"x":0,"y":3},{"x":1,"y":3},{"x":2,"y":3},{"x":3,"y":3},{"x":4,"y":3},{"x":5,"y":3}],
    conveyors=[{"x":2,"y":2,"direction":"right"}])
exp9 = run_path(level9, "4")
all_cases.append(make_case("conveyor-belt", "Player steps on conveyor and gets pushed", "trigger",
    ["player_movement", "step_counter", "conveyor_belts"], level9, "4", exp9))

# ============================================================
# Case 10: Win path (interaction)
# ============================================================
print("\n=== Case 10: Win path ===")
level10 = make_level("win-path", 5, 5, {"x": 1, "y": 1}, walls=BOX5,
    targets=[{"x":3,"y":1,"required_shape":0,"required_color":0,"required_rotation":0}])
exp10 = run_path(level10, "44")
all_cases.append(make_case("win-path", "Player moves right twice to reach target and win", "interaction",
    ["player_movement", "step_counter", "target_matching", "level_progression"], level10, "44", exp10))

# ============================================================
# Case 11: Move left into wall (boundary)
# ============================================================
print("\n=== Case 11: Move left ===")
level11 = make_level("case-move-left", 4, 4, {"x": 1, "y": 1},
    walls=[{"x":0,"y":0},{"x":1,"y":0},{"x":2,"y":0},{"x":3,"y":0},
           {"x":0,"y":1},{"x":3,"y":1},{"x":0,"y":2},{"x":3,"y":2},
           {"x":0,"y":3},{"x":1,"y":3},{"x":2,"y":3},{"x":3,"y":3}])
exp11 = run_path(level11, "3")
all_cases.append(make_case("move-left", "Player tries to move left into wall", "boundary",
    ["player_movement", "step_counter"], level11, "3", exp11))

# ============================================================
# Case 12: Shape switch + target (interaction)
# ============================================================
print("\n=== Case 12: Shape switch + target ===")
level12 = make_level("case-switch-target", 5, 5, {"x": 1, "y": 1}, walls=BOX5,
    shape_switches=[{"x":2,"y":1}],
    targets=[{"x":3,"y":1,"required_shape":1,"required_color":0,"required_rotation":0}])
exp12 = run_path(level12, "44")
all_cases.append(make_case("switch-then-target", "Player steps on shape switch then matches target", "interaction",
    ["player_movement", "step_counter", "shape_switching", "target_matching", "level_progression"], level12, "44", exp12))

# ============================================================
# Case 13: Empty step (non_trigger - shape_switching not triggered)
# ============================================================
print("\n=== Case 13: Empty step ===")
level13 = make_level("case-empty", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    shape_switches=[{"x":3,"y":2}])  # shape switch exists but at different location
exp13 = run_path(level13, "4")
all_cases.append(make_case("empty-step", "Player moves to empty cell - shape switch not triggered", "non_trigger",
    ["shape_switching"], level13, "4", exp13))

# ============================================================
# Case 14: Non-trigger - player_movement not triggered (action 5 unused)
# ============================================================
print("\n=== Case 14: Unused action ===")
level14 = make_level("case-unused-action", 4, 4, {"x": 1, "y": 1}, walls=BOX4)
exp14 = run_path(level14, "5")  # action 5 is unused
all_cases.append(make_case("unused-action", "Action 5 does nothing - player_movement not triggered", "non_trigger",
    ["player_movement"], level14, "5", exp14))

# ============================================================
# Case 15: Boundary - step counter boundary (step_counter runs out)
# ============================================================
print("\n=== Case 15: Step counter boundary ===")
level15 = make_level("case-step-boundary", 4, 4, {"x": 1, "y": 1}, walls=BOX4, step_max=1)
exp15 = run_path(level15, "4")
all_cases.append(make_case("step-boundary", "Step counter goes from 1 to 0, triggering life loss", "boundary",
    ["player_movement", "step_counter", "lives"], level15, "4", exp15))

# ============================================================
# Case 16: Non-trigger - step_counter not triggered (unused action)
# ============================================================
print("\n=== Case 16: Step counter not triggered ===")
level16 = make_level("case-no-step", 4, 4, {"x": 1, "y": 1}, walls=BOX4)
exp16 = run_path(level16, "5")  # action 5 doesn't trigger step_counter
all_cases.append(make_case("no-step-decrement", "Unused action does not decrement step counter", "non_trigger",
    ["step_counter"], level16, "5", exp16))

# ============================================================
# Case 17: Non-trigger - lives not triggered (normal move)
# ============================================================
print("\n=== Case 17: Lives not triggered ===")
level17 = make_level("case-no-lives-loss", 4, 4, {"x": 1, "y": 1}, walls=BOX4, step_max=10)
exp17 = run_path(level17, "4")
all_cases.append(make_case("no-lives-loss", "Normal move does not trigger lives", "non_trigger",
    ["lives"], level17, "4", exp17))

# ============================================================
# Case 18: Trigger - lives triggered
# ============================================================
print("\n=== Case 18: Lives trigger ===")
level18 = make_level("case-lives-trigger", 4, 4, {"x": 1, "y": 1}, walls=BOX4, step_max=1)
exp18 = run_path(level18, "4")
all_cases.append(make_case("lives-trigger", "Step counter reaches zero and lives is triggered", "trigger",
    ["player_movement", "step_counter", "lives"], level18, "4", exp18))

# ============================================================
# Case 19: Boundary - target matching boundary (wrong shape/color/rotation)
# ============================================================
print("\n=== Case 19: Target mismatch ===")
level19 = make_level("case-target-mismatch", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    targets=[{"x":2,"y":1,"required_shape":1,"required_color":0,"required_rotation":0}])
# Player has shape=0, target requires shape=1, so player is blocked
exp19 = run_path(level19, "4")
all_cases.append(make_case("target-mismatch", "Player cannot move onto unmatched target with wrong shape", "boundary",
    ["target_matching"], level19, "4", exp19))

# ============================================================
# Case 20: Non-trigger - level_progression not triggered (no target)
# ============================================================
print("\n=== Case 20: No level progression ===")
level20 = make_level("case-no-progress", 4, 4, {"x": 1, "y": 1}, walls=BOX4)
exp20 = run_path(level20, "4")
all_cases.append(make_case("no-level-progress", "Move without targets does not trigger level_progression", "non_trigger",
    ["level_progression"], level20, "4", exp20))

# ============================================================
# Case 21: Boundary - level_progression boundary (target exists but not reached)
# ============================================================
print("\n=== Case 21: Level progression not reached ===")
level21 = make_level("case-progress-not-reached", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    targets=[{"x":2,"y":1,"required_shape":0,"required_color":0,"required_rotation":0}])
# Target at (2,1), but we move up (action 1) which is blocked by wall at (1,0)
exp21 = run_path(level21, "1")
all_cases.append(make_case("progress-not-reached", "Move away from target does not trigger level_progression", "boundary",
    ["level_progression"], level21, "1", exp21))

# ============================================================
# Case 22: Boundary - shape_switching boundary (no shape switch on tile)
# ============================================================
print("\n=== Case 22: No shape switch ===")
level22 = make_level("case-no-shape-switch", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    shape_switches=[{"x":3,"y":2}])  # switch exists elsewhere
exp22 = run_path(level22, "4")
all_cases.append(make_case("no-shape-switch", "Move to empty cell does not trigger shape_switching", "boundary",
    ["shape_switching"], level22, "4", exp22))

# ============================================================
# Case 23: Non-trigger - color_switching not triggered
# ============================================================
print("\n=== Case 23: No color switch ===")
level23 = make_level("case-no-color-switch", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    color_switches=[{"x":3,"y":2}])
exp23 = run_path(level23, "4")
all_cases.append(make_case("no-color-switch", "Move to empty cell does not trigger color_switching", "non_trigger",
    ["color_switching"], level23, "4", exp23))

# ============================================================
# Case 24: Boundary - color_switching boundary
# ============================================================
print("\n=== Case 24: Color switch boundary ===")
level24 = make_level("case-color-switch-boundary", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    color_switches=[{"x":3,"y":2}])
# Move right to (2,1) which is empty, color_switching not triggered
exp24 = run_path(level24, "4")
all_cases.append(make_case("color-switch-boundary", "Move to empty cell does not trigger color_switching", "boundary",
    ["color_switching"], level24, "4", exp24))

# ============================================================
# Case 25: Boundary - rotation_switching boundary
# ============================================================
print("\n=== Case 25: Rotation switch boundary ===")
level25 = make_level("case-rotation-switch-boundary", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    rotation_switches=[{"x":3,"y":2}])
exp25 = run_path(level25, "4")
all_cases.append(make_case("rotation-switch-boundary", "Move to empty cell does not trigger rotation_switching", "boundary",
    ["rotation_switching"], level25, "4", exp25))

# ============================================================
# Case 26: Non-trigger - rotation_switching not triggered
# ============================================================
print("\n=== Case 26: No rotation switch ===")
level26 = make_level("case-no-rotation-switch", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    rotation_switches=[{"x":3,"y":2}])
exp26 = run_path(level26, "4")
all_cases.append(make_case("no-rotation-switch", "Move to empty cell does not trigger rotation_switching", "non_trigger",
    ["rotation_switching"], level26, "4", exp26))

# ============================================================
# Case 27: Non-trigger - time_bonus not triggered
# ============================================================
print("\n=== Case 27: No time bonus ===")
level27 = make_level("case-no-time-bonus", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    time_bonuses=[{"x":3,"y":2}])
exp27 = run_path(level27, "4")
all_cases.append(make_case("no-time-bonus", "Move to empty cell does not trigger time_bonus", "non_trigger",
    ["time_bonus"], level27, "4", exp27))

# ============================================================
# Case 28: Boundary - time_bonus boundary
# ============================================================
print("\n=== Case 28: Time bonus boundary ===")
level28 = make_level("case-time-bonus-boundary", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    time_bonuses=[{"x":3,"y":2}])
exp28 = run_path(level28, "4")
all_cases.append(make_case("time-bonus-boundary", "Move to empty cell does not trigger time_bonus", "boundary",
    ["time_bonus"], level28, "4", exp28))

# ============================================================
# Case 29: Non-trigger - conveyor_belts not triggered
# ============================================================
print("\n=== Case 29: No conveyor ===")
level29 = make_level("case-no-conveyor", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    conveyors=[{"x":3,"y":2,"direction":"right"}])
exp29 = run_path(level29, "4")
all_cases.append(make_case("no-conveyor", "Move to empty cell does not trigger conveyor_belts", "non_trigger",
    ["conveyor_belts"], level29, "4", exp29))

# ============================================================
# Case 30: Boundary - conveyor_belts boundary
# ============================================================
print("\n=== Case 30: Conveyor boundary ===")
level30 = make_level("case-conveyor-boundary", 4, 4, {"x": 1, "y": 1}, walls=BOX4,
    conveyors=[{"x":3,"y":2,"direction":"right"}])
exp30 = run_path(level30, "4")
all_cases.append(make_case("conveyor-boundary", "Move to empty cell does not trigger conveyor_belts", "boundary",
    ["conveyor_belts"], level30, "4", exp30))

# ============================================================
# Write all cases
# ============================================================
rule_cases = {
    "schema_version": "pipeline-new/rule-cases/v1",
    "assumptions": [
        "Movement is cell-based (1 cell per action).",
        "Step counter decrements by step_decrement on every attempted movement, even if blocked.",
        "Conveyors push the player up to 11 cells in their direction until a wall or boundary.",
        "Time bonuses reset the step counter to step_counter_max and are removed until life loss.",
        "Life loss resets all level state: player position, shape/color/rotation, step counter, targets, bonuses.",
        "Shape/color/rotation switches cycle immediately upon stepping on them.",
        "Target matching requires exact shape, color, and rotation match.",
        "Level progression sets all_targets_matched flag, causing get_status to return WON.",
        "Fog of war is a visibility-only mechanic and does not affect game logic.",
        "Actions 5 and 6 are not used and return the state unchanged.",
        "The 'actions' rule is passive and never triggered during transitions.",
        "The 'fog_of_war' rule is a visibility-only rule that does not trigger during transitions."
    ],
    "cases": all_cases
}

with open(work / "rule_cases.json", "w") as f:
    json.dump(rule_cases, f, indent=2)

print(f"\n=== Written {len(all_cases)} cases to rule_cases.json ===")
for c in all_cases:
    print(f"  {c['id']}: {c['kind']} - {c['description']}")