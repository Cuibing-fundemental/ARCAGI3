"""Test the game logic with the example maps."""
import json, sys
from pathlib import Path

work = Path(".")

# Load game
sys.path.insert(0, str(work))
from game import create_game, State

game = create_game()

# Load example maps
with open(work / "example_maps.json") as f:
    examples = json.load(f)

for m in examples["maps"]:
    mid = m["id"]
    print(f"\n=== Testing map: {mid} ===")
    
    # Validate
    errs = game.validate_level(m)
    if errs:
        print(f"  Validation errors: {errs}")
        continue
    
    # Exposed rules
    exposed = game.exposed_rules(m)
    print(f"  Exposed rules: {exposed}")
    
    # Reset
    state = game.reset(m, seed=0)
    print(f"  Initial state: {state.to_json()}")
    
    # Check available actions
    acts = game.get_actions(state)
    print(f"  Available actions: {acts}")
    
    # Try moving right (action 4)
    if 4 in acts:
        outcome = game.resolve_transition(state, 4)
        print(f"  Move right: state={outcome.state.to_json()}, events={outcome.events}")
    
    # Try moving down (action 2)
    if 2 in acts:
        outcome = game.resolve_transition(state, 2)
        print(f"  Move down: state={outcome.state.to_json()}, events={outcome.events}")

# Test a simple inline level
print("\n=== Testing inline level ===")
inline = {
    "id": "test-simple",
    "width": 5,
    "height": 5,
    "player_start": {"x": 0, "y": 0},
    "walls": [
        {"x": 1, "y": 0}, {"x": 2, "y": 0}, {"x": 3, "y": 0}, {"x": 4, "y": 0},
        {"x": 4, "y": 1}, {"x": 4, "y": 2}, {"x": 4, "y": 3}, {"x": 4, "y": 4},
        {"x": 3, "y": 4}, {"x": 2, "y": 4}, {"x": 1, "y": 4}, {"x": 0, "y": 4},
        {"x": 0, "y": 3}, {"x": 0, "y": 2}, {"x": 0, "y": 1}
    ],
    "targets": [
        {"x": 2, "y": 2, "required_shape": 0, "required_color": 0, "required_rotation": 0}
    ],
    "shape_switches": [],
    "color_switches": [],
    "rotation_switches": [],
    "time_bonuses": [],
    "conveyors": [],
    "step_counter_max": 10,
    "step_decrement": 1,
    "fog_enabled": False
}

errs = game.validate_level(inline)
print(f"  Validation: {errs}")
state = game.reset(inline, 0)
print(f"  Initial: {state.to_json()}")

# Walk to target at (2,2) - need right, right, down, down
path = [4, 4, 2, 2]
for i, a in enumerate(path):
    outcome = game.resolve_transition(state, a)
    print(f"  Step {i+1} (action {a}): pos=({outcome.state.x},{outcome.state.y}), events={outcome.events}, status={game.get_status(outcome.state)}")
    state = outcome.state

print(f"  Final status: {game.get_status(state)}")
print(f"  Final state: {state.to_json()}")