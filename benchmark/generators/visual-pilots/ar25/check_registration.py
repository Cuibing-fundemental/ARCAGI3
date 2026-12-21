"""Exercise the new registry entry in a fresh offline ARC Playground process."""
import json
from pathlib import Path

from arc_agi import Arcade, OperationMode
from arcengine import GameAction

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3] / "Kaggle-Starter"
IDENTITY = "ar25-visualpilot"
arcade = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(PROJECT / "environment_files"))
matches = [environment for environment in arcade.get_environments() if environment.game_id == IDENTITY]
assert len(matches) == 1 and "/custom/ar25/visualpilot" in str(matches[0].local_dir), matches
session = arcade.make(IDENTITY)
assert session is not None and len(session._game._levels) == 1
frame = session.reset()
assert frame is not None and 6 in frame.available_actions
trial = json.loads((HERE / "stage7" / "replay_result.json").read_text(encoding="utf-8"))
for step in trial["frames"][1:]:
    native = step["arc_input"]
    frame = session.step(GameAction.from_id(native["id"]), data=native["data"])
    if frame is None or frame.frame[-1].tolist() != step["pixels"]:
        raise ValueError(f"Registered game differed from the verified pilot at {native}.")
assert frame.state.value == "WIN" and frame.win_levels == 1
reset = session.reset()
assert reset.levels_completed == 0
result = {"game_id": IDENTITY, "registration": "passed", "levels": 1, "timed_path_actions": len(trial["frames"]) - 1,
          "native_click": next(step["arc_input"] for step in trial["frames"][1:] if step["arc_input"]["id"] == 6),
          "end_state": "WIN", "reset": "passed"}
(HERE / "stage7" / "kaggle_registration.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result))
