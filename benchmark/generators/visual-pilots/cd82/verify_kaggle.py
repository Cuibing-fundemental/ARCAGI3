"""Check the published single-level entry through the offline Arcade SDK."""
import json
from pathlib import Path

from arc_agi import Arcade, OperationMode
from arcengine import GameAction


HERE = Path(__file__).resolve().parent
STARTER = HERE.parents[3] / "Kaggle-Starter"
GAME_ID = "cd82-visualpilot"


def main():
    arcade = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(STARTER / "environment_files"))
    listed = [entry for entry in arcade.get_environments() if entry.game_id == GAME_ID]
    assert len(listed) == 1 and "/custom/cd82/visualpilot" in str(listed[0].local_dir), listed
    environment = arcade.make(GAME_ID)
    assert environment is not None and len(environment._game._levels) == 1
    assert environment._game.level_specs[0]["id"] == "folded-ribbon"
    replay = json.loads((HERE / "stage7" / "replay_results.json").read_text(encoding="utf-8"))
    start = environment.reset()
    assert start.available_actions == [1, 2, 3, 4, 5, 6]
    assert start.frame[-1].tolist() == replay["frames"][0]["pixels"]
    clicks = []
    for step in replay["frames"][1:]:
        native = step["arc_input"]
        if native["id"] == 6:
            clicks.append(native["data"])
        frame = environment.step(GameAction.from_id(native["id"]), data=native["data"])
        if frame is None or frame.frame[-1].tolist() != step["pixels"]:
            raise ValueError(f"SDK frame differs from the verified replay at {native}")
    assert frame.state.value == "WIN" and frame.levels_completed == 1
    reset = environment.reset()
    assert reset.levels_completed == 0 and reset.frame[-1].tolist() == start.frame[-1].tolist()
    result = {"status": "passed", "game_id": GAME_ID, "levels": 1, "actions": replay["action_count"],
              "matched_frames": len(replay["frames"]), "native_clicks": clicks, "terminal_state": "WIN", "reset": "passed"}
    destination = HERE / "stage7" / "kaggle_smoke.json"
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
