"""Exercise the registered single-level game using the Playground's offline loader."""
from pathlib import Path

from arc_agi import Arcade, OperationMode
from arcengine import GameAction

PILOT = Path(__file__).resolve().parent
STARTER = PILOT.parents[3] / "Kaggle-Starter"
GAME_ID = "r11l-visualpilot"


def main():
    arcade = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(STARTER / "environment_files"))
    records = [entry for entry in arcade.get_environments() if entry.game_id == GAME_ID]
    assert len(records) == 1
    environment = arcade.make(GAME_ID)
    assert environment is not None and environment._game is not None
    game = environment._game
    assert len(game._levels) == 1
    assert game.level_specs[0]["id"] == "counterweight-court"
    assert game.level_specs[0]["snap"] is True

    from pipeline_new.actions import decode_click, read_actions
    from pipeline_new.common import file_hash, write_json

    frame = environment.reset()
    assert frame.available_actions == [6]
    actions = read_actions(PILOT / "stage6" / "solution.bin")
    for action in actions:
        x, y = decode_click(action)
        frame = environment.step(GameAction.ACTION6, {"x": x, "y": y})
    assert frame.state.value == "WIN" and frame.levels_completed == 1
    reset = environment.reset()
    assert reset.available_actions == [6] and reset.levels_completed == 0
    write_json(PILOT / "stage7" / "kaggle_smoke.json",
               {"status": "passed", "registered_id": GAME_ID, "levels": 1,
                "real_native_clicks": len(actions), "terminal_state": frame.state.value,
                "reset": "passed", "level_file_sha256": file_hash(PILOT / "stage5" / "level.json")})
    print(f"{GAME_ID}: one playable level, {len(actions)} native clicks, WIN and RESET")


if __name__ == "__main__":
    main()

