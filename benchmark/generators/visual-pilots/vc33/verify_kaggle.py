"""Verify the installed VC33 entry via the same offline SDK used by ARC Playground."""
from pathlib import Path

from arc_agi import Arcade, OperationMode
from arcengine import GameAction

from pipeline_new.common import digest, file_hash, read_json, write_json


PILOT = Path(__file__).resolve().parent
STARTER = PILOT.parents[3] / "Kaggle-Starter"
IDENTITY = "vc33-visualpilot"


def main():
    playground = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(STARTER / "environment_files"))
    matches = [entry for entry in playground.get_environments() if entry.game_id == IDENTITY]
    if len(matches) != 1:
        raise ValueError(f"Expected one installed pilot entry, found {len(matches)}")
    session = playground.make(IDENTITY)
    if session is None or len(session._game._levels) != 1:
        raise ValueError("Expected the SDK to load exactly one original level")
    replay = read_json(PILOT / "stage7" / "replay_results.json")
    opening = session.reset()
    if opening.available_actions != [6] or opening.frame[-1].tolist() != replay["frames"][0]["pixels"]:
        raise ValueError("Installed opening frame or available actions differ from the verified game")
    for step in replay["frames"][1:]:
        native = step["arc_input"]
        frame = session.step(GameAction.from_id(native["id"]), data=native["data"])
        if frame is None or frame.frame[-1].tolist() != step["pixels"]:
            raise ValueError(f"Installed gameplay frame disagrees at {native}")
    if frame.state.value != "WIN" or frame.levels_completed != 1 or frame.win_levels != 1:
        raise ValueError("Installed pilot did not reach WIN on the native action path")
    after_reset = session.reset()
    if after_reset.available_actions != [6] or after_reset.levels_completed != 0:
        raise ValueError("Installed game did not reset its progress and actions")
    if after_reset.frame[-1].tolist() != opening.frame[-1].tolist():
        raise ValueError("Installed game did not reset its opening pixels")
    evidence = {
        "status": "passed", "game_id": IDENTITY, "levels": 1, "native_clicks": len(replay["frames"]) - 1,
        "frames_equal": len(replay["frames"]), "opening_frame_hash": digest(opening.frame[-1].tolist()),
        "terminal_state": "WIN", "reset": "passed",
        "level_sha256": file_hash(PILOT / "stage5" / "level.json"),
    }
    write_json(PILOT / "stage7" / "kaggle_registration.json", evidence)
    print(f"{IDENTITY}: installed offline, {evidence['native_clicks']} real clicks to WIN, exact frame replay and reset.")


if __name__ == "__main__":
    main()

