"""Recheck generated courses with the installed pipeline, without a model client."""
from contextlib import redirect_stdout
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from pipeline_new.actions import WIDE_ACTION_ENCODING, action_kind, decode_click, read_actions
from pipeline_new.common import file_hash, read_json
from pipeline_new.models import Budget
from pipeline_new.runtime import load_game, replay_all, search_all, validate
from pipeline_new.game_base import checked_search_actions


def verify(root, game_id):
    base = root / game_id
    inputs = {str(i): str(base / f"stage{i}") for i in range(1, 6)}
    ctx = dict(game_id=game_id, inputs=inputs, require_search_actions=True, require_traced_game=True,
               require_visual_assets=True, require_reference_contract=True, reference_preview=False,
               budget=Budget().model_dump(), stage=5, work=inputs["5"])
    for i in range(1, 8):
        assert read_json(base / f"stage{i}" / "check_result.json")["status"] == "passed"
    assert validate(ctx)["witnesses_verified"]
    game = load_game(ctx)
    assert game.coordinate_clicks and game.search_actions_complete
    package = read_json(base / "stage5/campaigns.json")
    starts = [game.initial_game(item["map"], package["seed"]) for item in package["levels"]]
    branches = [len(checked_search_actions(game, s)) for s in starts]
    lengths, clicks, click_paths = [], 0, 0
    with TemporaryDirectory(prefix="arc-click-check-") as tmp:
        workspace = Path(tmp)
        search = workspace / "search"
        replay = workspace / "replay"
        search.mkdir()
        replay.mkdir()
        with (workspace / "progress.txt").open("w") as sink, redirect_stdout(sink):
            search_all(dict(ctx, stage=6, work=str(search)))
            replay_all(dict(ctx, stage=7, inputs={**inputs, "6": str(search)}, work=str(replay)))
        fresh = read_json(replay / "replay_results.json")
        assert fresh == read_json(base / "stage7/replay_results.json") and fresh["status"] == "passed"
        assert len(fresh["levels"]) == len(starts)
        saved = {row["level_id"]: row for row in read_json(base / "stage6/search_results.json")["results"]}
        for level in fresh["levels"]:
            row = saved[level["level_id"]]
            name = row["actions_file"]
            assert row["status"] == "candidate" and row["action_encoding"] == WIDE_ACTION_ENCODING
            assert set(row["required_rules"]) <= set(row["covered_rules"])
            assert file_hash(search / name) == file_hash(base / "stage6" / name)
            actions = read_actions(search / name, row["action_count"])
            trace = read_json(replay / level["frames"])
            assert trace["frames"][-1]["engine_state"] == "WIN"
            assert file_hash(replay / level["frames"]) == file_hash(base / "stage7" / level["frames"])
            nclick = 0
            for code, solo, continuous in zip(actions, trace["frames"][1:], trace["campaign_frames"], strict=True):
                expected = {"id": action_kind(code), "data": {}}
                if expected["id"] == 6:
                    x, y = decode_click(code)
                    expected["data"] = {"x": x, "y": y}
                    nclick += 1
                assert solo["arc_input"] == continuous["arc_input"] == expected
            clicks += nclick
            click_paths += bool(nclick)
            lengths.append(len(actions))
        assert {c["variant"] for c in fresh["campaigns"] if c["status"] == c["reset"] == "passed"} == set("ABC")
        assert clicks > 0
    return dict(levels=len(starts), winning_paths_with_clicks=click_paths, coordinate_clicks=clicks,
                path_length_range=[min(lengths), max(lengths)], initial_candidate_range=[min(branches), max(branches)],
                campaigns_won_and_reset=3)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for game_id in sys.argv[1:] or ("r11l", "cd82", "vc33", "ar25"):
        print(json.dumps({game_id: verify(root, game_id)}), flush=True)
