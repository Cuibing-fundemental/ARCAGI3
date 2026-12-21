from pathlib import Path
from pipeline_new.common import load_module, read_json
from pipeline_new.game_base import transition_outcome
root = Path(".local/visual-sets")
for name in ("cd82", "vc33"):
    game = load_module(Path(".local/visual-courses") / name / "stage2/game.py").create_game()
    for group in read_json(root / name / "sets.json")["sets"]:
        rows = read_json(root / name / f"verified-{group['id']}.json")["levels"]
        metrics = []
        for level, evidence in zip(group["levels"], rows, strict=True):
            state = game.initial_game(level, 0)
            rules = []
            for action in evidence["actions"]:
                outcome = transition_outcome(game, state, action)
                rules.extend(outcome.events)
                state = outcome.state
            assert game.is_goal(state)
            assert len(evidence["frame_hashes"]) == len(evidence["actions"]) + 1
            if name == "cd82":
                assert "select_ink" in rules and "stamp_panel" in rules
                if level["detail_enabled"]:
                    assert "fine_stencil" in rules
                metrics.append((rules.count("stamp_panel"), rules.count("fine_stencil")))
            else:
                assert "transfer_volume" in rules
                metrics.append((rules.count("transfer_volume"), rules.count("swap_tokens")))
        print(name, group["id"], metrics)
