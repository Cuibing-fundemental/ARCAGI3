"""Check equally short direct-pointer paths for the two new mirror boards."""
from pathlib import Path

from pipeline_new.actions import action_kind, read_actions
from pipeline_new.common import load_module, read_json, write_json
from pipeline_new.game_base import checked_search_actions, transition_outcome
from pipeline_new.runtime import load_adapter, load_game


HERE = Path(__file__).resolve().parent
verification = load_module(HERE.parent / "r11l/verify_course.py")


def direct_path(domain, level, actions):
    state = domain.initial_game(level, 0)
    direct = []
    for action in actions:
        if action == 5:
            wanted = transition_outcome(domain, state, action).state.selected
            action = next(click for click in checked_search_actions(domain, state)
                          if action_kind(click) == 6
                          and transition_outcome(domain, state, click).state.selected == wanted)
        direct.append(action)
        state = transition_outcome(domain, state, action).state
    return direct


def main():
    ctx = verification.context("ar25", 7)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    rows = []
    for level in read_json(HERE / "stage5/course.json")["levels"][1:]:
        shortest = read_actions(HERE / "stage6" / (level["id"] + ".bin"))
        actions = direct_path(domain, level, shortest)
        record = verification.replay(level, domain, adapter, actions)
        native = [frame["arc_input"] for frame in record.pop("frames")[1:]]
        if not any(item["id"] == 6 for item in native):
            raise ValueError(f"{level['id']} must exercise a genuine pointer input.")
        rows.append({**record, "native_actions": native})
        print(f"{level['id']}: {record['click_count']} direct pointer actions and native WIN.", flush=True)
    write_json(HERE / "stage7/direct_pointer_checks.json", {"status": "passed", "levels": rows})


if __name__ == "__main__":
    main()
