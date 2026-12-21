"""Author the original single-level VC33 pilot and run native verification."""
from pipeline_new.actions import WIDE_ACTION_ENCODING, decode_click, encode_click, write_actions
from pipeline_new.common import file_hash, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.runtime import audit_search_actions, checked_action, checked_game, engine_view
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications

from author_contract import ROOT, board, bridge, column, target, token, transfer, wall


LEVEL_ID = "confluence-lock"
REQUIRED = {"transfer_volume", "swap_tokens", "match_goals"}


def author():
    level = board(
        LEVEL_ID,
        [0, 2],
        dict(x=0, y=0, width=32, height=32, background=3, letter_box=4),
        [column(2, 8, 32, 4, 20), column(12, 8, 32, 14, 22), column(22, 8, 32, 10, 22)],
        [token(11, 0, 3), token(14, 1, 3)],
        [target(14, 0, 17, [0], layer=2), target(11, 20, 21, [1, 2], layer=2)],
        [transfer(8, 30, 1, 0), transfer(12, 30, 0, 1),
         transfer(18, 30, 2, 1), transfer(22, 30, 1, 2), bridge(10, 14, 0, 1)],
        [wall(0, 11, 2, 21), wall(10, 10, 2, 22), wall(20, 9, 2, 23), wall(30, 12, 2, 20)],
        24,
    )
    write_json(ROOT / "stage4" / "design.json", {
        "level_id": LEVEL_ID, "title": "Confluence Lock",
        "physical_design": "Three white reservoirs are divided by dark walls. Each blue button fills the reservoir it sits on using its neighbor. The visible divider bridge enables an exchange when both adjacent white fronts rise or fall to its fixed lower edge.",
        "discovery": [
            "The yellow and green tokens initially sit away from their matching wall marks.",
            "Independent transfers reveal that tokens ride the upstream white fronts.",
            "The first two reservoirs together need additional length from the third reservoir to reach bridge alignment.",
            "The bridge changes hue and gains side marks when available. Exchanging then adjusting the fronts lets both token colors match.",
        ],
        "mandatory_mechanics": sorted(REQUIRED),
        "source_reuse": "Only MIT-licensed role motifs and ordinary native camera geometry are used. The arrangement and puzzle are original.",
    })
    write_json(ROOT / "stage5" / "level.json", level)
    return level


def build_and_replay(domain, adapter):
    from arcengine import ActionInput, GameAction
    from run_pilot import context

    for stage in range(4, 8):
        context(stage)
    level = author()
    maps = specifications(context(2))[2]
    maps.validate(level)
    if errors := domain.validate_level(level):
        raise ValueError(errors)
    initial = domain.initial_game(level, 0)
    if domain.is_terminal(initial) or initial.bridge_feedback:
        raise ValueError("The pilot must start before the bridge discovery")
    write_json(ROOT / "stage5" / "check_result.json", {
        "status": "passed", "scope": "same_v6_map_schema", "level_id": LEVEL_ID,
        "level_sha256": file_hash(ROOT / "stage5" / "level.json"),
    })
    result = prefix_bfs(domain, level, seed=0, max_seconds=90, max_expansions=100000)
    actions = result.pop("actions")
    if result["status"] != "candidate" or not actions:
        raise ValueError(f"Native click search failed: {result}")
    points = [decode_click(action) for action in actions]
    path = ROOT / "stage6" / "solution.bin"
    write_actions(path, actions, wide=True)
    write_json(ROOT / "stage6" / "search_results.json", {
        **result, "action_count": len(actions), "action_encoding": WIDE_ACTION_ENCODING,
        "actions_file": path.name, "level_id": LEVEL_ID, "path_sha256": file_hash(path),
    })

    arc = checked_game(adapter, domain, [level], 0)
    reset_input = ActionInput(id=GameAction.RESET)
    reset = arc.perform_action(reset_input, raw=True)
    first = engine_view(arc, adapter, domain, reset)
    frames = [{**first, "arc_input": {"id": 0, "data": {}}}]
    state = initial
    click_audits = []
    events = set()
    evidence = []
    for index, action in enumerate(actions):
        click_audits.append({"before_step": index + 1, **audit_search_actions(domain, state)})
        outcome = transition_outcome(domain, state, action)
        events.update(outcome.events)
        state = outcome.state
        evidence.append({"step": index + 1, "events": list(outcome.events),
                         "surfaces": [state.surface(i) for i in range(len(state.columns))],
                         "carriers": [token.carrier for token in state.tokens],
                         "bridges_ready": [state.bridge_ready(control) for control in state.controls if control.kind == "bridge"]})
        frames.append(checked_action(arc, adapter, domain, state, action))
    if not REQUIRED <= events:
        raise ValueError("The winning path must discover transfer, bridge exchange and wall matching")
    if frames[-1]["engine_state"] != "WIN" or arc._score != 1 or not domain.is_goal(state):
        raise ValueError("Real ARC replay failed to win the pilot")
    final = arc.perform_action(reset_input, raw=True)
    if engine_view(arc, adapter, domain, final) != first:
        raise ValueError("Native RESET must restore the exact opening frame and state")
    arbitrary_click = encode_click(63, 0)
    if arbitrary_click in domain.search_actions(initial):
        raise ValueError("Diagnostic click should be outside the chosen representatives")
    miss = transition_outcome(domain, initial, arbitrary_click)
    if miss.events != ("spend_step",) or miss.state.lengths != initial.lengths:
        raise ValueError("A background click must consume one move without changing the reservoirs")
    miss_frame = checked_action(arc, adapter, domain, miss.state, arbitrary_click)
    write_json(ROOT / "stage7" / "replay_results.json", {
        "status": "passed", "level_id": LEVEL_ID, "level_count": 1,
        "engine_state": "WIN", "reset": "passed", "action_count": len(actions),
        "actions_stage": 6, "actions_file": path.name, "action_encoding": WIDE_ACTION_ENCODING,
        "model_api_requests": 0, "events": sorted(events), "click_audits": click_audits,
        "winning_path_evidence": evidence, "frames": frames,
        "non_representative_click": {"arc_input": miss_frame["arc_input"], "events": list(miss.events)},
    })
    print(f"Original pilot: {len(points)} real ARC clicks to WIN, RESET restored the opening. {points}", flush=True)

