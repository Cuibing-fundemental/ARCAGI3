"""Run the VC33 v6 visual checks, native search and replay without a model API."""
import argparse
from pathlib import Path
import shutil

from pipeline_new.actions import WIDE_ACTION_ENCODING, decode_click, encode_click, write_actions
from pipeline_new.common import ROOT, digest, file_hash, load_module, read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.reference_contract import compare_frame
from pipeline_new.runtime import audit_search_actions, checked_action, checked_game, engine_view, load_adapter, load_game, validate
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications

import author_contract
import extract_source


PILOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter" / "environment_files" / "official" / "vc33" / "5430563c"


def context(stage):
    work = PILOT / f"stage{stage}"
    work.mkdir(parents=True, exist_ok=True)
    ctx = {
        "stage": stage, "game_id": "vc33", "work": str(work),
        "inputs": {str(number): str(PILOT / f"stage{number}") for number in range(1, stage)},
        "require_course_visual": True, "require_search_actions": True, "require_traced_game": True,
        "require_visual_assets": True, "require_reference_contract": True, "reference_preview": False,
    }
    if stage == 1:
        ctx["source_root"] = str(SOURCE)
    return ctx


def stage1():
    from arcengine import ActionInput, GameAction

    stage = Path(context(1)["work"])
    extract_source.main(SOURCE / "vc33.py")
    write_json(stage / "visual_probe.json", {
        "module": "vc33.py", "factory": "Vc33",
        "action": {"id": 6, "data": {"x": 61, "y": 33}},
        "purpose": "Click the lower blue transfer to move the yellow token two native pixels left with its expanding white reservoir.",
        "region": [36, 40, 56, 52],
    })
    result = validate(context(1))
    write_json(stage / "check_result.json", {**result, "source_sha256": file_hash(SOURCE / "vc33.py")})
    source = load_module(SOURCE / "vc33.py")
    arc = source.Vc33()
    arc.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    before = arc.current_level.get_sprites_by_tag("0016uciqlhjlom")[0].x
    alternate = {"id": 6, "data": {"x": 60, "y": 24}}
    native = arc.perform_action(ActionInput(id=GameAction.ACTION6, data=alternate["data"]), raw=True)
    after = arc.current_level.get_sprites_by_tag("0016uciqlhjlom")[0].x
    if after - before != 2 or arc.level_index != 0:
        raise ValueError("The independent upper-button probe must reverse the token motion")
    write_json(stage / "alternate_probe_expected.json",
               {"action": alternate, "pixels": native.frame[-1].tolist(), "token_dx": after - before})
    print("Stage 1 source extraction and native visual capture passed.", flush=True)


def reference_checks():
    stage1()
    stage2 = Path(context(2)["work"])
    stage3 = Path(context(3)["work"])
    author_contract.run()
    stage2_result = validate(context(2))
    write_json(stage2 / "check_result.json", stage2_result)
    print("Stage 2 common map schema and rule evidence passed.", flush=True)
    shutil.copyfile(PILOT / "stage1" / "visual_assets.json", stage3 / "visual_assets.json")
    result = validate(context(3))
    level = read_json(stage2 / "visual_probe_map.json")
    ctx = context(7)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    initial = domain.initial_game(level, 0)
    start_token = initial.token_position(initial.tokens[0])
    observed = {}
    for name, raw in [
        ("transfer_to_token", read_json(PILOT / "stage1" / "visual_probe_expected.json")),
        ("transfer_from_token", read_json(PILOT / "stage1" / "alternate_probe_expected.json")),
    ]:
        arc = checked_game(adapter, domain, [level], 0)
        data = raw["action"]["data"]
        action = encode_click(data["x"], data["y"])
        state = transition_outcome(domain, initial, action).state
        token = state.token_position(state.tokens[0])
        delta = token[0] - start_token[0]
        if abs(delta) != 2:
            raise ValueError("The source comparison must exercise token movement")
        frame = checked_action(arc, adapter, domain, state, action)
        compare_frame(frame["pixels"], raw["after"] if "after" in raw else raw["pixels"], name)
        observed[name] = {**frame, "token_dx": delta}
    write_json(stage3 / "visual_probe_observed.json", observed)
    write_json(stage3 / "check_result.json", {**result, "independent_alternate_frame": {
        "action": observed["transfer_from_token"]["arc_input"], "differing_pixels": 0,
        "token_dx": observed["transfer_from_token"]["token_dx"],
        "frame_hash": digest(observed["transfer_from_token"]["pixels"]),
    }})
    print(f"Stage 3 full-frame parity passed. Changed probe-region pixels: {result['region_changed_pixels']}.", flush=True)
    return domain, adapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    domain, adapter = reference_checks()
    if not args.reference_only:
        from build_original import build_and_replay
        build_and_replay(domain, adapter)


if __name__ == "__main__":
    main()

