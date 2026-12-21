"""Matched expert-state evaluation, pixel-only ablation and autonomous strict endgames."""
import hashlib
import sys
import time
from balanced_data import ROOT as HERE, OLD
from prepare_pairs import PRESET, PATHS, prefix, hx, move, read, records, write
from policy import load, torch, PeftModel
from two_stage import ACT_SYSTEM, actor_text, chat, emit, get_grammar
from mixed_env import observation
from probes import delta


def evaluate(stage):
    assert torch.cuda.device_count() == 1 and "5090" in torch.cuda.get_device_name(0)
    start = time.monotonic()
    cases = read(OLD / "test.json")
    notes = {r["key"]: r["rule"] for r in records(PRESET / "data/rule_targets.jsonl")}
    tok, model = load("sft" if stage == "sft" else "base")
    if stage in ("pair", "balanced"):
        adapter = OLD / "sft_pair_adapter" if stage == "pair" else HERE / "sft_balanced_adapter"
        model = PeftModel.from_pretrained(model, adapter).eval()
    grammar = get_grammar(tok)
    def decode(items):
        prompts = [chat(tok, ACT_SYSTEM, actor_text(notes[r["key"]], obs)) for r, obs, legal in items]
        replies = emit(tok, model, prompts, 32, False, grammar, [legal for r, obs, legal in items])
        return [grammar.by_text[v["text"]] for v in replies]

    preds = {}
    for off in range(0, len(cases), 4):
        group = cases[off:off+4]
        firsts = decode([(r,r["first"]["obs"],r["first"]["legal"]) for r in group])
        for r, action in zip(group, firsts, strict=True):
            second = r["second"]
            stale = second["obs"].split("\n",1)[0] + "\n" + r["first"]["obs"].split("\n",1)[1]
            assert stale != second["obs"]
            # Same batch padding and identical non-board inputs in both conditions.
            items = [(r, text, second["legal"]) for text in (second["obs"], stale, stale, second["obs"])]
            live, old, old_copy, live_copy = decode(items)
            sig = hashlib.sha256(("|".join([r["first"]["obs"],second["obs"],stale,notes[r["key"]]])).encode()).hexdigest()
            pred = dict(id=r["id"],key=r["key"],bucket=r["bucket"],step=r["step"],a=r["a"],b=r["b"],
                        first=action, live=live, stale=old, duplicate_ok=live==live_copy and old==old_copy,
                        input_hash=sig)
            if r["bucket"].startswith("panel_"):
                eng, before, index = prefix(r["key"], r["step"])
                assert hx(before) == r["first"]["board"]
                pre = before.copy()
                after, state = move(eng, index, action)
                second_action = None
                if state == "NOT_FINISHED":
                    hist = PATHS[r["key"]]["actions"][:r["step"]] + [action]
                    legal = list(eng._available_actions)
                    obs = observation(after, legal, hist, delta(pre, after) + " Status: " + state)
                    # If our first action equals the expert's, use the very same decoded live decision.
                    if action == r["a"]:
                        assert obs == second["obs"] and hx(after)==second["board"]
                        second_action = live
                    else:
                        second_action, = decode([(r,obs,legal)])
                    _, state = move(eng, index, second_action)
                pred.update(auto_second=second_action, auto_state=state,auto_win=state=="WIN")
                for field, selected in (("live_win",live),("stale_win",old)):
                    eng, grid, index = prefix(r["key"],r["step"]+1)
                    assert hx(grid)==second["board"]
                    _, end = move(eng,index,selected)
                    pred[field]=end=="WIN"
            preds[r["id"]] = pred
        if off % 40 == 0:
            print("Evaluated",stage,off+len(group),"of",len(cases),flush=True)
    assert len(preds)==len(cases)
    write(HERE/(stage+"-predictions.json"),preds)
    write(HERE/(stage+"-resources.json"),dict(seconds=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,gpu=torch.cuda.get_device_name()))
    print("Evaluation complete",stage,len(cases),flush=True)

if __name__=="__main__":
    stage,=sys.argv[1:]
    assert stage in ("sft","pair","balanced")
    evaluate(stage)
