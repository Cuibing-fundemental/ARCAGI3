"""Score a history-based control with the same inference constraints as the models."""
import sys
from pathlib import Path
from multiprocessing import get_context
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from play import Game, as_logits, save, summary
from world import keys


def rollout(item):
    key, n = item
    game = Game(key, tail=n, seed=4711)
    while game.status == "running":
        row = game.row()
        # Use only the available past. For a missing or unavailable last action,
        # use the same training-example retrieval policy as the nearest control.
        if game.e.history and game.e.history[-1] in row["options"].values():
            row["nearest"] = game.e.history[-1]
        logits = as_logits(row, "nearest", game.rng)
        game.move(row, logits, temperature=0.0, avoid=True)
    return game.record()


def run_repeat():
    out = HERE.parent / "runs/windows357/controls/repeat"
    out.mkdir(parents=True, exist_ok=True)
    for n in (3, 5, 7):
        with get_context("fork").Pool(4, maxtasksperchild=20) as workers:
            episodes = workers.map(rollout, [(k, n) for k in keys("test")], chunksize=3)
        save(out / f"test-tail{n}.json", episodes)
        print("Repeat control", n, {k: v["wins"] for k, v in summary(episodes).items()}, flush=True)


if __name__ == "__main__":
    run_repeat()
