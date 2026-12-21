"""Cache observable transitions from the project's verified expert paths."""
from pathlib import Path
import json
import sys
import multiprocessing as mp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rule-evaluation"))
import build as b


def replay(task):
    source, game = task
    dst = HERE / "cache" / f"{source}-{game}.npz"
    records, frames = [], []
    for split, key, engine, grid, actions, hashes in b.snapshots(source, game):
        idx = engine.level_index
        assert actions
        for t, action in enumerate(actions):
            assert grid.shape == (64, 64)
            if hashes:
                assert b.digest(grid) == hashes[t]
            frames.append(grid.astype(np.uint8).copy())
            grid, status = b.run_step(engine, action, source, idx)
            won = t == len(actions)-1
            assert status == ("advance" if won else "running"), (key, t, status)
            records.append([key, split, t, action, b.digest(frames[-1]), status])
        if hashes:
            assert b.digest(grid) == hashes[-1]
    np.savez_compressed(dst, frames=np.stack(frames), meta=json.dumps(records))
    return source, game, len(records), len(set(r[0] for r in records))


if __name__ == "__main__":
    (HERE / "cache").mkdir(exist_ok=True)
    tasks = [(s, p.name) for s in ["official", "custom"] for p in sorted((b.ENVS / s).iterdir()) if p.is_dir()]
    with mp.get_context("fork").Pool(4, maxtasksperchild=1) as pool:
        for info in pool.imap_unordered(replay, tasks):
            print(*info, flush=True)
