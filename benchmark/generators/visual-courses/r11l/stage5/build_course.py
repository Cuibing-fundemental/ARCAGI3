"""Define the next two court puzzles using the pilot's native shape families."""
from pathlib import Path

from pipeline_new.common import load_module


def group(key, handles, target):
    return {"key": key, "handles": handles, "target": target}


def build(first):
    art = load_module(Path(__file__).resolve().parents[1] / "stage4/build_art.py")
    exchange = art.build_level({
        "id": "single-vacancy",
        "action_limit": 10,
        "snap": True,
        "anchors": [[20, 8], [8, 32], [56, 20], [32, 56], [44, 44], [32, 20]],
        "groups": [
            group("cyan", [[20, 8], [8, 32]], [44, 20]),
            group("amber", [[56, 20], [32, 56], [44, 44]], [24, 28]),
        ],
    })
    chain = art.build_level({
        "id": "three-way-relay",
        "action_limit": 12,
        "snap": True,
        "anchors": [[8, 8], [8, 32], [56, 20], [32, 56], [44, 44], [20, 20], [56, 56]],
        "groups": [
            group("cyan", [[8, 8], [8, 32]], [56, 38]),
            group("amber", [[56, 20], [32, 56]], [8, 20]),
            group("green", [[44, 44], [20, 20]], [26, 38]),
        ],
    })
    return {"title": "R11L Visual Course - Counterweight Courts", "levels": [first, exchange, chain]}
