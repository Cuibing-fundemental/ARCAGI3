"""Author two successively deeper reservoir puzzles in the existing VC33 map format."""
from copy import deepcopy

from author_contract import bridge, target, token


GAME_ID = "vc33"
TITLE = "VC33 · Confluence Bridges"
REQUIRED = {"transfer_volume", "swap_tokens", "match_goals"}


def build(base, identifier, lengths, green_carrier, green_y, yellow_y, limit):
    level = deepcopy(base)
    level["id"] = identifier
    for column, length in zip(level["columns"], lengths):
        column["length"] = length
    level["tokens"] = [token(11, 0, 3), token(14, green_carrier, 3)]
    level["targets"] = [target(14, 0, green_y, [0], layer=2),
                        target(11, 30, yellow_y, [2], layer=2)]
    level["controls"].append(bridge(20, 12, 1, 2))
    level["move_limit"] = limit
    return level


def author(base):
    relay = build(base, "staggered-relay", (4, 14, 10), 1, 25, 17, 26)
    exchange = build(base, "counterflow-exchange", (4, 10, 14), 2, 21, 19, 30)
    notes = [
        {"id": base["id"], "design": "The unchanged Confluence Lock pilot aligns the first bridge and trades two tokens."},
        {"id": relay["id"], "design": "Yellow must cross both bridges to reach the far wall. Different alignment heights require moving liquid back between reservoirs after the first exchange."},
        {"id": exchange["id"], "design": "Tokens start at opposite ends. Use the initially empty middle carrier as a relay, exchange the tokens, then rebalance again to meet both fixed wall marks."},
    ]
    return [base, relay, exchange], notes, [REQUIRED, REQUIRED, REQUIRED]
