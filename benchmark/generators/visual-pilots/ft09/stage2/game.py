"""Finite click puzzle over colored cells and local stencil clues."""
from dataclasses import dataclass, replace

from pipeline_new.game_base import GameStatus, StateBase, TracedGameBase, TransitionOutcome, decode_click, encode_click


BASE_RULES = ("cycle-ink", "spend-move", "match-stencils", "run-out")
STENCIL = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


@dataclass(frozen=True)
class State(StateBase):
    inks: tuple[int, ...]
    remaining: int
    result: GameStatus
    flash: bool
    palette: tuple[int, ...]
    influences: tuple[tuple[int, ...], ...]
    checks: tuple[tuple[int, int, bool], ...]
    screen_cells: tuple[tuple[int, int, int, int], ...]
    screen_clues: tuple[tuple[int, int, int, int], ...]
    flash_panel: bool

    def to_json(self):
        return {"inks": self.inks_as_list, "remaining": self.remaining, "result": self.result.value, "flash": self.flash}

    @property
    def inks_as_list(self):
        return list(self.inks)


def hit_index(boxes, x, y):
    return next((i for i, (left, top, right, bottom) in enumerate(boxes)
                 if left <= x < right and top <= y < bottom), None)


def boxes(positions, view, size):
    scale = min(64 // view["width"], 64 // view["height"])
    left = (64 - view["width"] * scale) // 2
    top = (64 - view["height"] * scale) // 2
    return tuple(((point[0] - view["x"]) * scale + left, (point[1] - view["y"]) * scale + top,
                  (point[0] + size - view["x"]) * scale + left, (point[1] + size - view["y"]) * scale + top)
                 for point in positions)


class Game(TracedGameBase):
    deterministic = True
    complete_finite_model = True
    coordinate_clicks = True
    search_actions_complete = True

    def initial_game(self, level, seed):
        cells = level["cells"]
        positions = {tuple(cell["at"]): index for index, cell in enumerate(cells)}
        influences = []
        for index, cell in enumerate(cells):
            x, y = cell["at"]
            targets = tuple(positions[(x + 4 * dx, y + 4 * dy)] for dx, dy in cell["links"]
                            if (x + 4 * dx, y + 4 * dy) in positions)
            influences.append((index, *targets))
        checks = []
        for clue in level["clues"]:
            x, y = clue["at"]
            for (dx, dy), match in zip(STENCIL, clue["matches"], strict=True):
                target = (x + 4 * dx, y + 4 * dy)
                if target in positions:
                    checks.append((positions[target], clue["ink"], match))
        inks = tuple(cell["ink"] for cell in cells)
        result = GameStatus.WON if all((inks[i] == color) == match for i, color, match in checks) else GameStatus.RUNNING
        return State(inks, level["budget"], result, False, tuple(level["palette"]), tuple(influences), tuple(checks),
                     boxes(positions, level["view"], 3), boxes((clue["at"] for clue in level["clues"]), level["view"], 3),
                     bool(level["flash_panels"]))

    def get_actions(self, state):
        return (6,) if state.result == GameStatus.RUNNING else ()

    def search_actions(self, state):
        if state.result != GameStatus.RUNNING:
            return ()
        actions = [encode_click(left, top) for left, top, _, _ in state.screen_cells]
        # Clue clicks and blank clicks are normally identical. A flash panel
        # distinguishes them, so keep one representative from each category.
        if state.flash_panel:
            left, top, _, _ = state.screen_clues[0]
            actions.append(encode_click(left, top))
        actions.append(encode_click(63, 63))
        return tuple(actions)

    def get_status(self, state):
        return state.result

    def resolve_transition(self, state, action):
        x, y = decode_click(action)
        index = hit_index(state.screen_cells, x, y)
        if index is None:
            if state.flash_panel and hit_index(state.screen_clues, x, y) is None:
                return TransitionOutcome(replace(state, flash=True), ("flash-guide",))
            return TransitionOutcome(state, ())
        inks = list(state.inks)
        affected = state.influences[index]
        for cell_index in affected:
            inks[cell_index] = state.palette[(state.palette.index(inks[cell_index]) + 1) % len(state.palette)]
        events = ("cycle-ink", "cycle-linked") if len(affected) > 1 else ("cycle-ink",)
        if all((inks[i] == color) == match for i, color, match in state.checks):
            return TransitionOutcome(replace(state, inks=tuple(inks), result=GameStatus.WON), (*events, "match-stencils"))
        remaining = state.remaining - 1
        events += ("spend-move",)
        if not remaining:
            return TransitionOutcome(replace(state, inks=tuple(inks), remaining=0, result=GameStatus.LOST), (*events, "run-out"))
        return TransitionOutcome(replace(state, inks=tuple(inks), remaining=remaining), events)

    def exposed_rules(self, level):
        return (*BASE_RULES,
                *(("cycle-linked",) if any(cell["links"] for cell in level["cells"]) else ()),
                *(("flash-guide",) if level["flash_panels"] else ()))

    def validate_level(self, level):
        view = level["view"]
        palette = level["palette"]
        pieces = [*level["cells"], *level["clues"]]
        locations = [tuple(piece["at"]) for piece in pieces]
        if any(piece["ink"] not in palette for piece in pieces):
            return ["Every active color must appear in the cycle"]
        if any(not (view["x"] <= x <= view["x"] + view["width"] - 3
                    and view["y"] <= y <= view["y"] + view["height"] - 3)
               for x, y in locations):
            return ["Pieces must fit within the camera"]
        if len(locations) != len(set(locations)) or any(x == view["x"] + view["width"] - 3
                and y == view["y"] + view["height"] - 3 for x, y in locations):
            return ["Reserve the bottom-right pixel and use distinct piece positions"]
        if any(abs(x - tx) < 3 and abs(y - ty) < 3 for j, (x, y) in enumerate(locations)
               for tx, ty in locations[:j]):
            return ["Active tiles and clues cannot overlap"]
        cells = {tuple(cell["at"]) for cell in level["cells"]}
        if any(not any((x + 4 * dx, y + 4 * dy) in cells for dx, dy in STENCIL)
               for x, y in (clue["at"] for clue in level["clues"])):
            return ["Each clue needs an active neighbor"]
        return []


def create_game():
    return Game()
