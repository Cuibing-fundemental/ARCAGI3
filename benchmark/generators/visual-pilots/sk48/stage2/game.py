"""Pure mechanics for the rail and color-pattern workshop."""
from dataclasses import dataclass, replace

from pipeline_new.game_base import GameStatus, StateBase, TracedGameBase, TransitionOutcome, decode_click, encode_click


STEP = 6
DIRECTIONS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
HEADINGS = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}
RULES = ("move_budget", "grow", "shrink", "shift", "push", "match", "undo", "select")


def advance(point, direction, distance=STEP):
    return tuple(a + b * distance for a, b in zip(point, direction, strict=True))


@dataclass(frozen=True)
class Rail:
    origin: tuple
    rotation: int
    length: int

    @property
    def heading(self):
        return HEADINGS[self.rotation]

    @property
    def cells(self):
        return tuple(advance(self.origin, self.heading, STEP * index) for index in range(self.length))


@dataclass(frozen=True)
class State(StateBase):
    rails: tuple
    tokens: tuple
    selected: int
    remaining: int
    bounds: tuple
    stops: tuple
    tracks: tuple
    targets: tuple
    selection_boxes: tuple
    undo_enabled: bool
    history: tuple = ()
    status: GameStatus = GameStatus.RUNNING

    def to_json(self):
        return {
            "rails": [[*r.origin, r.rotation, r.length] for r in self.rails],
            "tokens": [list(t) for t in self.tokens],
            "selected": self.selected, "remaining": self.remaining,
            "bounds": list(self.bounds),
            "stops": [list(p) for p in self.stops],
            "tracks": [list(box) for box in self.tracks],
            "targets": [list(sequence) for sequence in self.targets],
            "selection_boxes": [[list(box) for box in group] for group in self.selection_boxes],
            "undo_enabled": self.undo_enabled,
            "history": [{"rails": [[*r.origin, r.rotation, r.length] for r in row],
                         "tokens": [list(t) for t in tokens]} for row, tokens in self.history],
            "status": self.status.value,
        }


def inside(point, box):
    x, y = point
    left, top, width, height = box
    return left <= x < left + width and top <= y < top + height


def sequence(state, rail_index):
    colors = {(x, y): color for x, y, color in state.tokens}
    return tuple(colors[cell] for cell in state.rails[rail_index].cells if cell in colors)


def blocked(state, point):
    return not inside(point, state.bounds) or point in state.stops


def hit(state, point):
    for index, (rail, boxes) in enumerate(zip(state.rails, state.selection_boxes, strict=True)):
        if any(inside(point, box) for box in (rail.origin + (6, 6), *boxes)):
            return index
    return None


def move_tokens(state, rail_index, cells, direction, allow_pinned):
    original = {(x, y): color for x, y, color in state.tokens}
    tokens = dict(original)
    rails = [cell for index, rail in enumerate(state.rails) if index != rail_index
             for cell in rail.cells]
    if any(cell in rails for cell in cells):
        return None
    # Leading cells move first. Adjacent markers slide as a contiguous group.
    dx, dy = direction
    ordered = sorted(cells, key=lambda point: -(point[0] * dx + point[1] * dy))
    for point in ordered:
        if point not in tokens or point not in original:
            continue
        tail = point
        run = [tail]
        while (tail := advance(tail, direction)) in tokens:
            run.append(tail)
        if blocked(state, tail) or tail in rails:
            if allow_pinned:
                continue
            return None
        for marker in reversed(run):
            tokens[advance(marker, direction)] = tokens.pop(marker)
    return tuple(sorted((*point, color) for point, color in tokens.items()))


class Game(TracedGameBase[State]):
    complete_finite_model = True
    coordinate_clicks = True
    search_actions_complete = True

    def initial_game(self, level, seed):
        rails = tuple(Rail(tuple(r["origin"]), r["rotation"], r["length"]) for r in level["rails"])
        return State(rails, tuple(sorted(tuple(t) for t in level["tokens"])), 0, level["limit"],
                     tuple(level["bounds"]), tuple(map(tuple, level["stops"])),
                     tuple(map(tuple, level["tracks"])), tuple(tuple(r["target"]) for r in level["rails"]),
                     tuple((tuple(r["template"]["origin"]) + (6, 6),) for r in level["rails"]),
                     level["undo"])

    def get_actions(self, state):
        if state.status != GameStatus.RUNNING:
            return ()
        return (1, 2, 3, 4, 6, 7) if state.undo_enabled else (1, 2, 3, 4, 6)

    def search_actions(self, state):
        if state.status != GameStatus.RUNNING:
            return ()
        clicks = {}
        # The only pixel-dependent effect is the identity of the first hit.
        for index, (rail, boxes) in enumerate(zip(state.rails, state.selection_boxes, strict=True)):
            for left, top, width, height in (rail.origin + (6, 6), *boxes):
                for y in range(top, min(top + height, 64)):
                    for x in range(left, min(left + width, 64)):
                        if 0 <= x and 0 <= y and hit(state, (x, y)) == index:
                            clicks.setdefault(index, encode_click(x, y))
        miss = next((encode_click(x, y) for y in range(64) for x in range(64)
                     if hit(state, (x, y)) in (None, state.selected)), None)
        actions = [1, 2, 3, 4]
        actions.extend(click for index, click in clicks.items() if index != state.selected)
        if miss is not None:
            actions.append(miss)
        if state.undo_enabled:
            actions.append(7)
        return tuple(actions)

    def resolve_transition(self, state, action):
        if action >= 4096:
            selected = hit(state, decode_click(action))
            if selected is None or selected == state.selected:
                return TransitionOutcome(state, ())
            return TransitionOutcome(replace(state, selected=selected), ("select",))
        if action == 7:
            if not state.history:
                return TransitionOutcome(state, ())
            rails, tokens = state.history[-1]
            return TransitionOutcome(replace(state, rails=rails, tokens=tokens,
                                             history=state.history[:-1]), ("undo",))

        index = state.selected
        rail = state.rails[index]
        direction = DIRECTIONS[action]
        opposite = tuple(-axis for axis in rail.heading)
        events = ["move_budget"]
        updated = None
        if direction == rail.heading:
            destination = advance(rail.cells[-1], direction)
            if not blocked(state, destination):
                updated = replace(rail, length=rail.length + 1)
                moves = rail.cells[1:] + (destination,)
                mechanism = "grow"
        elif direction == opposite:
            if rail.length > 1:
                updated = replace(rail, length=rail.length - 1)
                moves = updated.cells
                mechanism = "shrink"
        else:
            midpoint = advance(advance(rail.origin, (1, 1), 2), direction, STEP // 2)
            if any(inside(midpoint, track) for track in state.tracks):
                updated = replace(rail, origin=advance(rail.origin, direction))
                moves = updated.cells
                mechanism = "shift"

        following = replace(state, remaining=state.remaining - 1)
        if updated is not None:
            positions = move_tokens(state, index, moves, direction, mechanism != "shift")
            if positions is not None and all(cell not in state.stops for cell in updated.cells):
                rails = state.rails[:index] + (updated,) + state.rails[index + 1:]
                history = state.history + ((state.rails, state.tokens),) if state.undo_enabled else ()
                following = replace(following, rails=rails, tokens=positions, history=history)
                events.append(mechanism)
                if positions != state.tokens:
                    events.append("push")
                if all(sequence(following, i)[:len(target)] == target
                       for i, target in enumerate(following.targets)):
                    return TransitionOutcome(replace(following, status=GameStatus.WON), (*events, "match"))
        if not following.remaining:
            following = replace(following, status=GameStatus.LOST)
        return TransitionOutcome(following, tuple(events))

    def get_status(self, state):
        return state.status

    def exposed_rules(self, level):
        result = list(RULES[:6])
        if level["undo"]:
            result.append("undo")
        if len(level["rails"]) > 1:
            result.append("select")
        return tuple(result)

    def validate_level(self, level):
        state = self.initial_game(level, 0)
        if not state.rails:
            return ["A board needs at least one rail"]
        if any(not target for target in state.targets):
            return ["Every rail needs a nonempty target"]
        if any(not inside(token[:2], state.bounds) for token in state.tokens):
            return ["Tokens must be inside the operating area"]
        return []


def create_game():
    return Game()
