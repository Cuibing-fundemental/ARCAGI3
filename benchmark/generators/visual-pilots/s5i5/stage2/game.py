"""Click-operated beam mechanisms and moving markers."""

from dataclasses import dataclass, replace
from hashlib import sha256
from json import dumps

from pipeline_new.game_base import (
    GameStatus, StateBase, TracedGameBase, TransitionOutcome, decode_click, encode_click,
)

TILE = 3
BASE_RULES = ("click_cost", "dock_payloads")


@dataclass(frozen=True)
class Beam:
    x: int
    y: int
    color: int
    direction: int
    length: int

    @property
    def width(self):
        return self.length * TILE if self.direction % 2 == 1 else TILE

    @property
    def height(self):
        return self.length * TILE if self.direction % 2 == 0 else TILE

    @property
    def pivot(self):
        return (self.x + self.width - TILE if self.direction == 3 else self.x,
                self.y + self.height - TILE if self.direction == 2 else self.y)

    def resized(self, length):
        ax, ay = self.pivot
        offset = (length - 1) * TILE
        return Beam(ax - offset if self.direction == 3 else ax,
                    ay - offset if self.direction == 2 else ay, self.color, self.direction, length)

    def rotated(self, pivot):
        x, y = rotated_origin(self.x, self.y, self.width, pivot)
        return Beam(x, y, self.color, (self.direction + 1) % 4, self.length)

    def intersects(self, other):
        return (self.x < other.x + other.width and other.x < self.x + self.width
                and self.y < other.y + other.height and other.y < self.y + self.height)


def rotated_origin(x, y, width, pivot):
    dx, dy = x - pivot[0], y - pivot[1]
    return pivot[0] + dy, pivot[1] - dx - (width - TILE)


@dataclass(frozen=True)
class Payload:
    x: int
    y: int
    angle: int = 0


@dataclass(frozen=True)
class State(StateBase):
    beams: tuple
    payloads: tuple
    parents: tuple
    carriers: tuple
    goals: tuple
    control_pixels: tuple
    static_key: str
    budget: int
    remaining: int

    def to_json(self):
        return {
            "beams": [[b.x, b.y, b.color, b.direction, b.length] for b in self.beams],
            "payloads": [[p.x, p.y, p.angle] for p in self.payloads],
            "map": self.static_key,
            "remaining": self.remaining,
        }


def control_entries(level):
    hits = {}
    for part in sorted(level["controls"], key=lambda item: item["kind"] != "rotate"):
        width, height = len(part["pixels"][0]), len(part["pixels"])
        horizontal = width > height
        half = (width if horizontal else height) // 2
        for row, pixels in enumerate(part["pixels"]):
            for col, value in enumerate(pixels):
                px, py = part["x"] + col, part["y"] + row
                if not (value >= 0 and 0 <= px < 64 and 0 <= py < 64):
                    continue
                offset = col if horizontal else row
                effect = 2 if part["kind"] == "rotate" else (offset > half) - (offset < half)
                if (px, py) not in hits:
                    hits[px, py] = (part["color"], effect) if effect else None
    return tuple((x, y, effect) for (x, y), effect in hits.items() if effect is not None)


def rotate_parts(beams, payloads, index, carriers, parents):
    beam = beams[index]
    pivot = beam.pivot
    beams[index] = beam.rotated(pivot)
    for pid, parent in enumerate(carriers):
        if parent == index:
            payload = payloads[pid]
            x, y = rotated_origin(payload.x, payload.y, TILE, pivot)
            payloads[pid] = Payload(x, y, (payload.angle + 90) % 360)
    for child, parent in enumerate(parents):
        if parent != index:
            continue
        child_beam = beams[child]
        target = child_beam.rotated(pivot)
        rotated_pivot = rotated_origin(*child_beam.pivot, TILE, pivot)
        rotate_parts(beams, payloads, child, carriers, parents)
        move_parts(beams, payloads, child, carriers, parents,
                   rotated_pivot[0] - beams[child].pivot[0], rotated_pivot[1] - beams[child].pivot[1])
        assert beams[child] == target


def move_parts(beams, payloads, index, carriers, parents, dx, dy):
    beam = beams[index]
    beams[index] = replace(beam, x=beam.x + dx, y=beam.y + dy)
    for pid, parent in enumerate(carriers):
        if index == parent:
            p = payloads[pid]
            payloads[pid] = replace(p, x=p.x + dx, y=p.y + dy)
    for child, parent in enumerate(parents):
        if parent == index:
            move_parts(beams, payloads, child, carriers, parents, dx, dy)


def update(state, effect):
    if effect is None:
        return state.beams, state.payloads, ()
    color, operation = effect
    beams, payloads = list(state.beams), list(state.payloads)
    moved = False
    for index, beam in enumerate(beams):
        if beam.color != color or beam.direction == -1:
            continue
        if operation == 2:
            moved = True
            parent = state.parents[index]
            turns = 1 if parent < 0 or (beam.direction + 1) % 4 != (beams[parent].direction + 2) % 4 else 2
            for _ in range(turns):
                rotate_parts(beams, payloads, index, state.carriers, state.parents)
        elif beam.length + operation >= 1:
            grown = beam.resized(beam.length + operation)
            dx, dy = ((0, TILE), (TILE, 0), (0, -TILE), (-TILE, 0))[beam.direction]
            move_parts(beams, payloads, index, state.carriers, state.parents, operation * dx, operation * dy)
            beams[index] = grown
            moved = True
    if any(beam.intersects(other) for i, beam in enumerate(beams) for other in beams[:i]):
        return state.beams, state.payloads, ("reject_collision",)
    if any(beam.x < -64 or beam.y < -64 or beam.x + beam.width > 128 or beam.y + beam.height > 128 for beam in beams):
        return state.beams, state.payloads, ("reject_collision",)
    return tuple(beams), tuple(payloads), (("rotate_set",) if operation == 2 else ("resize_set",)) if moved else ()


class Game(TracedGameBase[State]):
    coordinate_clicks = True
    search_actions_complete = True
    complete_finite_model = True

    def initial_game(self, level, seed):
        return State(
            tuple(Beam(b["x"], b["y"], b["color"], b["direction"], b["length"]) for b in level["beams"]),
            tuple(Payload(p["x"], p["y"]) for p in level["payloads"]),
            tuple(b["parent"] for b in level["beams"]), tuple(p["carrier"] for p in level["payloads"]),
            tuple((g["x"], g["y"]) for g in level["goals"]), control_entries(level),
            sha256(dumps(level, sort_keys=True).encode()).hexdigest(), level["budget"], level["budget"])

    def get_status(self, state):
        if all(any((item.x, item.y) == goal for item in state.payloads) for goal in state.goals):
            return GameStatus.WON
        return GameStatus.RUNNING if state.remaining else GameStatus.LOST

    def get_actions(self, state):
        return (6,) if self.get_status(state) == GameStatus.RUNNING else ()

    def search_actions(self, state):
        if not self.get_actions(state):
            return ()
        groups = {}
        for x, y, effect in state.control_pixels:
            groups.setdefault(effect, []).append((x, y))
        reps = []
        for points in groups.values():
            count = len(points)
            total_x = sum(x for x, _ in points)
            total_y = sum(y for _, y in points)
            x, y = min(points, key=lambda p: (count * p[0] - total_x) ** 2 + (count * p[1] - total_y) ** 2)
            reps.append(encode_click(x, y))
        occupied = {(x, y) for x, y, _ in state.control_pixels}
        for y in range(64):
            for x in range(64):
                if (x, y) not in occupied:
                    reps.append(encode_click(x, y))
                    return tuple(sorted(reps))
        return tuple(sorted(reps))

    def resolve_transition(self, state, action):
        x, y = decode_click(action)
        chosen = next((effect for px, py, effect in state.control_pixels if px == x and py == y), None)
        beams, payloads, events = update(state, chosen)
        result = replace(state, beams=beams, payloads=payloads, remaining=state.remaining - 1)
        if self.get_status(result) == GameStatus.WON:
            events += ("dock_payloads",)
        return TransitionOutcome(result, ("click_cost", *events))

    def exposed_rules(self, level):
        kinds = {part["kind"] for part in level["controls"]}
        return (*BASE_RULES,
                *(("resize_set",) if "resize" in kinds else ()),
                *(("rotate_set",) if "rotate" in kinds else ()),
                *(("reject_collision",) if len(level["beams"]) > 1 else ()))

    def validate_level(self, level):
        beams = level["beams"]
        if len({(g["x"], g["y"]) for g in level["goals"]}) != len(level["goals"]):
            return ["Goal coordinates must be distinct."]
        if any(not -1 <= b["parent"] < index for index, b in enumerate(beams)) or any(
                not 0 <= p["carrier"] < len(beams) for p in level["payloads"]):
            return ["Carriers must exist and beam parents must precede their children."]
        state = self.initial_game(level, 0)
        if any(beam.intersects(other) for i, beam in enumerate(state.beams) for other in state.beams[:i]):
            return ["Initial beam rectangles must not overlap."]
        return []


def create_game():
    return Game()
