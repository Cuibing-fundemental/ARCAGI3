"""Original signal panel puzzle derived from general stencil mechanics."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from pipeline_new.game_base import GameStatus, StateBase, TracedGameBase, TransitionOutcome


@dataclass(frozen=True)
class State(StateBase):
    shape: tuple[int, int]
    panel: tuple[int, ...]
    target: tuple[int, ...]
    palette: tuple[int, ...]
    stencils: tuple[tuple[int, ...], ...]
    fine_cells: tuple[int, ...]
    match_cells: tuple[int, ...]
    turn_limit: int
    turns: int = 0
    station: int = 0
    ink: int = 0

    def to_json(self):
        data = asdict(self)
        data["shape"] = list(self.shape)
        data["panel"] = list(self.panel)
        data["target"] = list(self.target)
        data["palette"] = list(self.palette)
        data["stencils"] = [list(stencil) for stencil in self.stencils]
        data["fine_cells"] = list(self.fine_cells)
        data["match_cells"] = list(self.match_cells)
        return data


class Game(TracedGameBase[State]):
    complete_finite_model = True

    def initial_game(self, level, seed):
        return State(
            shape=tuple(level["shape"]),
            panel=tuple(level["initial"]),
            target=tuple(level["target"]),
            palette=tuple(level["palette"]),
            stencils=tuple(tuple(cells) for cells in level["stencils"]),
            fine_cells=tuple(level.get("fine_cells", [])),
            match_cells=tuple(level.get("match_cells", range(len(level["initial"])))),
            turn_limit=level["turn_limit"],
        )

    def get_actions(self, state):
        if self.is_terminal(state):
            return ()
        return (1, 2, 3, 4, 5) if state.fine_cells else (1, 2, 3, 4)

    def get_status(self, state):
        if state.turns >= state.turn_limit:
            return GameStatus.LOST
        if all(state.panel[cell] == state.target[cell] for cell in state.match_cells):
            return GameStatus.WON
        return GameStatus.RUNNING

    def resolve_transition(self, state, action):
        if action not in self.get_actions(state):
            raise ValueError("Action is unavailable in the current state")
        updated = replace(state, turns=state.turns + 1)
        if updated.turns >= updated.turn_limit:
            return TransitionOutcome(updated, ("turn_cap",))
        if action in (1, 2):
            direction = -1 if action == 1 else 1
            station = (updated.station + direction) % len(updated.stencils)
            return TransitionOutcome(replace(updated, station=station), ("move_station",))
        if action == 3:
            ink = (updated.ink + 1) % len(updated.palette)
            return TransitionOutcome(replace(updated, ink=ink), ("cycle_ink",))

        fine = action == 5
        cells = (updated.fine_cells[updated.station],) if fine else updated.stencils[updated.station]
        panel = list(updated.panel)
        for cell in cells:
            panel[cell] = updated.palette[updated.ink]
        updated = replace(updated, panel=tuple(panel))
        events = ["fine_stencil" if fine else "stamp_panel"]
        if self.is_goal(updated):
            if updated.panel != updated.target:
                events.append("masked_goal")
            events.append("match_pattern")
        return TransitionOutcome(updated, tuple(events))

    def validate_level(self, level):
        errors = []
        stencils = level["stencils"]
        width, height = level["shape"]
        size = width * height
        checked = level.get("match_cells", list(range(size)))
        if len(level["initial"]) != size or len(level["target"]) != size:
            return ["Initial and reference panels must fit the declared board shape"]
        if any(cell >= size for stencil in stencils for cell in stencil):
            return ["Broad-stencil cells must lie on the declared board"]
        if len(checked) == size and "match_cells" in level:
            return ["An explicit inspection mask must exclude at least one cell"]
        if any(cell >= size for cell in checked):
            return ["Inspected cells must lie on the declared board"]
        if "fine_cells" in level:
            fine = level["fine_cells"]
            if len(fine) != len(stencils) or any(
                cell not in stencil for cell, stencil in zip(fine, stencils)
            ):
                errors.append("Fine tools must address one broad-stencil cell per station")
        covered = {cell for stencil in stencils for cell in stencil}
        if any(
            level["initial"][cell] != level["target"][cell]
            and (cell not in covered or level["target"][cell] not in level["palette"])
            for cell in checked
        ):
            errors.append("Every required change must have a paintable cell and an available ink")
        return errors

    def exposed_rules(self, level):
        rules = ["turn_cap", "move_station", "cycle_ink", "stamp_panel", "match_pattern"]
        if "fine_cells" in level:
            rules.append("fine_stencil")
        if "match_cells" in level:
            rules.append("masked_goal")
        return tuple(rules)


def create_game():
    return Game()
