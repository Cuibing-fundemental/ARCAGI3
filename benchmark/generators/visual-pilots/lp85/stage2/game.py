"""Pure mechanics for overlapping cyclic tracks and color-matched docks."""
from dataclasses import dataclass, replace
from functools import lru_cache

from pipeline_new.game_base import (
    GameStatus, StateBase, TracedGameBase, TransitionOutcome, decode_click, encode_click,
)


RULES = ("rotate_track", "spend_turn", "match_docks", "exhaust_budget")


@dataclass(frozen=True)
class Control:
    x: int
    y: int
    width: int
    height: int
    track: int
    direction: int

    def contains(self, x, y):
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height


@dataclass(frozen=True)
class State(StateBase):
    viewport: tuple[int, int]
    cells: tuple[tuple[int, int], ...]
    tracks: tuple[tuple[int, ...], ...]
    controls: tuple[Control, ...]
    docks: tuple[tuple[int, int], ...]
    pieces: tuple[int, ...]
    remaining: int
    status: GameStatus = GameStatus.RUNNING

    def to_json(self):
        return {
            "viewport": list(self.viewport), "cells": [list(cell) for cell in self.cells],
            "tracks": [list(track) for track in self.tracks],
            "controls": [[item.x, item.y, item.width, item.height, item.track, item.direction]
                         for item in self.controls],
            "docks": [list(dock) for dock in self.docks],
            "pieces": list(self.pieces), "remaining": self.remaining,
            "status": self.status.value,
        }


def display_scale(viewport):
    width, height = viewport
    scale = min(64 // width, 64 // height)
    return scale, (64 - width * scale) // 2, (64 - height * scale) // 2


def hit_buttons(viewport, controls, x, y):
    width, height = viewport
    scale, left, top = display_scale(viewport)
    x = (x - left) // scale
    y = (y - top) // scale
    if not (0 <= x < width and 0 <= y < height):
        return ()
    return tuple(index for index, button in enumerate(controls) if button.contains(x, y))


@lru_cache(maxsize=32)
def click_representatives(viewport, controls):
    representative = {}
    scale, left, top = display_scale(viewport)
    for button in controls:
        x = left + button.x * scale + button.width * scale // 2
        y = top + button.y * scale + button.height * scale // 2
        representative.setdefault(hit_buttons(viewport, controls, x, y), encode_click(x, y))
    for y in range(64):
        for x in range(64):
            hits = hit_buttons(viewport, controls, x, y)
            representative.setdefault(hits, encode_click(x, y))
    return tuple(representative.values())


class Game(TracedGameBase):
    coordinate_clicks = True
    complete_finite_model = True
    search_actions_complete = True

    def initial_game(self, level, seed):
        return State(tuple(level["viewport"]), tuple(map(tuple, level["cells"])),
                     tuple(map(tuple, level["tracks"])), tuple(Control(*item) for item in level["controls"]),
                     tuple(map(tuple, level["docks"])), tuple(level["pieces"]), level["move_limit"])

    def get_actions(self, state):
        return (6,) if state.status is GameStatus.RUNNING else ()

    def search_actions(self, state):
        if state.status is not GameStatus.RUNNING:
            return ()
        return click_representatives(state.viewport, state.controls)

    def get_status(self, state):
        return state.status

    def exposed_rules(self, level):
        return RULES

    def resolve_transition(self, state, action):
        x, y = decode_click(action)
        hits = hit_buttons(state.viewport, state.controls, x, y)
        if not hits:
            return TransitionOutcome(state, ())
        pieces = list(state.pieces)
        for index in hits:
            control = state.controls[index]
            track = state.tracks[control.track]
            old = [pieces[slot] for slot in track]
            for offset, value in enumerate(old):
                pieces[track[(offset + control.direction) % len(track)]] = value
        next_state = replace(state, pieces=tuple(pieces))
        if all(pieces[slot] == color for slot, color in state.docks):
            return TransitionOutcome(replace(next_state, status=GameStatus.WON),
                                     ("rotate_track", "match_docks"))
        next_state = replace(next_state, remaining=state.remaining - 1)
        events = ("rotate_track", "spend_turn")
        if next_state.remaining == 0:
            return TransitionOutcome(replace(next_state, status=GameStatus.LOST),
                                     (*events, "exhaust_budget"))
        return TransitionOutcome(next_state, events)

    def validate_level(self, level):
        state = self.initial_game(level, 0)
        width, height = state.viewport
        size = len(state.cells)
        errors = []
        if len(state.pieces) != size or len(set(state.cells)) != size:
            errors.append("Each cell requires one unique coordinate and palette entry.")
        if any(not (0 <= x < width - 1 and 0 <= y < height - 1) for x, y in state.cells):
            errors.append("Every tile must fit inside the viewport.")
        if set(slot for track in state.tracks for slot in track) != set(range(size)):
            errors.append("Tracks must cover exactly the indexed cells.")
        if any(len(track) < 2 or len(set(track)) != len(track) for track in state.tracks):
            errors.append("A track must contain at least two different cells.")
        if any(not (0 <= c.track < len(state.tracks) and c.direction in (-1, 1)
                    and c.x + c.width <= width and c.y + c.height <= height) for c in state.controls):
            errors.append("Controls must fit inside the board and refer to a track and direction.")
        if any(not 0 <= slot < size or color not in state.pieces for slot, color in state.docks):
            errors.append("Each dock requires a valid slot and an available matching color.")
        if not errors and all(state.pieces[slot] == color for slot, color in state.docks):
            errors.append("A route puzzle must begin unsolved.")
        if len(level["style"]["track_inks"]) != len(state.tracks):
            errors.append("Every track needs a visual cue setting.")
        return errors


def create_game():
    return Game()
