"""LS20 - Shape-matching puzzle game implementation.

Player moves through a maze, collecting time bonuses and switching shape/color/rotation
to match targets. Conveyor belts push the player. Fog of war restricts visibility in level 7.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import ClassVar
from pipeline_new.game_base import (
    Action, TracedGameBase, TransitionOutcome, GameStatus,
    JSONValue, LevelSpec, StateBase,
)


# --- Constants ---
DIRECTIONS: dict[int, tuple[int, int]] = {
    1: (0, -1),   # up
    2: (0, 1),    # down
    3: (-1, 0),   # left
    4: (1, 0),    # right
}

COLOR_CYCLE: list[int] = [9, 14, 8, 12]  # blue, purple, orange, cyan

INITIAL_LIVES = 3
FOG_RADIUS = 20


def _is_wall(level: LevelSpec, x: int, y: int) -> bool:
    walls = level.get("walls", [])
    for w in walls:
        if w["x"] == x and w["y"] == y:
            return True
    return False


def _is_unmatched_target(level: LevelSpec, x: int, y: int,
                         matched: set[tuple[int, int]]) -> bool:
    targets = level.get("targets", [])
    for t in targets:
        tx, ty = t["x"], t["y"]
        if tx == x and ty == y and (tx, ty) not in matched:
            return True
    return False


def _get_target(level: LevelSpec, x: int, y: int) -> dict | None:
    for t in level.get("targets", []):
        if t["x"] == x and t["y"] == y:
            return t
    return None


def _find_conveyor(level: LevelSpec, x: int, y: int) -> dict | None:
    for c in level.get("conveyors", []):
        if c["x"] == x and c["y"] == y:
            return c
    return None


def _push_along_conveyor(level: LevelSpec, x: int, y: int, direction: str) -> tuple[int, int]:
    """Push the player along conveyor direction until hitting a wall or grid edge."""
    dx, dy = 0, 0
    if direction == "up":
        dy = -1
    elif direction == "down":
        dy = 1
    elif direction == "left":
        dx = -1
    elif direction == "right":
        dx = 1

    cx, cy = x, y
    w = level.get("width", 64)
    h = level.get("height", 64)
    for _ in range(11):  # max 11 cells
        nx, ny = cx + dx, cy + dy
        if nx < 0 or nx >= w or ny < 0 or ny >= h:
            break
        if _is_wall(level, nx, ny):
            break
        cx, cy = nx, ny
    return cx, cy


@dataclass(frozen=True)
class State(StateBase):
    """Immutable game state containing all causal variables."""
    x: int
    y: int
    shape_index: int
    color_index: int
    rotation_index: int
    step_counter: int
    lives: int
    matched_targets: tuple[tuple[int, int], ...]  # sorted matched target positions
    collected_bonuses: tuple[tuple[int, int], ...]  # collected time bonus positions
    step_decrement: int
    all_targets_matched: bool  # True when all targets matched (triggers win)

    def to_json(self) -> JSONValue:
        return {
            "x": self.x,
            "y": self.y,
            "shape_index": self.shape_index,
            "color_index": self.color_index,
            "rotation_index": self.rotation_index,
            "step_counter": self.step_counter,
            "lives": self.lives,
            "matched_targets": [[p[0], p[1]] for p in self.matched_targets],
            "collected_bonuses": [[p[0], p[1]] for p in self.collected_bonuses],
            "step_decrement": self.step_decrement,
            "all_targets_matched": self.all_targets_matched,
        }


class Game(TracedGameBase[State]):
    """LS20 shape-matching puzzle game."""
    complete_finite_model = False

    # ------------------------------------------------------------------
    # Public hooks
    # ------------------------------------------------------------------

    def initial_game(self, level: LevelSpec, seed: int) -> State:
        # Store level for use in resolve_transition
        self._current_level = level
        # step_counter_max defaults to 42
        step_max = level.get("step_counter_max", 42)
        # step_decrement defaults to 1 for most levels
        step_dec = level.get("step_decrement", 1)
        start = level["player_start"]
        return State(
            x=start["x"],
            y=start["y"],
            shape_index=0,
            color_index=0,
            rotation_index=0,
            step_counter=step_max,
            lives=INITIAL_LIVES,
            matched_targets=(),
            collected_bonuses=(),
            step_decrement=step_dec,
            all_targets_matched=False,
        )

    def get_actions(self, state: State) -> tuple[Action, ...]:
        if state.lives <= 0:
            return ()
        if state.all_targets_matched:
            return ()
        return (1, 2, 3, 4, 5, 6)

    def resolve_transition(self, state: State, action: Action) -> TransitionOutcome[State]:
        events: list[str] = []

        # --- Validate action ---
        if action not in (1, 2, 3, 4, 5, 6):
            return TransitionOutcome(state, tuple(events))
        # Actions 5 and 6 are unused - no movement, no step counter
        if action in (5, 6):
            return TransitionOutcome(state, tuple(events))
        # Movement action - "actions" rule is triggered
        events.append("actions")

        # If all targets already matched, no further moves
        if state.all_targets_matched:
            return TransitionOutcome(state, tuple(events))

        # We need the level. The base class stores the current level.
        # We'll access it via the stored level (passed during reset).
        # Since we can't access _reset_level directly, we use the state's own data.
        # Note: level data is needed for collision checks. We'll access it from
        # a stored reference. The base class doesn't expose it directly.
        # We'll use a workaround: store the level in an instance variable during initial_game.
        level = getattr(self, '_current_level', None)
        if level is None:
            return TransitionOutcome(state, tuple(events))

        w = level.get("width", 64)
        h = level.get("height", 64)
        dx, dy = DIRECTIONS[action]
        nx, ny = state.x + dx, state.y + dy

        # --- Conveyor pre-movement ---
        # Check if current position has a conveyor that pushes before movement
        conveyor = _find_conveyor(level, state.x, state.y)
        px, py = state.x, state.y
        if conveyor is not None:
            events.append("conveyor_belts")
            px, py = _push_along_conveyor(level, state.x, state.y, conveyor["direction"])

        # --- Movement ---
        # Check boundary
        if nx < 0 or nx >= w or ny < 0 or ny >= h:
            # Blocked by boundary - still counts as step for counter
            events.append("player_movement")
            return self._after_move(state, px, py, level, events)

        # Check wall
        if _is_wall(level, nx, ny):
            events.append("player_movement")
            return self._after_move(state, px, py, level, events)

        # Check target - if it's a target and player matches, allow movement
        # If it's a target and player does NOT match, block
        target_at_dest = _get_target(level, nx, ny)
        if target_at_dest is not None and (nx, ny) not in set(state.matched_targets):
            # Check if player matches
            if not (state.shape_index == target_at_dest["required_shape"] and
                    state.color_index == target_at_dest["required_color"] and
                    state.rotation_index == target_at_dest["required_rotation"]):
                events.append("player_movement")
                return self._after_move(state, px, py, level, events)

        # Movement succeeds
        events.append("player_movement")
        px, py = nx, ny

        # --- Conveyor post-movement ---
        conveyor2 = _find_conveyor(level, px, py)
        if conveyor2 is not None:
            events.append("conveyor_belts")
            px, py = _push_along_conveyor(level, px, py, conveyor2["direction"])

        return self._after_move(state, px, py, level, events)

    def get_status(self, state: State) -> GameStatus:
        if state.lives <= 0:
            return GameStatus.LOST
        if state.all_targets_matched:
            return GameStatus.WON
        return GameStatus.RUNNING

    def validate_level(self, level: LevelSpec) -> list[str]:
        errors: list[str] = []
        if not isinstance(level, dict):
            errors.append("Level must be a dict")
            return errors
        if "id" not in level or not isinstance(level["id"], str) or len(level["id"]) == 0:
            errors.append("Level must have a non-empty string 'id'")
        if "width" not in level or "height" not in level:
            errors.append("Level must have width and height")
        else:
            w, h = level["width"], level["height"]
            if not (1 <= w <= 64 and 1 <= h <= 64):
                errors.append("width and height must be 1..64")
        if "player_start" not in level:
            errors.append("Level must have player_start")
        else:
            ps = level["player_start"]
            if not isinstance(ps, dict) or "x" not in ps or "y" not in ps:
                errors.append("player_start must have x and y")
            else:
                w = level.get("width", 64)
                h = level.get("height", 64)
                if not (0 <= ps["x"] < w and 0 <= ps["y"] < h):
                    errors.append("player_start out of bounds")

        # Validate walls
        for i, w in enumerate(level.get("walls", [])):
            if not isinstance(w, dict) or "x" not in w or "y" not in w:
                errors.append(f"walls[{i}] must have x and y")

        # Validate targets
        for i, t in enumerate(level.get("targets", [])):
            if not isinstance(t, dict):
                errors.append(f"targets[{i}] must be a dict")
            else:
                for key in ("x", "y", "required_shape", "required_color", "required_rotation"):
                    if key not in t:
                        errors.append(f"targets[{i}] missing {key}")
                if t.get("x", 0) is not None:
                    w = level.get("width", 64)
                    h = level.get("height", 64)
                    if not (0 <= t.get("x", 0) < w and 0 <= t.get("y", 0) < h):
                        errors.append(f"targets[{i}] out of bounds")

        # Validate switches and bonuses
        for field in ("shape_switches", "color_switches", "rotation_switches", "time_bonuses"):
            for i, item in enumerate(level.get(field, [])):
                if not isinstance(item, dict) or "x" not in item or "y" not in item:
                    errors.append(f"{field}[{i}] must have x and y")

        # Validate conveyors
        for i, c in enumerate(level.get("conveyors", [])):
            if not isinstance(c, dict) or "x" not in c or "y" not in c or "direction" not in c:
                errors.append(f"conveyors[{i}] must have x, y, direction")
            elif c["direction"] not in ("up", "down", "left", "right"):
                errors.append(f"conveyors[{i}] direction must be up/down/left/right")

        return errors

    def exposed_rules(self, level: LevelSpec) -> tuple[str, ...]:
        rules: list[str] = []
        # player_movement - always present if player_start exists
        if "player_start" in level:
            rules.append("player_movement")
        # step_counter
        if level.get("step_counter_max") is not None:
            rules.append("step_counter")
        # lives - always present
        rules.append("lives")
        # target_matching and level_progression
        targets = level.get("targets", [])
        if len(targets) > 0:
            rules.append("target_matching")
            rules.append("level_progression")
        # actions - always present
        rules.append("actions")
        # shape_switching
        if len(level.get("shape_switches", [])) > 0:
            rules.append("shape_switching")
        # color_switching
        if len(level.get("color_switches", [])) > 0:
            rules.append("color_switching")
        # rotation_switching
        if len(level.get("rotation_switches", [])) > 0:
            rules.append("rotation_switching")
        # time_bonus
        if len(level.get("time_bonuses", [])) > 0:
            rules.append("time_bonus")
        # conveyor_belts
        if len(level.get("conveyors", [])) > 0:
            rules.append("conveyor_belts")
        # fog_of_war
        if level.get("fog_enabled") is True:
            rules.append("fog_of_war")
        return tuple(rules)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _after_move(self, state: State, px: int, py: int,
                    level: LevelSpec, events: list[str]) -> TransitionOutcome[State]:
        """Process post-move logic: switches, bonuses, targets, step counter, lives."""
        new_shape = state.shape_index
        new_color = state.color_index
        new_rotation = state.rotation_index
        new_step = state.step_counter
        new_lives = state.lives
        new_matched = set(state.matched_targets)
        new_bonuses = set(state.collected_bonuses)

        # --- Check switches at destination ---
        # Shape switch
        for sw in level.get("shape_switches", []):
            if sw["x"] == px and sw["y"] == py:
                events.append("shape_switching")
                new_shape = (new_shape + 1) % 6
                break

        # Color switch
        for sw in level.get("color_switches", []):
            if sw["x"] == px and sw["y"] == py:
                events.append("color_switching")
                new_color = (new_color + 1) % 4
                break

        # Rotation switch
        for sw in level.get("rotation_switches", []):
            if sw["x"] == px and sw["y"] == py:
                events.append("rotation_switching")
                new_rotation = (new_rotation + 1) % 4
                break

        # --- Time bonus ---
        for tb in level.get("time_bonuses", []):
            key = (tb["x"], tb["y"])
            if key == (px, py) and key not in new_bonuses:
                events.append("time_bonus")
                new_step = level.get("step_counter_max", 42)
                new_bonuses.add(key)
                break

        # --- Step counter decrement ---
        new_step -= state.step_decrement
        events.append("step_counter")

        # --- Life loss ---
        if new_step <= 0:
            events.append("lives")
            new_lives -= 1
            if new_lives > 0:
                # Reset level state
                start = level["player_start"]
                px, py = start["x"], start["y"]
                new_shape = 0
                new_color = 0
                new_rotation = 0
                new_step = level.get("step_counter_max", 42)
                new_matched = set()
                new_bonuses = set()
            # else: game over, state stays as-is

        # --- Target matching ---
        target = _get_target(level, px, py)
        if target is not None and (px, py) not in new_matched:
            if (new_shape == target["required_shape"] and
                    new_color == target["required_color"] and
                    new_rotation == target["required_rotation"]):
                events.append("target_matching")
                new_matched.add((px, py))

        # --- Check if all targets matched ---
        all_matched = False
        all_targets = level.get("targets", [])
        if len(all_targets) > 0 and all((t["x"], t["y"]) in new_matched for t in all_targets):
            events.append("level_progression")
            all_matched = True

        new_state = State(
            x=px,
            y=py,
            shape_index=new_shape,
            color_index=new_color,
            rotation_index=new_rotation,
            step_counter=new_step,
            lives=new_lives,
            matched_targets=tuple(sorted(new_matched)),
            collected_bonuses=tuple(sorted(new_bonuses)),
            step_decrement=state.step_decrement,
            all_targets_matched=all_matched,
        )
        # Add fog_of_war to events if fog is enabled (visibility rule, always active)
        if level.get("fog_enabled") is True:
            events.append("fog_of_war")
        return TransitionOutcome(new_state, tuple(sorted(set(events))))


def create_game() -> Game:
    return Game()