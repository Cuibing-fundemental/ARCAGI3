"""Render reservoir roles with the native camera and extracted ARC motifs."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path

from pipeline_new.adapter_base import AdapterBase
from pipeline_new.rendering import render_reference


@lru_cache(maxsize=1)
def artwork():
    package = json.loads(Path(__file__).with_name("visual_assets.json").read_text(encoding="utf-8"))
    return {name: item["pixels"] for name, item in package["assets"].items()}


def instance(x, y, layer, pixels, rotation=0):
    return {"x": x, "y": y, "layer": layer, "pixels": pixels, "rotation": rotation}


def filled(box, color, layer):
    return instance(box.x, box.y, layer, [[color] * box.width for _ in range(box.height)])


def motif(art, x, y, active=None):
    raw = artwork()[art.asset]
    if active is not None:
        raw = [[active if pixel >= 0 else pixel for pixel in row] for row in raw]
    return instance(x, y, art.layer, raw, art.rotation)


def arrow_motif(control):
    small = control.art.asset == "bridge_small"
    axis = 0 if control.art.rotation in (0, 180) else 1
    x = control.x - (2 if axis == 0 else 0)
    y = control.y - (2 if axis == 1 else 0)
    raw = artwork()["arrows_small" if small else "arrows_large"]
    return instance(x, y, 0, raw, control.art.rotation)


class Adapter(AdapterBase):
    def render_state(self, state, level):
        instances = [filled(state.column_box(index), 0, column.layer)
                     for index, column in enumerate(state.columns) if state.lengths[index] > 0]
        instances.extend(filled(wall.box, 5, wall.layer) for wall in state.walls)
        instances.extend(motif(token.art, *state.token_position(token)) for token in state.tokens)
        for control in state.controls:
            active = False
            color = None
            if control.kind == "bridge":
                active = state.bridge_feedback and state.bridge_ready(control)
                color = 12 if active else 1
            instances.append(motif(control.art, control.x, control.y, color))
            if active:
                instances.append(arrow_motif(control))
        instances.extend(motif(target.art, target.x, target.y) for target in state.targets)
        frame = render_reference({"camera": asdict(state.camera)}, instances)
        filled_steps = round(64 * state.remaining / state.move_limit)
        frame[0] = [7] * filled_steps + [4] * (64 - filled_steps)
        return frame


def create_adapter(game, levels, seed):
    return Adapter(game, levels, seed)

