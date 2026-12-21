"""Compose source-backed drawing tools and live puzzle rasters in one renderer."""
from pathlib import Path

from arcengine import Camera, Sprite

from pipeline_new.adapter_base import AdapterBase
from pipeline_new.common import read_json


ART = read_json(Path(__file__).with_name("visual_assets.json"))["assets"]


def motif(role, position, rotation=0, ink=None):
    asset = ART[role]
    sprite = Sprite(asset["pixels"], name=role, layer=asset["metadata"]["layer"])
    if ink is not None:
        sprite.color_remap(0 if role == "swatch" else 15, ink)
    return sprite.set_position(*position).set_rotation(rotation)


def raster(values, size, position, role):
    rows = [list(values[start:start + size]) for start in range(0, len(values), size)]
    return Sprite(rows, name=role).set_position(*position)


class Adapter(AdapterBase):
    def render_state(self, state, level):
        stage = level["stations"][state.station]
        sprites = [
            motif("chrome", level["chrome_position"]),
            raster(state.target, state.size, level["target_position"], "target"),
            raster(state.panel, state.size, level["panel_position"], "paint"),
        ]
        sprites.extend(motif("swatch", origin, ink=ink) for origin, ink in zip(state.swatches, state.palette))
        sx, sy = state.swatches[state.selected]
        dx, dy = level["cursor_offset"]
        sprites.append(motif("cursor", (sx + dx, sy + dy)))
        stamp = motif(stage["role"], stage["position"], stage["rotation"], state.ink)
        stamp.set_layer(2)
        sprites.append(stamp)
        if state.detail_boxes[state.station] is not None:
            detail = stage["detail"]
            sprites.append(motif("detail", detail["position"], detail["rotation"], state.ink))
        width, height = level["grid_size"]
        camera = Camera(width=width, height=height, **level["camera_colors"])
        frame = camera.render(sprites)
        remaining = round(64 * ((state.budget - state.turns) / state.budget))
        frame[63, :remaining] = level["budget_colors"]["remaining"]
        frame[63, remaining:] = level["budget_colors"]["spent"]
        return frame


def create_adapter(game, levels, seed=0):
    return Adapter(game, levels, seed)
