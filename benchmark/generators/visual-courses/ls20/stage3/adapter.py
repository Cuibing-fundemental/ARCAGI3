"""Compose LS20 tiles and live shape, aim, and resource indications."""
from pathlib import Path

from pipeline_new.adapter_base import AdapterBase
from pipeline_new.common import read_json
from pipeline_new.rendering import render_reference


ASSETS = read_json(Path(__file__).with_name("visual_assets.json"))["assets"]
PALETTE = (12, 9, 14, 8)


def piece(role, xy, *, rotation=0, scale=1):
    asset = ASSETS[role]
    x, y = xy
    return {"x": x, "y": y, "layer": asset["metadata"]["layer"], "pixels": asset["pixels"],
            "rotation": rotation, "scale": scale}


def shape(attrs, xy, layer, scale=1):
    shape_id, color, turns = attrs
    sprite = piece(f"shape_{shape_id}", xy, rotation=turns * 90, scale=scale)
    sprite["pixels"] = [[PALETTE[color] if value == 0 else value for value in row]
                        for row in sprite["pixels"]]
    sprite["layer"] = layer
    return sprite


class Adapter(AdapterBase):
    def render_state(self, state, level):
        picture = level["view"]
        instances = [piece("wall", point) for point in level["walls"]]
        instances.extend(piece(item["role"], item["at"], rotation=item["rotation"])
                         for item in picture["decorations"])
        for i, (point, _) in enumerate(state.board.goals):
            if not state.claimed & (1 << i):
                instances.append(piece("portal", point))
        instances.extend(piece(row["kind"], row["at"]) for row in level["triggers"])
        instances.extend(piece("refill", point) for i, point in enumerate(level["refills"])
                         if not state.spent_refills & (1 << i))
        instances.append(piece("player", state.position))
        instances.append(piece("indicator_backdrop", (1, 53)))
        instances.append(shape(state.attrs, (3, 55), 10, 2))
        for i, (point, attrs) in enumerate(state.board.goals):
            if not state.claimed & (1 << i):
                instances.append(shape(attrs, (point[0] + 1, point[1] + 1), 0))
        instances.append(piece("trim", (0, 0)))
        camera = dict(x=0, y=0, width=64, height=64, background=3, letter_box=3)
        pixels = render_reference({"camera": camera}, instances)
        for offset in range(state.board.budget):
            color = 11 if state.board.budget - offset - 1 < state.remaining else 3
            pixels[61][13 + offset] = pixels[62][13 + offset] = color
        for life in range(3):
            color = 8 if state.lives > life else 3
            x = 56 + life * 3
            for y in (61, 62):
                pixels[y][x:x + 2] = [color, color]
        return pixels


def create_adapter(game, levels, seed=0):
    return Adapter(game, levels, seed)
