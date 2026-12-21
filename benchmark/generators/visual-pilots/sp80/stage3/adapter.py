"""Render the live reservoir state with ARC palette indices."""
from pathlib import Path

import numpy as np
from arcengine import Camera, Sprite
from pipeline_new.adapter_base import AdapterBase
from pipeline_new.common import read_json

ART = read_json(Path(__file__).with_name("visual_assets.json"))["assets"]


class SpillAdapter(AdapterBase):
    def render_state(self, state, level):
        sprites = []
        scene = state.scene()
        selected_id = (state.board.movers[state.selected]
                       if state.selected is not None else None)
        for index, part in enumerate(scene):
            pixels = ART[part.kind]["pixels"] if part.kind in ART else part.grid_pixels()
            pixels = np.array(pixels, dtype=np.int8)
            if index == selected_id:
                pixels[(pixels >= 0) & (pixels != 4)] = 9
            if index in state.filled:
                pixels[pixels >= 0] = 13
            sprites.append(Sprite(pixels, name=part.kind, x=part.x, y=part.y,
                                  layer=int(index == selected_id), rotation=part.rotation * 90))
        starting_droplets = {(part.x, part.y) for part in scene if part.kind == "droplet"}
        for x, y in set(state.wet) - starting_droplets:
            sprites.append(Sprite(ART["droplet"]["pixels"], name="liquid", x=x, y=y))
        camera = Camera(width=state.board.size, height=state.board.size, background=12, letter_box=1)
        frame = camera.render(sprites)
        extent = round(64 * state.remaining / state.board.moves)
        frame[0, :extent] = 14
        frame[0, extent:] = 0
        return np.rot90(frame, k=state.board.turns).copy()


def create_adapter(game, levels, seed=0):
    return SpillAdapter(game, levels, seed)
