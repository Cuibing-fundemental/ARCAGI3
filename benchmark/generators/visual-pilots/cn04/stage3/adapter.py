"""Render live positions, contact feedback, selection and the step display."""
from collections import Counter

from arcengine import Camera, Sprite

from pipeline_new.adapter_base import AdapterBase


def create_adapter(game, levels, seed):
    return Adapter(game, levels, seed)


class Adapter(AdapterBase):
    def render_state(self, state, level):
        any_contact = Counter()
        for (x, y, _), count in state.port_counts().items():
            any_contact[x, y] += count
        sprites = []
        for index, piece in enumerate(state.pieces):
            selected = index == state.selected
            sprite = Sprite([list(row) for row in piece.pixels])
            sprite.set_rotation(90 * piece.turns)
            raw = sprite.render()
            pixels = raw.copy()
            for y, row in enumerate(raw):
                for x, color in enumerate(row):
                    if color < 0:
                        continue
                    if color in (8, 13) and any_contact[piece.x + x, piece.y + y] == 2:
                        display = 4 if state.masked and not selected else 3
                    elif state.masked and not selected:
                        display = 4
                    elif color == 13:
                        display = 8
                    elif selected and not state.masked and color not in (8, 3):
                        display = 0
                    else:
                        display = color
                    pixels[y, x] = display
            sprite = Sprite(pixels, layer=4 if selected else 0)
            sprite.set_position(piece.x, piece.y)
            sprites.append(sprite)
        camera = Camera(width=state.width, height=state.height, background=state.background,
                        letter_box=state.background)
        frame = camera.render(sprites)
        used = 32 - round(32 * (state.budget - state.spent) / state.budget)
        frame[0, 16:16 + used] = 0
        frame[0, 16 + used:48] = 4
        return frame
