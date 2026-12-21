"""Paint live tile colors, stencil hints, guides, and the remaining-click bar."""
from pipeline_new.adapter_base import AdapterBase
from pipeline_new.rendering import render_reference


def at(point, pixels, layer):
    return {"x": point[0], "y": point[1], "pixels": pixels, "layer": layer}


def cell_pixels(ink, links):
    pixels = [[ink] * 3 for _ in range(3)]
    for x, y in links:
        pixels[y + 1][x + 1] = 6
    return pixels


def clue_pixels(clue):
    marks = [0 if match else shade for match, shade in zip(clue["matches"], clue["shades"], strict=True)]
    return [marks[:3], [marks[3], clue["ink"], marks[4]], marks[5:]]


def flash_pixels(pixels, flash):
    return [[2 if flash and ink >= 0 else ink for ink in row] for row in pixels]


class Adapter(AdapterBase):
    def render_state(self, state, level):
        pieces = [at(panel["at"], panel["pixels"], panel["layer"]) for panel in level["panels"]]
        pieces.extend(at(cell["at"], cell_pixels(ink, cell["links"]), 0)
                      for cell, ink in zip(level["cells"], state.inks, strict=True))
        pieces.extend(at(clue["at"], clue_pixels(clue), 0) for clue in level["clues"])
        pieces.extend(at(panel["at"], flash_pixels(panel["pixels"], state.flash), panel["layer"])
                      for panel in level["flash_panels"])
        frame = render_reference({"camera": level["view"]}, pieces)
        extent = round(64 * state.remaining / level["budget"])
        active, spent = level["meter"]
        frame[63] = [active] * extent + [spent] * (64 - extent)
        return frame


def create_adapter(game, levels, seed=0):
    return Adapter(game, levels, seed)
