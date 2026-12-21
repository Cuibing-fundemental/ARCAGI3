"""Compose current beam geometry, controls, targets, and the action meter."""

import numpy as np

from pipeline_new.adapter_base import AdapterBase
from pipeline_new.rendering import render_reference


def place(x, y, pixels, layer):
    return {"x": x, "y": y, "pixels": pixels, "layer": layer}


def beam_pixels(beam):
    canvas = np.full((beam.height, beam.width), beam.color, dtype=np.int8)
    if beam.direction == 0:
        canvas[0, :] = 3
    elif beam.direction == 1:
        canvas[:, 0] = 3
    elif beam.direction == 2:
        canvas[-1, :] = 3
    elif beam.direction == 3:
        canvas[:, -1] = 3
    return canvas.tolist()


class Adapter(AdapterBase):
    def render_state(self, state, level):
        parts = [place(beam.x, beam.y, beam_pixels(beam), config["layer"])
                 for beam, config in zip(state.beams, level["beams"])]
        parts.extend(place(item["x"], item["y"], item["pixels"], item["layer"])
                     for key in ("goals", "controls") for item in level[key])
        for payload, config in zip(state.payloads, level["payloads"]):
            pixels = np.rot90(np.array(config["pixels"]), payload.angle // 90).tolist()
            parts.append(place(payload.x, payload.y, pixels, config["layer"]))
        frame = render_reference({"camera": level["camera"]}, parts)
        filled = round(64 * (state.remaining / state.budget))
        frame[63] = [3] * filled + [4] * (64 - filled)
        return frame


def create_adapter(game, levels, seed=0):
    return Adapter(game, levels, seed)
