"""Author three six-level press-room sets from the accepted CD82 map protocol."""
from copy import deepcopy
from pathlib import Path

from pipeline_new.common import ROOT, read_json, write_json


HERE = Path(__file__).resolve().parent
SOURCE = ROOT / ".local" / "visual-courses" / "cd82" / "stage5" / "course.json"
WHITE, BLUE, PURPLE = 0, 9, 15
NORTH, NE, EAST, SE, SOUTH, SW, WEST, NW = range(8)


def regions(x, y):
    return {
        "north": y < 5, "ne": y <= x, "east": x >= 5, "se": x + y >= 9,
        "south": y >= 5, "sw": x <= y, "west": x < 5, "nw": x + y <= 9,
        "north_detail": y < 3 and 3 <= x < 7,
        "east_detail": x >= 7 and 3 <= y < 7,
        "south_detail": y >= 7 and 3 <= x < 7,
        "west_detail": x < 3 and 3 <= y < 7,
    }


def print_target(layers):
    panel = []
    for y in range(10):
        for x in range(10):
            choices = regions(x, y)
            color = WHITE
            for region, ink in layers:
                if choices[region]:
                    color = ink
            panel.append(color)
    return panel


def press(base, group, identifier, station, layers):
    panel = deepcopy(base)
    panel.update(id=identifier, initial_station=station, target=print_target(layers),
                 detail_enabled=any(region.endswith("_detail") for region, _ in layers))
    if group == "b":
        panel["target_position"] = [4, 4]
        for x, swatch in zip((34, 40, 46), panel["swatches"]):
            swatch["position"] = [x, 2]
    elif group == "c":
        panel["target_position"] = [2, 5]
        panel["swatches"] = [
            {"position": [35, 2], "color": PURPLE},
            {"position": [41, 2], "color": WHITE},
            {"position": [47, 2], "color": BLUE},
        ]
        panel["initial_swatch"] = 0
    return panel


def build():
    old = read_json(SOURCE)["levels"]
    base = old[0]

    def make(group, *args):
        return press(base, group, *args)

    a = [
        make("a", "blue-cap", NORTH, [("north", BLUE)]),
        make("a", "rising-cut", NORTH, [("ne", BLUE)]),
        make("a", "overlaid-cap", NORTH, [("north", PURPLE), ("ne", BLUE)]),
        make("a", "notched-cap", NW, [("north", BLUE), ("north_detail", PURPLE)]),
        old[0],
        make("a", "split-banner", NW, [("north", PURPLE), ("east", BLUE), ("east_detail", PURPLE)]),
    ]
    b = [
        make("b", "corner-ink", SE, [("se", BLUE)]),
        make("b", "underfold", SOUTH, [("sw", BLUE)]),
        make("b", "offset-sail", SE, [("south", PURPLE), ("sw", BLUE)]),
        make("b", "west-tab", SE, [("sw", PURPLE), ("west_detail", BLUE)]),
        old[1],
        make("b", "turning-sail", NE, [("south", PURPLE), ("sw", BLUE), ("west_detail", PURPLE)]),
    ]
    c = [
        make("c", "vertical-ink", WEST, [("west", BLUE)]),
        make("c", "falling-cut", WEST, [("nw", BLUE)]),
        make("c", "left-seam", SW, [("west", PURPLE), ("nw", BLUE)]),
        make("c", "crest-notch", SW, [("nw", PURPLE), ("north_detail", BLUE)]),
        old[2],
        make("c", "folded-crest", SE, [("west", PURPLE), ("nw", BLUE), ("north_detail", PURPLE)]),
    ]
    return {"sets": [
        {"id": "a", "title": "The Banner Press", "levels": a},
        {"id": "b", "title": "The Sail Loft", "levels": b},
        {"id": "c", "title": "The Crest Studio", "levels": c},
    ]}


if __name__ == "__main__":
    write_json(HERE / "sets.json", build())
