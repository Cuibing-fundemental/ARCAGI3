"""Convert a private source probe and author independent rule cases."""
from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import read_json, write_json


CLUE_INDEX = ((0, 0), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2), (2, 2))
NEIGHBORS = tuple((x - 1, y - 1) for x, y in CLUE_INDEX)
CAMERA = dict(x=0, y=0, width=32, height=32, background=4, letter_box=4)


def cell(point, ink=9, links=()):
    return dict(at=list(point), ink=ink, links=[list(offset) for offset in links])


def clue(point, ink, matches, shades=(2,) * 8):
    return dict(at=list(point), ink=ink, matches=list(matches), shades=list(shades))


def board(identifier, cells, clues, *, budget=12, palette=(9, 8), panels=(), flash_panels=(), view=None):
    return dict(id=identifier, cells=list(cells), clues=list(clues), budget=budget, palette=list(palette),
                flash_panels=list(flash_panels), panels=list(panels), view=view or CAMERA.copy(), meter=[12, 11])


def convert_reference(layout):
    cells, clues, panels, guides = [], [], [], []
    for sprite in layout["instances"]:
        if not sprite["visible"]:
            continue
        tags, pixels = sprite["tags"], sprite["pixels"]
        point = (sprite["x"], sprite["y"])
        if "Hkx" in tags or "NTi" in tags:
            offsets = [offset for offset, (x, y) in zip(NEIGHBORS, CLUE_INDEX, strict=True) if pixels[y][x] == 6]
            cells.append(cell(point, pixels[1][1], offsets))
        elif "bsT" in tags:
            marks = [pixels[y][x] for x, y in CLUE_INDEX]
            clues.append(clue(point, pixels[1][1], [ink == 0 for ink in marks],
                              [2 if ink == 0 else ink for ink in marks]))
        else:
            item = dict(at=list(point), pixels=pixels, layer=sprite["layer"])
            (guides if "Ycb" in tags else panels).append(item)
    return board("official-visual-probe", cells, clues, budget=layout["parameters"]["kCv"],
                 palette=layout["parameters"]["cwU"], panels=panels, flash_panels=guides,
                 view=layout["camera"])


def number(minimum, maximum):
    return dict(type="integer", minimum=minimum, maximum=maximum)


def sequence(items, minimum, maximum, **extra):
    return dict(type="array", items=items, minItems=minimum, maxItems=maximum, **extra)


def record(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def author_protocol(stage1, stage2):
    color = number(0, 15)
    point = sequence(number(0, 31), 2, 2)
    active = record(at=point, ink=color, links=sequence({"enum": [list(offset) for offset in NEIGHBORS]}, 0, 8, uniqueItems=True))
    stencil = record(at=point, ink=color, matches=sequence({"type": "boolean"}, 8, 8),
                     shades=sequence({"enum": [2, 3]}, 8, 8))
    panel = record(at=point, pixels=sequence(sequence(number(-16, 15), 1, 32), 1, 32), layer=number(-5, 5))
    camera = record(x={"const": 0}, y={"const": 0}, width={"const": 32}, height={"const": 32},
                    background=color, letter_box=color)
    schema = record(id=dict(type="string", minLength=1), cells=sequence(active, 1, 48), clues=sequence(stencil, 1, 12),
                    palette=sequence(color, 2, 8, uniqueItems=True), view=camera, budget=number(1, 200),
                    panels=sequence(panel, 0, 48), flash_panels=sequence(panel, 0, 4), meter=sequence(color, 2, 2))
    rules = {}
    for kind in ("core", "additional"):
        for line in read_json(stage1 / f"{kind}_rules.json")["rules"]:
            rules[line["id"]] = dict(description=line["description"], exposure_schema={})
    rules["cycle-linked"]["exposure_schema"] = {
        "properties": {"cells": {"contains": {"properties": {"links": {"minItems": 1}}}}}
    }
    rules["flash-guide"]["exposure_schema"] = {"properties": {"flash_panels": {"minItems": 1}}}
    write_json(stage2 / "map_protocol.json", dict(schema_version="pipeline-new/map-protocol/v1", game_id="ft09",
               description="Ink positions, stencil constraints, optional linked offsets, camera and presentation panels.",
               map_schema=schema, rule_bindings=rules, variant_fields=["/cells", "/clues", "/palette"]))


def author_cases(stage2):
    north, west = (14, 10), (10, 14)
    stencil = clue((14, 14), 8, (False, True, False, True, False, False, False, False))
    cells = [cell(north), cell(west)]
    basics = board("case-match-ink", cells, [stencil], budget=4)
    linked = board("case-linked-ink", [cell(north, links=[(-1, 1)]), cell(west)], [stencil], budget=4)
    guided = board("case-guide", cells, [stencil], budget=1,
                   flash_panels=[dict(at=[2, 2], pixels=[[0]], layer=1)])
    cases = []

    def frame(inks, remaining, *events, status="running", flash=False):
        return dict(state=dict(inks=inks, remaining=remaining, result=status, flash=flash),
                    status=status, triggered_rules=list(events), available_actions=[6] if status == "running" else [])

    def add(identifier, description, kind, rules, level, coordinates, expectations, *, example=True):
        binary = f"rule_paths/{identifier}.bin"
        write_actions(stage2 / binary, [encode_click(x * 2 + 1, y * 2 + 1) for x, y in coordinates], wide=True)
        entry = dict(id=identifier, description=description, kind=kind, rule_ids=rules, seed=0,
                     actions_file=binary, action_count=len(coordinates), expectations=expectations)
        entry["map_id" if example else "level"] = level["id"] if example else level
        cases.append(entry)

    add("same-color-stencil", "Two independently rotated neighbors fill the matching marks.", "interaction",
        ["cycle-ink", "spend-move", "match-stencils"], basics, [north, west],
        [frame([9, 9], 4), frame([8, 9], 3, "cycle-ink", "spend-move"),
         frame([8, 8], 3, "cycle-ink", "match-stencils", status="won")])
    add("linked-color-tile", "The first tile's lower-left mark rotates the separate west cell too.", "interaction",
        ["cycle-ink", "cycle-linked", "match-stencils"], linked, [north],
        [frame([9, 9], 4), frame([8, 8], 4, "cycle-ink", "cycle-linked", "match-stencils", status="won")])
    add("last-move-exhaustion", "One remaining click cannot satisfy two separate constraints.", "interaction",
        ["spend-move", "run-out"], guided, [north],
        [frame([9, 9], 1), frame([8, 9], 0, "cycle-ink", "spend-move", "run-out", status="lost")])
    add("guide-on-background", "An empty click marks the guide grey without changing the board.", "trigger",
        ["flash-guide"], guided, [(0, 0)],
        [frame([9, 9], 1), frame([9, 9], 1, "flash-guide", flash=True)])
    add("guide-ignores-clue", "Clicking a stencil neither spends a move nor marks the outline.", "non_trigger",
        ["flash-guide"], guided, [(14, 14)], [frame([9, 9], 1), frame([9, 9], 1)])
    write_json(stage2 / "example_maps.json", dict(schema_version="pipeline-new/example-maps/v1", game_id="ft09",
                                                 maps=[basics, linked, guided]))
    write_json(stage2 / "rule_cases.json", dict(schema_version="pipeline-new/rule-cases/v1", cases=cases))


def author(stage1, stage2):
    layout = read_json(stage1 / "visual_probe_layout.json")
    write_json(stage2 / "visual_probe_map.json", convert_reference(layout))
    author_protocol(stage1, stage2)
    author_cases(stage2)
