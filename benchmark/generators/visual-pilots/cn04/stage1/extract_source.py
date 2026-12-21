"""Capture source geometry and isolated artwork evidence from the local SDK game."""
from pathlib import Path

from pipeline_new.common import load_module, write_json
from pipeline_new.visual_assets import PALETTE


RULES = {
    "selection": "Click an opaque pixel of a shape to select it, or click the selected shape again to clear selection.",
    "translation": "Use an arrow to move the selected shape one board pixel within the camera grid.",
    "rotation": "Use ACTION5 to turn a single shape clockwise by one right angle and keep it inside the grid.",
    "pairing": "Each red or maroon port must share its board pixel with exactly one other port of the same logical index.",
    "step_budget": "A level fails when the action counter reaches its limit.",
}


def extract(source_path, out):
    source = load_module(source_path)
    notice = source_path.read_text(encoding="utf-8").split("\n\n", 1)[0]
    (out / "SOURCE-LICENSE-MIT.txt").write_text(
        "\n".join(line.removeprefix("#").removeprefix(" ") for line in notice.splitlines()) + "\n",
        encoding="utf-8",
    )
    rules = [dict(id=name, description=description, condition="An ordinary input is received.",
                  state_changes=[description], execution_order=0 if name == "step_budget" else index + 1,
                  dependencies=[], boundary_cases=["Only running levels receive ordinary inputs."],
                  status="supported", scope="logic", reachable=True, exposure_entity_types=["shape"])
             for index, (name, description) in enumerate(RULES.items())]
    for kind, entries in (("core", rules), ("additional", [])):
        write_json(out / f"{kind}_rules.json", {"schema_version": "pipeline-new/rules/v1",
                   "game_id": "cn04", "kind": kind, "rules": entries})
    maps = []
    for index, level in enumerate(source.levels, 1):
        width, height = level.grid_size
        pieces = [
            dict(id=f"shape-{j}", type="shape", position=[sprite.x, sprite.y],
                 properties={"rotation": sprite.rotation, "visible": sprite.is_visible, "asset": sprite.name},
                 rule_ids=list(RULES))
            for j, sprite in enumerate(level.get_sprites(), 1)
        ]
        maps.append(dict(id=f"source-{index}", width=width, height=height, entities=pieces,
                         goals=[{"kind": "exact_port_pairs"}], rule_ids=list(RULES),
                         initial={"budget": level.get_data("MaxSteps")},
                         data={"background": level.get_data("BackgroundColour"),
                               "masked": bool(level.get_data("GreyMasking"))}))
    write_json(out / "maps.json", {"schema_version": "pipeline-new/maps/v1", "game_id": "cn04",
               "entity_types": {"shape": {"description": "Movable pixel contour and matching ports"}},
               "assets": {}, "maps": maps})
    assets = {
        sprite.name: dict(description="Source role contour and native port locations.", roles=["shape"],
                          usage="Private first-frame calibration. Preserve the red and maroon indices for pairing.",
                          pixels=sprite.pixels.tolist(), applicable_maps=["source-1"])
        for sprite in source.levels[0].get_sprites()
    }
    write_json(out / "visual_assets.json", {
        "schema_version": "pipeline-new/visual-assets/v1", "game_id": "cn04",
        "summary": "Native contour, selected whitening, hidden secondary port index, contact gray and step bar.",
        "palette": PALETTE, "assets": assets,
        "bindings": [{"role": "shape", "asset_ids": list(assets),
                      "usage": "Apply live position and turns, white selected contour, gray at coincident ports."}],
    })
    write_json(out / "visual_probe.json", {
        "module": "cn04.py", "factory": "Cn04", "action": {"id": 4, "data": {}},
        "region": [8, 8, 31, 32],
        "purpose": "Move the selected white piece one logical cell towards the other shape; the port geometry moves with it.",
    })
