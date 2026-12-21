"""Capture the local visual oracle and describe the rail workshop rules."""
from pathlib import Path

from pipeline_new.common import ROOT, file_hash, load_module, write_json
from pipeline_new.visual_assets import PALETTE


HERE = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/sk48/d8078629"
RULE_TEXT = {
    "move_budget": ("Direction keys spend one unit from the bar.", "A blocked movement also spends a unit."),
    "grow": ("Follow the mouth of a rail to extend it by six pixels.", "A rail cannot extend past its bounds."),
    "shrink": ("Move against the mouth to retract one segment.", "The head always keeps the first segment."),
    "shift": ("Follow a perpendicular track under the head to shift the entire rail.", "The head needs a track between its two cells."),
    "push": ("Moving rails carry or push colored markers resting on their cells.", "Along-axis motion can slide beneath an edge-pinned marker."),
    "match": ("Capture the target prefix on every rail in the order shown below the divider.", "Color order is read away from each rail head."),
    "undo": ("Action 7 restores the previous physical arrangement without refunding moves.", "Undo has no effect before a successful move."),
    "select": ("Click a matching rail head or template head to select it.", "Misses and clicks on the active head are free."),
}


def main():
    source = SOURCE / "sk48.py"
    module = load_module(source)
    notice = source.read_text(encoding="utf-8").splitlines()[:21]
    (HERE / "SOURCE-LICENSE.txt").write_text("\n".join(notice) + "\n", encoding="utf-8")
    motifs = {"fixture_head": "ejlpqgojjt", "fixture_alt_head": "udbuodqlxv",
              "fixture_body": "qtjqovumxf", "fixture_track": "irkeobngyh",
              "fixture_token": "elmjchdqcn", "fixture_match": "kevthtkmzm"}
    assets = {name: {"description": f"{name.replace('_', ' ')} motif.", "roles": [name],
                     "usage": "Anchor and transform the motif with its logical role.",
                     "pixels": module.sprites[source_name].pixels.tolist(),
                     "metadata": {"source_sprite": source_name}}
              for name, source_name in motifs.items()}
    write_json(HERE / "visual_assets.json",
               dict(schema_version="pipeline-new/visual-assets/v1", game_id="sk48", palette=PALETTE,
                    summary="Rail heads, rails, guide links, markers and matched markers.",
                    assets=assets, bindings=[dict(role=name, asset_ids=[name],
                                                  usage="Compose from live coordinates and logical state.") for name in assets]))
    write_json(HERE / "visual_probe.json", {
        "module": "sk48.py", "factory": "Sk48", "action": {"id": 4, "data": {}},
        "purpose": "Extending the selected horizontal rail redraws the moving end in the next cell.",
        "region": [23, 36, 29, 42],
    })
    all_rules = [dict(id=rule, description=description, condition="During a running rail workshop level.",
                      state_changes=[description], boundary_cases=[edge], execution_order=i,
                      status="supported", reachable=True, exposure_entity_types=[])
                 for i, (rule, (description, edge)) in enumerate(RULE_TEXT.items())]
    for kind, rules in (("core", all_rules[:6]), ("additional", all_rules[6:])):
        write_json(HERE / f"{kind}_rules.json",
                   dict(schema_version="pipeline-new/rules/v1", game_id="sk48", kind=kind, rules=rules))
    maps = []
    for i, level in enumerate(module.levels, 1):
        counters = {}
        for sprite in level.get_sprites():
            category = next(iter(sprite.tags), sprite.name)
            counters[category] = counters.get(category, 0) + 1
        maps.append(dict(id=f"official-{i}", width=64, height=64, entities=[], initial={"sprites_by_type": counters},
                         goals=[{"kind": "ordered_color_match"}], rule_ids=list(RULE_TEXT),
                         data={"parameters": level._data}))
    write_json(HERE / "maps.json", dict(schema_version="pipeline-new/maps/v1", game_id="sk48",
                                        entity_types={}, assets={}, maps=maps))
    write_json(HERE / "source_provenance.json", {"revision": SOURCE.name, "sha256": file_hash(source), "license": "MIT"})
