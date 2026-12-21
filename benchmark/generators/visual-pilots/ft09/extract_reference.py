"""Stage one extracts named role metadata and a private native visual probe."""
from pathlib import Path

from pipeline_new.common import file_hash, load_module, write_json
from pipeline_new.visual_assets import PALETTE


RULES = {
    "cycle-ink": ("Click an ink tile to advance its color through the level's loop.",
                  "A screen click hits an active tile.",
                  "Rotate the selected tile's ink to the next palette entry.",
                  "Clicking a clue or the background does not rotate any tile."),
    "spend-move": ("A valid, non-winning tile action spends one move.",
                   "The state still has unsatisfied clues after a valid click.",
                   "Subtract one from the number of clicks remaining.",
                   "The winning click draws the unchanged remaining meter."),
    "match-stencils": ("A clue's white marks require equal ink and grey marks require different ink.",
                       "All occupied neighbors fulfill their corresponding clue marks.",
                       "Mark the room complete after the last unsatisfied clue resolves.",
                       "Unoccupied clue positions do not impose constraints."),
    "run-out": ("Exhaustion makes an unfinished pattern fail.",
                "The last reserved click is spent with some clue still unsatisfied.",
                "Mark the room lost.",
                "A winning click takes priority over exhausting the budget."),
    "cycle-linked": ("The magenta marks show additional tiles advanced by the same click.",
                     "The clicked tile carries a directional mark that has an active neighbor.",
                     "Advance that tile and each corresponding pointed-to neighbor once.",
                     "A missing neighbor is ignored. The action does not propagate recursively."),
    "flash-guide": ("An empty-space click on a guided room flashes the tutorial outline.",
                    "A guide exists and the click hits neither an ink tile nor a clue.",
                    "Record the settled grey state of the guide.",
                    "A click on the clue itself completes without flashing the outline."),
}

ASSETS = {
    "Hkx": ("ink-tile", "A uniform square displays the active tile's current ink."),
    "wmW": ("stencil", "The center gives the comparison color. White means equal, gray means different."),
    "NTi": ("linked-tile", "Magenta marks indicate which adjacent tiles rotate on a direct click."),
    "UEq": ("guide", "The first board's decorative outline flashes on a missed click."),
}


def sprite_role(sprite):
    if "Hkx" in sprite.tags:
        return "ink-tile"
    if "NTi" in sprite.tags:
        return "linked-tile"
    if "bsT" in sprite.tags:
        return "stencil"
    if "Ycb" in sprite.tags:
        return "guide"
    return "panel"


def write_reference(source, stage):
    module = load_module(source, "ft09_source")
    game = module.Ft09()
    kinds = {role: {} for role in ("ink-tile", "linked-tile", "stencil", "guide", "panel")}
    maps = []
    for index in range(len(game._levels)):
        game.set_level(index)
        level = game.current_level
        entities = [dict(id=f"piece-{i}", type=sprite_role(sprite), position=[sprite.x, sprite.y],
                         properties={"name": sprite.name, "layer": sprite.layer})
                    for i, sprite in enumerate(level.get_sprites())]
        goals = [dict(stencil=entity["id"]) for entity in entities if entity["type"] == "stencil"]
        maps.append(dict(id=level.name, width=32, height=32, entities=entities, initial={},
                         data={"color_cycle": level.get_data("cwU"), "click_limit": level.get_data("kCv")},
                         goals=goals, rule_ids=[]))
    write_json(stage / "maps.json", dict(schema_version="pipeline-new/maps/v1", game_id="ft09",
                                        entity_types=kinds, assets={}, maps=maps))
    for kind, keys in (("core", tuple(RULES)[:4]), ("additional", tuple(RULES)[4:])):
        rules = [dict(id=key, description=RULES[key][0], condition=RULES[key][1], state_changes=[RULES[key][2]],
                      execution_order=i, boundary_cases=[RULES[key][3]], status="supported", reachable=True)
                 for i, key in enumerate(keys)]
        write_json(stage / f"{kind}_rules.json", dict(schema_version="pipeline-new/rules/v1", game_id="ft09",
                                                    kind=kind, rules=rules))
    assets = {name: dict(description=description, roles=[role], usage=description,
                         pixels=module.sprites[name].pixels.tolist()) for name, (role, description) in ASSETS.items()}
    bindings = [dict(role=role, asset_ids=[name], usage=description)
                for name, (role, description) in ASSETS.items()]
    write_json(stage / "visual_assets.json", dict(schema_version="pipeline-new/visual-assets/v1", game_id="ft09",
                                                 palette=PALETTE, summary="Roles for native stencil diagnostics.",
                                                 assets=assets, bindings=bindings))
    write_json(stage / "visual_probe.json", {
        "module": "ft09.py", "factory": "Ft09", "action": {"id": 6, "data": {"x": 37, "y": 37}},
        "purpose": "Click the blue top-left tile to advance it to red and spend one move.",
        "region": [36, 36, 42, 42],
    })
    notice = source.read_text(encoding="utf-8").split("\nimport numpy", 1)[0]
    (stage / "SOURCE_LICENSE.txt").write_text(notice + "\n", encoding="utf-8")
    write_json(stage / "source_provenance.json", {"game_id": "ft09-0d8bbf25", "sha256": file_hash(source)})
