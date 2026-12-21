"""Author a new 5-by-5 click tutorial from source-derived rule descriptions."""
import os
from pathlib import Path

from pipeline_new.common import read_json, write_json

work = Path(os.environ["WORK_ROOT"])
rule_root = Path(PIPELINE_CONTEXT["inputs"]["1"])
available = [rule["id"] for rule in read_json(rule_root / "core_rules.json")["rules"]
             if rule["scope"] == "logic"]
stages = []


def add(identifier, objectives, new, review, constraints, rationale):
    available.extend(new)
    stages.append({"id": identifier, "objectives": objectives,
                   "prerequisites": [stages[-1]["id"]] if stages else [],
                   "new_rules": new, "review_rules": review, "available_rules": list(available),
                   "map_constraints": constraints, "rationale": rationale})


add("move-the-mean",
    ["Click a handle to select it and an unoccupied grid cell to relocate it.",
     "Align the moving body with the keyed dock by changing the floor mean of its handles."],
    [], [], ["One group and one keyed dock. No pigment, palette docks, or hazards.",
             "Vary handle count, target direction, and the need to change selection."],
    "Short distinct layouts isolate selection, positioning, and the resulting mean.")
add("match-the-palette",
    ["Move the body to acquire paint.", "Use exactly the color set indicated on the dock."],
    ["apply_pigment", "palette_dock"], [],
    ["The dock starts mismatched in color. At least one required color patch must be consumed.",
     "No hazards. Include slot overwrite and duplicate-color cases."],
    "The first new rule changes a body's state, and the second tests the change at the dock.")
add("recoil-with-paint",
    ["Observe what a hazard strike restores and what it preserves.",
     "Use a controlled strike to acquire pigment, then move the body to a safe dock."],
    ["hazard_recoil"], ["apply_pigment", "palette_dock"],
    ["Place the only required pigment on a hazard cell.",
     "The color-sensitive dock is on a separate safe cell. Allow at least two strikes."],
    "One necessary controlled strike makes positional rollback and persistent paint directly observable.")
add("coordinate-groups",
    ["Satisfy one keyed dock and one palette dock simultaneously.",
     "Select another group's handle without displacing an earlier match."],
    ["simultaneous_docks"], ["apply_pigment", "palette_dock", "hazard_recoil"],
    ["Two handle groups. Both docks start unsatisfied. One dock requires paint from a hazard cell.",
     "Use different placements and group sizes across variants."],
    "Switching groups requires planning several linked objects while preserving live goal contact.")
write_json(work / "curriculum.json",
           {"schema_version": "pipeline-new/curriculum/v1", "game_id": "r11l", "stages": stages})

