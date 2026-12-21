"""Extract original maps from stage1 inputs and convert to our logical map protocol."""
import json
from pathlib import Path

work_root = WORK_ROOT
inputs_dir = Path(PIPELINE_CONTEXT["inputs"]["1"])

with open(inputs_dir / "maps.json") as f:
    stage1_maps = json.load(f)

original_maps = stage1_maps["maps"]

def extract_walls(entities):
    walls = []
    for e in entities:
        etype = e.get("type", "")
        if "wall" in etype.lower():
            pos = e.get("position", [0, 0])
            x = pos[0] // 5
            y = pos[1] // 5
            walls.append({"x": x, "y": y})
    return walls

def extract_targets(entities):
    targets = []
    for e in entities:
        etype = e.get("type", "")
        if etype == "target":
            pos = e.get("position", [0, 0])
            x = pos[0] // 5
            y = pos[1] // 5
            props = e.get("properties", {})
            targets.append({
                "x": x,
                "y": y,
                "required_shape": props.get("required_shape", 0),
                "required_color": props.get("required_color", 0),
                "required_rotation": props.get("required_rotation", 0)
            })
    return targets

def extract_switches(entities, switch_type):
    switches = []
    for e in entities:
        etype = e.get("type", "")
        if etype == switch_type:
            pos = e.get("position", [0, 0])
            x = pos[0] // 5
            y = pos[1] // 5
            switches.append({"x": x, "y": y})
    return switches

def extract_conveyors(entities):
    conveyors = []
    for e in entities:
        etype = e.get("type", "")
        if "conveyor" in etype.lower():
            pos = e.get("position", [0, 0])
            x = pos[0] // 5
            y = pos[1] // 5
            sprite = e.get("properties", {}).get("sprite_name", "")
            direction = "right"
            if sprite.endswith("_b"):
                direction = "down"
            elif sprite.endswith("_t"):
                direction = "up"
            elif sprite.endswith("_l"):
                direction = "left"
            elif sprite.endswith("_r"):
                direction = "right"
            conveyors.append({"x": x, "y": y, "direction": direction})
    return conveyors

def extract_time_bonuses(entities):
    bonuses = []
    for e in entities:
        etype = e.get("type", "")
        if etype == "time_bonus":
            pos = e.get("position", [0, 0])
            x = pos[0] // 5
            y = pos[1] // 5
            bonuses.append({"x": x, "y": y})
    return bonuses

def find_player_start(entities):
    for e in entities:
        etype = e.get("type", "")
        if etype == "player":
            pos = e.get("position", [0, 0])
            return {"x": pos[0] // 5, "y": pos[1] // 5}
    return {"x": 0, "y": 0}

reference_maps = {
    "schema_version": "pipeline-new/reference-maps/v1",
    "game_id": "ls20-9607627b",
    "maps": []
}

for om in original_maps:
    map_id = om["id"]
    entities = om.get("entities", [])
    data = om.get("data", {})
    
    player_start = find_player_start(entities)
    walls = extract_walls(entities)
    targets = extract_targets(entities)
    shape_switches = extract_switches(entities, "shape_switch")
    color_switches = extract_switches(entities, "color_switch")
    rotation_switches = extract_switches(entities, "rotation_switch")
    conveyors = extract_conveyors(entities)
    time_bonuses = extract_time_bonuses(entities)
    
    step_counter_max = data.get("StepCounter", 42)
    step_decrement = data.get("StepsDecrement", 1)
    fog_enabled = data.get("Fog", False)
    
    converted = {
        "id": map_id,
        "width": om["width"] // 5,
        "height": om["height"] // 5,
        "player_start": player_start,
        "walls": walls,
        "targets": targets,
        "shape_switches": shape_switches,
        "color_switches": color_switches,
        "rotation_switches": rotation_switches,
        "conveyors": conveyors,
        "time_bonuses": time_bonuses,
        "step_counter_max": step_counter_max,
        "step_decrement": step_decrement,
        "fog_enabled": fog_enabled
    }
    
    reference_maps["maps"].append({
        "source_id": map_id,
        "map": converted,
        "notes": f"Converted from original map {map_id}. Pixel coordinates (5px cell) converted to cell coordinates."
    })

with open(work_root / "reference_maps.json", "w") as f:
    json.dump(reference_maps, f, indent=2)

print(f"Converted {len(original_maps)} original maps to reference maps")