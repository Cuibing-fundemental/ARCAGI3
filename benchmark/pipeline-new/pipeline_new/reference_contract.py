"""Game-independent source capture and original-layout presentation acceptance.

Only stage one imports the source. Later checks consume captured data and frames.
Semantic classifications and bindings are authored by the extraction/game agents.
"""
from __future__ import annotations

import copy
from dataclasses import is_dataclass, replace
from pathlib import Path

from .common import canonical, confined, load_module, read_json, write_json

SCHEMA = "pipeline-new/reference-contract/v1"


def enabled(ctx):
    return ctx.get("require_reference_contract", False) and ctx.get("reference_preview", False)


def json_value(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError(f"Source data is not JSON-compatible: {type(value).__name__}")


def pointer(value, path):
    if path == "":
        return value
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError(f"Expected a JSON Pointer: {path!r}")
    for token in path[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        try:
            value = value[int(token)] if isinstance(value, (list, tuple)) else value[token]
        except (KeyError, IndexError, ValueError, TypeError):
            raise ValueError(f"Missing bound value at {path}") from None
    return value


def set_pointer(value, path, update):
    if not path or not path.startswith("/"):
        raise ValueError("Updates require a non-root JSON Pointer")
    parent_path, _, token = path.rpartition("/")
    parent = pointer(value, parent_path)
    token = token.replace("~1", "/").replace("~0", "~")
    parent[int(token) if isinstance(parent, list) else token] = copy.deepcopy(update)


def _object_update(value, path, update):
    if not path.startswith("/"):
        raise ValueError("Source attribute updates require an object pointer")
    tokens = path[1:].split("/")
    for token in tokens[:-1]:
        if token.startswith("__"):
            raise ValueError("Dunder attribute updates are forbidden")
        value = value[int(token)] if isinstance(value, list) else value[token] if isinstance(value, dict) else getattr(value, token)
    token = tokens[-1]
    if token.startswith("__"):
        raise ValueError("Dunder attribute updates are forbidden")
    if isinstance(value, (dict, list)):
        value[int(token) if isinstance(value, list) else token] = update
    else:
        if not hasattr(value, token):
            raise ValueError(f"Source attribute does not exist: {path}")
        setattr(value, token, update)


def _sprite(sprite):
    return {"name": sprite.name, "tags": list(sprite.tags or []), "x": sprite.x, "y": sprite.y,
            "layer": sprite.layer, "rotation": sprite.rotation, "scale": sprite.scale,
            "mirror_lr": sprite._mirror_lr, "mirror_ud": sprite._mirror_ud,
            "visible": sprite.is_visible, "pixels": json_value(sprite.pixels)}


def _frame(game):
    frame = json_value(game.camera.render(game.current_level.get_sprites()))
    if len(frame) != 64 or any(len(row) != 64 for row in frame):
        raise ValueError("Reference capture currently requires the ARC 64x64 output surface")
    return frame


def _new_source(factory, index, data=None, attributes=None, sprites=None):
    from arcengine import ARCBaseGame
    game = factory()
    if not isinstance(game, ARCBaseGame):
        raise ValueError("Select a factory returning the actual source ARCBaseGame")
    if data:
        original = game._clean_levels[index]._data
        if set(data) - original.keys():
            raise ValueError("Source probe cannot invent level parameters")
        original.update(copy.deepcopy(data))
    # ARCBaseGame.set_level does not itself restore the clean level. Some games
    # clone in on_set_level and others do not; both must see the same overrides.
    game._levels[index] = game._clean_levels[index].clone()
    game.set_level(index)
    _frame(game)  # Fix the source's actual stable layer order before instance selection.
    for path, value in (attributes or {}).items():
        _object_update(game, path, value)
    captured_instances = list(game.current_level.get_sprites())
    for change in sprites or []:
        sprite = captured_instances[change["index"]]
        if change.get("remove"):
            game.current_level.remove_sprite(sprite)
        elif "visible" in change:
            sprite.set_visible(change["visible"])
        else:
            raise ValueError("Sprite probes support removal or visibility changes")
    return game


def _visual_misclassifications(factory, maps, frames, declarations):
    """Observe successful source variants; never infer semantics from field names."""
    before = {row['id']: row['pixels'] for row in frames}
    violations = []
    for key, declaration in declarations.items():
        if declaration['visual']:
            continue
        observed = [row['parameters'][key] for row in maps if key in row['parameters']]
        found = False
        for row in maps:
            if key not in row['parameters']:
                continue
            original = row['parameters'][key]
            candidates = list(observed)
            if type(original) is bool:
                candidates.append(not original)
            elif type(original) in (int, float):
                candidates.extend([original - 1, original + 1])
                if original > 1:
                    candidates.append(original // 2 if type(original) is int else original / 2)
            unique = {canonical(value): value for value in candidates if canonical(value) != canonical(original)}
            for candidate in list(unique.values())[:8]:
                try:
                    changed = _frame(_new_source(factory, row['index'], {key: candidate}))
                except (ValueError, IndexError, KeyError, TypeError, AssertionError):
                    continue  # A source-rejected value is not a valid counterfactual.
                positions = [(x, y) for y in range(64) for x in range(64)
                             if changed[y][x] != before[row['id']][y][x]]
                if positions:
                    xs, ys = zip(*positions)
                    violations.append({'parameter': key, 'map_id': row['id'], 'source_value': original,
                        'variant': candidate, 'changed_region': [min(xs), min(ys), max(xs)+1, max(ys)+1]})
                    found = True
                    break
            if found:
                break
    return violations


def capture(ctx, spec=None, probes=(), declarations=None):
    if ctx["stage"] != 1 or "source_root" not in ctx:
        raise ValueError("Source capture is available only in stage one")
    work = Path(ctx["work"])
    spec = spec or read_json(work / "source_spec.json")
    module = load_module(confined(Path(ctx["source_root"]), spec["module"], existing=True))
    factory = getattr(module, spec["factory"])
    first = factory()
    maps, frames = [], []
    for index, clean in enumerate(first._clean_levels):
        game = _new_source(factory, index)
        pixels = _frame(game)
        source_id = f"level_{index + 1}"
        maps.append({"id": source_id, "index": index, "name": clean.name,
                     "parameters": json_value(clean._data), "grid_size": json_value(clean.grid_size),
                     "camera": {key: getattr(game.camera, "_" + key) for key in ("x", "y", "width", "height", "background", "letter_box")},
                     "instances": [_sprite(sprite) for sprite in game.current_level.get_sprites()]})
        frames.append({"id": source_id, "pixels": pixels})
    by_id = {row["id"]: row for row in maps}
    if declarations is not None:
        violations = _visual_misclassifications(factory, maps, frames, declarations)
        if violations:
            raise ValueError('Source parameters declared nonvisual actually change the source frame. '
                             'Mark visual=true and add source-backed probes; evidence=' + canonical(violations))
    probe_frames = []
    for probe in probes:
        if probe["map_id"] not in by_id:
            raise ValueError(f"Unknown source map for visual probe: {probe['id']}")
        game = _new_source(factory, by_id[probe["map_id"]]["index"], probe.get("source_data"),
                           probe.get("source_attributes"), probe.get("source_sprites"))
        probe_frames.append({"id": probe["id"], "pixels": _frame(game)})
    return {"schema_version": SCHEMA, "maps": maps}, {"maps": frames, "probes": probe_frames}


def capture_tool(ctx, module, factory):
    snapshot, frames = capture(ctx, {"module": module, "factory": factory})
    work = Path(ctx["work"])
    write_json(work / "source_spec.json", {"module": module, "factory": factory})
    write_json(work / "source_snapshot.json", snapshot)
    write_json(work / "source_frames.json", frames)
    return {"status": "passed", "maps": len(snapshot["maps"]),
            "snapshot": "source_snapshot.json", "note": "Summarize semantics; do not print full pixel matrices."}


def contract(ctx):
    root = Path(ctx["work"] if ctx["stage"] == 1 else ctx["inputs"]["1"])
    plan = read_json(root / "presentation_contract.json")
    if plan.get("schema_version") != SCHEMA:
        raise ValueError(f"presentation_contract.json must use {SCHEMA}")
    snapshot = read_json(root / "source_snapshot.json")
    declarations = plan.get("parameters", {})
    keys = {key for row in snapshot["maps"] for key in row["parameters"]}
    if set(declarations) != keys:
        raise ValueError(f"Classify every source parameter; missing={sorted(keys-set(declarations))}, extra={sorted(set(declarations)-keys)}")
    for key, entry in declarations.items():
        if not entry.get("description") or type(entry.get("initial")) is not bool or type(entry.get("visual")) is not bool:
            raise ValueError(f"Parameter {key} needs description and boolean initial/visual classifications")
    probes = plan.get("probes", [])
    if not probes or len({row["id"] for row in probes}) != len(probes):
        raise ValueError("Declare uniquely named counterfactual visual probes")
    for key, entry in declarations.items():
        if entry["visual"] and not any(key in probe.get("source_data", {}) or key in probe.get("parameters", []) for probe in probes):
            raise ValueError(f"Visual parameter lacks a source-backed contrast: {key}")
    for probe in probes:
        region = probe.get("region", [])
        if len(region) != 4 or any(type(value) is not int for value in region) or not (0 <= region[0] < region[2] <= 64 and 0 <= region[1] < region[3] <= 64):
            raise ValueError(f"Probe {probe['id']} needs a nonempty native-pixel region")
        if not probe.get("description") or not (probe.get("source_data") or probe.get("source_attributes") or probe.get("source_sprites")):
            raise ValueError("Visual probes need a description and actual source changes")
    return plan, snapshot


def validate_capture(ctx, maps):
    plan, saved = contract(ctx)
    expected, frames = capture(ctx, probes=plan["probes"], declarations=plan['parameters'])
    if canonical(saved) != canonical(expected):
        raise ValueError("source_snapshot.json differs from independent source capture; run capture_source again")
    rows = {row.id: row for row in maps.maps}
    if set(rows) != {row["id"] for row in saved["maps"]}:
        raise ValueError("maps.json must preserve every captured source level ID")
    for row in saved["maps"]:
        if canonical(rows[row["id"]].data.get("reference")) != canonical(row):
            raise ValueError(f"Preserve the complete captured layout in maps.data.reference: {row['id']}")
    originals = {row["id"]: row["pixels"] for row in frames["maps"]}
    for probe, frame in zip(plan["probes"], frames["probes"]):
        x0, y0, x1, y1 = probe["region"]
        before = originals[probe["map_id"]]
        if not any(before[y][x] != frame["pixels"][y][x] for y in range(y0, y1) for x in range(x0, x1)):
            raise ValueError(f"Source visual probe does not change its declared region: {probe['id']}")
    write_json(Path(ctx["work"]) / "source_frames.json", frames)
    return {"source_maps": len(saved["maps"]), "source_visual_probes": len(plan["probes"])}


def check_parameters(ctx, domain, rows):
    if not enabled(ctx):
        return
    plan, snapshot = contract(ctx)
    root = Path(ctx["work"] if ctx["stage"] == 2 else ctx["inputs"]["2"])
    package = read_json(root / "reference_bindings.json")
    if package.get("schema_version") != SCHEMA:
        raise ValueError(f"reference_bindings.json must use {SCHEMA}")
    bindings = package.get("maps", {})
    expected_ids = {row["id"] for row in snapshot["maps"]}
    if set(bindings) != expected_ids:
        raise ValueError(f"Bind every captured map exactly once; missing={sorted(expected_ids-set(bindings))}, extra={sorted(set(bindings)-expected_ids)}")
    references = {row["source_id"]: row["map"] for row in rows}
    errors = []
    for source in snapshot["maps"]:
        source_id = source["id"]; level = references[source_id]
        if canonical(level.get("reference")) != canonical(source):
            errors.append(f"Reference layout/parameters/instances were lost or changed: {source_id}")
        try:
            state = domain.serialize_state(domain.initial_game(copy.deepcopy(level), 0))
        except Exception as exc:
            errors.append(f"Reference initialization failed: {source_id}; {type(exc).__name__}: {exc}")
            continue
        fields = bindings[source_id]
        if set(fields) != set(source["parameters"]):
            errors.append(f"Bind every source parameter to a logical map field: {source_id}; "
                          f"missing={sorted(set(source['parameters'])-set(fields))}, extra={sorted(set(fields)-set(source['parameters']))}")
        for key, value in source["parameters"].items():
            if key in fields:
                errors.extend(_bound_value_errors(level, state, fields[key], value,
                    plan["parameters"][key]["initial"], f"{source_id}/{key}"))
    probes = package.get("probes", {})
    probe_ids = {probe["id"] for probe in plan["probes"]}
    if set(probes) != probe_ids:
        errors.append(f"Bind every source visual probe; missing={sorted(probe_ids-set(probes))}, extra={sorted(set(probes)-probe_ids)}")
    for probe in plan["probes"]:
        if probe["id"] not in probes:
            continue
        try:
            level = _probe_level(references[probe["map_id"]], probes[probe["id"]])
            state = _state_updates(domain.initial_game(copy.deepcopy(level), 0), probes[probe["id"]].get("state_updates", {}))
            serialized = domain.serialize_state(state)
            for key, expected in probe.get("source_data", {}).items():
                errors.extend(_bound_value_errors(level, serialized, bindings[probe["map_id"]][key], expected,
                    plan["parameters"][key]["initial"], f"probe {probe['id']}/{key}"))
        except Exception as exc:
            errors.append(f"Reference probe binding failed: {probe['id']}; {type(exc).__name__}: {exc}")
    if errors:
        # Report independent failures together so repairs do not require one model
        # round trip per map or parameter. Keep diagnostic payloads bounded.
        raise ValueError("Reference binding validation failed:\n" + "\n".join(errors[:100]) +
                         (f"\n{len(errors)-100} further errors omitted" if len(errors)>100 else ""))


def _bound_value_errors(level, state, binding, expected, initial, label):
    errors = []
    path = binding.get("map_path", "")
    if not path.startswith("/") or path.startswith("/reference"):
        return [f"Parameter bindings must name active logical fields, not archival metadata: {label}"]
    locations = [("parameter", level, path, "map_values")]
    if initial:
        locations.append(("initial state", state, binding.get("state_path"), "state_values"))
    for kind, container, path, values_key in locations:
        try:
            if not path:
                raise ValueError("Missing state_path")
            observed = _decode(pointer(container, path), binding.get(values_key))
            if canonical(observed) != canonical(expected):
                errors.append(f"Reference {kind} mismatch: {label} at {path}; "
                              f"expected={canonical(expected)[:300]}, observed={canonical(observed)[:300]}")
        except (KeyError, ValueError, TypeError) as exc:
            errors.append(f"Reference {kind} binding error: {label} at {path}; {exc}")
    return errors


def _probe_level(reference, binding):
    level = copy.deepcopy(reference)
    for path, value in binding.get("map_updates", {}).items():
        if path.startswith("/reference"):
            raise ValueError("Counterfactuals cannot alter archived source data")
        set_pointer(level, path, value)
    return level


def _decode(value, values):
    if values is None:
        return value
    if canonical(value) in values:
        return values[canonical(value)]
    if isinstance(value, list):
        return [_decode(item, values) for item in value]
    raise ValueError(f"No declared identity decoding for {value!r}")


def _state_updates(state, updates):
    result = copy.deepcopy(state)
    if is_dataclass(result):
        return replace(result, **updates)
    for key, value in updates.items():
        if not hasattr(result, key) or key.startswith("__"):
            raise ValueError(f"Unknown visual probe state attribute: {key}")
        setattr(result, key, copy.deepcopy(value))
    return result


def _pixels(value):
    value = json_value(value)
    if len(value) != 64 or any(len(row) != 64 for row in value) or any(type(v) is not int or not 0 <= v <= 15 for row in value for v in row):
        raise ValueError("Visual probe returned an invalid palette frame")
    return value


def compare_frame(actual, expected, name, region=(0, 0, 64, 64)):
    x0, y0, x1, y1 = region
    changed = [(x, y) for y in range(y0, y1) for x in range(x0, x1) if actual[y][x] != expected[y][x]]
    if changed:
        samples = [{"x": x, "y": y, "actual": actual[y][x], "expected": expected[y][x]} for x, y in changed[:8]]
        by_palette = {}
        for x, y in changed:
            by_palette.setdefault((expected[y][x], actual[y][x]), []).append((x, y))
        groups = []
        for (wanted, observed), points in sorted(by_palette.items(), key=lambda item: (-len(item[1]), item[0]))[:8]:
            xs, ys = zip(*points)
            bounds = [min(xs), min(ys), max(xs)+1, max(ys)+1]
            area = (bounds[2]-bounds[0]) * (bounds[3]-bounds[1])
            groups.append({"expected": wanted, "actual": observed, "count": len(points),
                           "bounds": bounds, "fills_bounds": len(points) == area,
                           "samples": [list(point) for point in dict.fromkeys(points[:2] + points[-2:])]})
        raise ValueError(f"Reference visual mismatch: {name}; {len(changed)} differing pixels in {list(region)}; "
                         f"samples={samples}; palette_groups={canonical(groups)}; "
                         f"omitted_palette_groups={max(0,len(by_palette)-8)}. "
                         "Bounds locate differences; they are not instructions to paint fixed rectangles. "
                         "Preserve native placement, palette, layering, glyphs and current state.")


def check_frames(ctx, domain, adapter, rows, frames):
    if not enabled(ctx):
        return {"original_pixel_parity_checked": False}
    plan, _ = contract(ctx)
    source_root = Path(ctx["inputs"]["1"])
    expected = read_json(source_root / "source_frames.json")
    before = {row["id"]: row["pixels"] for row in expected["maps"]}
    references = {row["source_id"]: row["map"] for row in rows}
    for frame in frames:
        compare_frame(frame["pixels"], before[frame["source_id"]], frame["source_id"])
    bindings = read_json(Path(ctx["inputs"]["2"]) / "reference_bindings.json")
    probes = bindings.get("probes", {})
    if set(probes) != {probe["id"] for probe in plan["probes"]}:
        raise ValueError("Bind every source visual probe to logical map/state updates")
    expected_probes = {row["id"]: row["pixels"] for row in expected["probes"]}
    evidence = []
    for probe in plan["probes"]:
        binding = probes[probe["id"]]
        level = _probe_level(references[probe["map_id"]], binding)
        game = adapter.create_adapter(domain, [level], 0)
        state = _state_updates(game.get_state(), binding.get("state_updates", {}))
        pixels = _pixels(game.render_state(state, level))
        compare_frame(pixels, expected_probes[probe["id"]], probe["id"], probe["region"])
        x0, y0, x1, y1 = probe["region"]
        if not any(pixels[y][x] != before[probe["map_id"]][y][x] for y in range(y0, y1) for x in range(x0, x1)):
            raise ValueError(f"Counterfactual did not update the corresponding pixels: {probe['id']}")
        evidence.append({"id": probe["id"], "region": probe["region"], "status": "passed"})
    write_json(Path(ctx["work"]) / "visual_check_result.json", {"status": "passed", "initial_maps": len(frames), "probes": evidence})
    return {"original_pixel_parity_checked": True, "source_visual_probes": len(evidence), "reference_maps": len(frames)}
