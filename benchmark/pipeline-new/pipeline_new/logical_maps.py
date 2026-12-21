"""Stage-owned logical map schemas, rule exposure, and structural comparison."""
from __future__ import annotations

import copy
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from .common import canonical, read_json
from .models import ExampleMaps, MapProtocol


def without_rule_labels(value):
    if isinstance(value, dict):
        return {key: [] if key == "rule_ids" else without_rule_labels(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_rule_labels(item) for item in value]
    return copy.deepcopy(value)


def _check_schema(schema, label):
    def references(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"$ref", "$dynamicRef"} and (not isinstance(item, str) or not item.startswith("#")):
                    raise ValueError(f"{label} must use local JSON Schema references only")
                references(item)
        elif isinstance(value, list):
            for item in value:
                references(item)
    references(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Invalid {label}: {exc.message}") from exc
    return Draft202012Validator(schema)


def _pointer(level, pointer):
    if not pointer.startswith("/"):
        raise ValueError("Map field paths must be nonempty JSON Pointers starting with /")
    value = level
    try:
        for token in pointer[1:].split("/"):
            if "~" in token.replace("~0", "").replace("~1", ""):
                raise ValueError("Invalid JSON Pointer escape")
            key = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                if not key.isascii() or not key.isdigit() or len(key) > 1 and key.startswith("0"):
                    raise ValueError("Invalid JSON Pointer array index")
                value = value[int(key)]
            else:
                value = value[key]
        return value
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Logical map is missing protocol field {pointer}") from exc


class LogicalMaps:
    def __init__(self, protocol: MapProtocol, examples: ExampleMaps, rules):
        self.protocol, self.maps = protocol, examples.maps
        if protocol.game_id != examples.game_id:
            raise ValueError("Map protocol and example maps have different game IDs")
        if protocol.map_schema.get("type") != "object":
            raise ValueError("map_schema must describe a JSON object")
        logic_ids = {key for key, rule in rules.items() if rule.scope == "logic"}
        if logic_ids - protocol.rule_bindings.keys() or protocol.rule_bindings.keys() - rules.keys():
            raise ValueError("map_protocol.rule_bindings must cover every logic rule and contain no unknown rules")
        # Older protocols may include cosmetic bindings. They have no Domain
        # exposure or path-coverage meaning, even if their predicate is always true.
        protocol = protocol.model_copy(update={"rule_bindings": {
            key: binding for key, binding in protocol.rule_bindings.items() if key in logic_ids}})
        self.protocol = protocol
        for paths in (protocol.variant_fields, protocol.unordered_fields):
            if len(set(paths)) != len(paths) or any(not path.startswith("/") for path in paths):
                raise ValueError("Map protocol field paths must be unique JSON Pointers")
        if any(set(path.split("/")) & {"id", "rule_ids"} for path in protocol.variant_fields):
            raise ValueError("variant_fields cannot use IDs or rule annotation labels as structural evidence")
        self.validator = _check_schema(protocol.map_schema, "map_schema")
        self.exposure = {key: _check_schema(binding.exposure_schema, f"rule binding {key}")
                         for key, binding in protocol.rule_bindings.items()}
        ids = set()
        for level in self.maps:
            self.validate(level)
            if level["id"] in ids:
                raise ValueError("Duplicate logical example map ID")
            ids.add(level["id"])

    def validate(self, level):
        if not isinstance(level, dict) or not isinstance(level.get("id"), str) or not level["id"]:
            raise ValueError("Logical maps must be objects with a nonempty string id")
        canonical(level)
        try:
            error = next(self.validator.iter_errors(level), None)
        except Exception as exc:
            raise ValueError(f"Logical map schema could not be resolved: {exc}") from exc
        if error is not None:
            path = "/" + "/".join(str(item) for item in error.absolute_path)
            raise ValueError(f"Logical map {level['id']} violates map_schema at {path}: {error.message}")
        for pointer in self.protocol.variant_fields:
            _pointer(level, pointer)
        for pointer in self.protocol.unordered_fields:
            if not isinstance(_pointer(level, pointer), list):
                raise ValueError(f"unordered_fields must point to arrays: {pointer}")
        self.exposed_rules(level)

    def exposed_rules(self, level):
        try:
            result = {key for key, validator in self.exposure.items() if validator.is_valid(level)}
            physical = without_rule_labels(level)
            stripped = {key for key, validator in self.exposure.items() if validator.is_valid(physical)}
        except Exception as exc:
            raise ValueError(f"Rule exposure schema could not be evaluated: {exc}") from exc
        if result != stripped:
            raise ValueError("Rule exposure schemas must not depend on rule_ids annotations")
        return result

    def structural_map(self, level):
        def normalize(value, path):
            if isinstance(value, dict):
                return {key: normalize(item, path + "/" + key.replace("~", "~0").replace("/", "~1"))
                        for key, item in value.items() if key not in {"id", "rule_ids"}}
            if isinstance(value, list):
                result = [normalize(item, path + "/" + str(index)) for index, item in enumerate(value)
                          if not (isinstance(item, dict) and (item.get("decorative") is True
                                  or isinstance(item.get("properties"), dict) and item["properties"].get("decorative") is True))]
                return sorted(result, key=canonical) if path in self.protocol.unordered_fields else result
            return value
        return {pointer: normalize(_pointer(level, pointer), pointer) for pointer in self.protocol.variant_fields}


def load_logical_maps(directory: Path, game_id, rules):
    protocol = MapProtocol.model_validate(read_json(directory / "map_protocol.json"))
    examples = ExampleMaps.model_validate(read_json(directory / "example_maps.json"))
    if protocol.game_id != game_id or examples.game_id != game_id:
        raise ValueError("Logical map game identity mismatch")
    return LogicalMaps(protocol, examples, rules)
