"""Model-curated artwork packages and original-layout preview validation."""
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from .common import file_hash, read_json
from .models import Record

LEGACY_PALETTE = ['#ffffff', '#cccccc', '#999999', '#666666', '#333333', '#000000',
           '#e53aa3', '#ff4136', '#ff851b', '#0074d9', '#33cccc', '#2ecc40',
           '#ffdc00', '#800000', '#8f42cc', '#b28654']

# RGB components of the ARC SDK's arc_agi.rendering.COLOR_MAP, in index order.
PALETTE = ['#ffffff', '#cccccc', '#999999', '#666666', '#333333', '#000000',
           '#e53aa3', '#ff7bcc', '#f93c31', '#1e93ff', '#88d8f1', '#ffdc00',
           '#ff851b', '#921231', '#4fcc30', '#a356d6']


class VisualAsset(Record):
    description: str = Field(min_length=1)
    roles: list[str] = Field(min_length=1)
    usage: str = Field(min_length=1)
    pixels: list[list[int]] = Field(min_length=1)
    applicable_maps: list[str] = []
    metadata: dict[str, Any] = {}

    @model_validator(mode='after')
    def pixels_are_rectangular(self):
        width = len(self.pixels[0])
        if not width or any(len(row) != width for row in self.pixels):
            raise ValueError('Asset pixels must be a nonempty rectangular matrix')
        if any(type(value) is not int or not -128 <= value <= 15 for row in self.pixels for value in row):
            raise ValueError('Asset pixels must use signed transparency values or palette indices 0..15')
        return self


class VisualBinding(Record):
    role: str = Field(min_length=1)
    asset_ids: list[str] = Field(min_length=1)
    usage: str = Field(min_length=1)
    parameters: dict[str, Any] = {}
    applicable_maps: list[str] = []


class VisualAssets(Record):
    schema_version: Literal['pipeline-new/visual-assets/v1']
    game_id: str
    summary: str = Field(min_length=1)
    palette: list[str]
    assets: dict[str, VisualAsset] = Field(min_length=1)
    bindings: list[VisualBinding] = Field(min_length=1)
    notes: list[str] = []


def validate_assets(path, game_id, map_ids, *, allow_legacy=False):
    package = VisualAssets.model_validate(read_json(path))
    if package.game_id != game_id:
        raise ValueError('Visual asset game identity mismatch')
    colors = [color.lower() for color in package.palette]
    if colors != PALETTE and not (allow_legacy and colors == LEGACY_PALETTE):
        raise ValueError('Use the fixed ARC/WebUI palette, not a new RGB interpretation of its indices')
    for asset in package.assets.values():
        if set(asset.applicable_maps) - map_ids:
            raise ValueError('Visual asset refers to unknown original maps')
    for binding in package.bindings:
        if set(binding.asset_ids) - package.assets.keys():
            raise ValueError(f'Visual binding {binding.role} references missing assets')
        if set(binding.applicable_maps) - map_ids:
            raise ValueError('Visual binding refers to unknown original maps')
    return package


def stage1_files(ctx):
    names = {'core_rules.json', 'additional_rules.json'}
    if ctx.get('require_visual_assets'):
        names.add('visual_assets.json')
    if ctx.get('reference_preview'):
        names.add('maps.json')
    if ctx.get('require_course_visual'):
        names.add('visual_probe_layout.json')
    from .reference_contract import enabled
    if enabled(ctx):
        names.update({'source_snapshot.json', 'presentation_contract.json'})
    return names


def required_files(ctx, base):
    names = list(base[ctx['stage']])
    if ctx.get('require_course_visual') and ctx['stage'] in (1, 2):
        names.append({1: 'visual_probe.json', 2: 'visual_probe_map.json'}[ctx['stage']])
    if ctx.get('require_visual_assets') and ctx['stage'] in {1, 3}:
        names.append('visual_assets.json')
    if ctx.get('reference_preview') and ctx['stage'] == 2:
        names.append('reference_maps.json')
    from .reference_contract import enabled
    if enabled(ctx):
        if ctx['stage'] == 1:
            names.extend(['source_spec.json', 'source_snapshot.json', 'presentation_contract.json'])
        elif ctx['stage'] == 2:
            names.append('reference_bindings.json')
    return names


def reference_maps(ctx, domain, logical_maps):
    root = Path(ctx['work'] if ctx['stage'] == 2 else ctx['inputs']['2'])
    package = read_json(root / 'reference_maps.json')
    original = read_json(Path(ctx['inputs']['1']) / 'maps.json')
    expected = {row['id'] for row in original['maps']}
    rows = package['maps']
    if package.get('game_id') != ctx['game_id'] or len(rows) != len(expected) or {row['source_id'] for row in rows} != expected:
        raise ValueError('reference_maps must convert every original map exactly once')
    ids = set()
    for row in rows:
        level = row['map']
        logical_maps.validate(level)
        if level['id'] in ids:
            raise ValueError('Reference preview map IDs must be unique')
        ids.add(level['id'])
        errors = domain.validate_level(level)
        if errors:
            raise ValueError(f"Invalid reference map {row['source_id']}: {errors}")
        if set(domain.exposed_rules(level)) != logical_maps.exposed_rules(level):
            raise ValueError(f"Reference map exposure mismatch: {row['source_id']}")
        domain.serialize_state(domain.initial_game(level, 0))
    from .reference_contract import check_parameters
    check_parameters(ctx, domain, rows)
    return rows


def check_bundled_assets(ctx):
    if ctx.get('require_visual_assets'):
        source = Path(ctx['inputs']['1']) / 'visual_assets.json'
        bundled = Path(ctx['work']) / 'visual_assets.json'
        if not bundled.is_file() or file_hash(source) != file_hash(bundled):
            raise ValueError('Keep the stage1 visual_assets.json copy unchanged beside adapter.py')
