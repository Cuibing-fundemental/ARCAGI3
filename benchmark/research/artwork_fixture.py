from pathlib import Path
p=Path('pipeline-new/tests/fixtures.py');s=p.read_text(encoding='utf-8');needle='    ctx = {"game_id": "fixture",';assert needle in s;s=s.replace(needle,'''    from pipeline_new.visual_assets import PALETTE
    write_json(Path(inputs["1"]) / "visual_assets.json", {
        "schema_version": "pipeline-new/visual-assets/v1", "game_id": "fixture",
        "summary": "Fixture visuals", "palette": PALETTE,
        "assets": {"player": {"description": "Player", "roles": ["player"], "usage": "Draw player", "pixels": [[9]]}},
        "bindings": [{"role": "player", "asset_ids": ["player"], "usage": "Draw current position"}]})
''' + needle);p.write_text(s,encoding='utf-8')
