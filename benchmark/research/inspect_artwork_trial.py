"""Inspect the current artwork trial without changing its artifacts."""
from pathlib import Path
from pipeline_new.store import Store
from pipeline_new.common import read_json
import json
root=Path.cwd(); store=Store(root/'.local')
s=read_json(root/'.local/artwork_preview_state.json'); heads=store.heads(s['project_id'])
for stage,h in heads.items():
    print('STAGE',stage,h['directory'])
    p=Path(h['directory'])
    if stage=='1':
        a=read_json(p/'visual_assets.json'); m=read_json(p/'maps.json')
        print('ASSETS',len(a['assets']),'BINDINGS',len(a['bindings']))
        print('MAPS',[(v['id'],v.get('name')) for v in m['maps']])
        print('BINDINGS_SUMMARY',json.dumps(a['bindings'])[:12000])
    if stage=='2':
        r=read_json(p/'reference_maps.json')
        print('REFERENCE_MAPS',[(v['source_id'],v['map']['id']) for v in r['maps']])
    if stage=='3':
        a=read_json(p/'reference_frames.json')
        print('RENDERED',[(v['source_id'],len(v['pixels']),len(v['pixels'][0])) for v in a['frames']])
