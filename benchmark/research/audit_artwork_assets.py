"""Audit selected asset pixels against the original sprite definitions."""
from pathlib import Path
from pipeline_new.common import read_json, load_module, write_json
from pipeline_new.store import Store
root=Path.cwd(); store=Store(root/'.local')
s=read_json(root/'.local/artwork_preview_state.json'); h=store.heads(s['project_id'])['1']
a=read_json(Path(h['directory'])/'visual_assets.json')
m=load_module(root/'examples/ls20/source/ls20.py')
rows=[]
for name,asset in a['assets'].items():
    if name not in m.sprites:
        rows.append({'id':name,'status':'no_source_id'});continue
    expected=m.sprites[name].pixels.tolist(); actual=asset['pixels']
    rows.append({'id':name,'matches':actual==expected,'source_size':[len(expected[0]),len(expected)],'asset_size':[len(actual[0]),len(actual)]})
write_json(root/'.local/artwork_preview/asset_audit.json',rows)
print('ASSET_AUDIT',len(rows),'exact',sum(r.get('matches',False) for r in rows))
print('DIFFERENCES',[r for r in rows if not r.get('matches')])
