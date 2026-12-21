"""Export completed stage-3 frames and compare initial palette-index pixels."""
from pathlib import Path
from pipeline_new.common import read_json,write_json,file_hash
from pipeline_new.store import Store
root=Path.cwd();out=root/'.local/artwork_preview';store=Store(root/'.local')
s=read_json(root/'.local/artwork_preview_state.json');heads=store.heads(s['project_id'])
assert set(heads)=={'1','2','3'} and all(h['status']=='complete' for h in heads.values())
r=read_json(Path(heads['3']['directory'])/'reference_frames.json')
r['frames'].sort(key=lambda f:int(f['source_id'].split('_')[-1]))
original=read_json(out/'original_frames.json')['frames']
assert [v['source_id'] for v in r['frames']]==[f'level_{i+1}' for i in range(7)]
write_json(out/'adapter_frames.json',r)
rows=[]
for old,new in zip(original,r['frames']):
    a=old['pixels'];b=new['pixels'];assert len(a)==len(b)==64 and all(len(row)==64 for row in a+b)
    changed=sum(x!=y for ar,br in zip(a,b) for x,y in zip(ar,br))
    rows.append({'source_id':new['source_id'],'changed_pixels':changed,'total_pixels':4096,'exact_match':changed==0})
manifest_changes=[name for name,value in s['manifest'].items() if not (root/name).exists() or file_hash(root/name)!=value]
write_json(out/'comparison_metrics.json',{'project_id':s['project_id'],'model':s['model'],'stages':[1,2,3],'maps':rows,'interventions':s.get('interventions',[]),'implementation_changes_during_run':manifest_changes,'heads':{k:v['directory'] for k,v in heads.items()}})
print(rows)
