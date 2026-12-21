"""Read stored frame comparisons without executing generated code or altering tasks."""
from pathlib import Path
from datetime import datetime, timezone
import json,sys

root=Path(__file__).resolve().parent
run=json.loads((root/'reference_contract_run_state.json').read_text())
first=[task for task in run['tasks'] if task['stage']==1][-1]
third=[task for task in run['tasks'] if task['stage']==3][-1]
source_path=max((root/'tasks'/first['id']).glob('stage1-*/work/source_frames.json'),key=lambda p:p.stat().st_mtime)
paths=list((root/'tasks'/third['id']).glob('stage3-*/work/reference_frames.json'))
if not paths:
    print(json.dumps({'status':run['status'],'frames_available':False}))
    raise SystemExit()
actual_path=max(paths,key=lambda p:p.stat().st_mtime)
source={row['id']:row['pixels'] for row in json.loads(source_path.read_text())['maps']}
actual=json.loads(actual_path.read_text())['frames']
differences=[{'id':row['source_id'],'different_pixels':sum(a!=b for left,right in zip(source[row['source_id']],row['pixels']) for a,b in zip(left,right))} for row in actual]
print(json.dumps({'status':run['status'],'task_id':third['id'],
    'rendered_at':datetime.fromtimestamp(actual_path.stat().st_mtime,timezone.utc).isoformat(),
    'maps':differences,'total_different_pixels':sum(row['different_pixels'] for row in differences)}))
if len(sys.argv)>1:
    output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=True)
    rows=[{'source_id':row['source_id'],'pixels_different':differences[index]['different_pixels'],
           'original':source[row['source_id']],'adapter':row['pixels']} for index,row in enumerate(actual)]
    (output/'comparison_data.json').write_text(json.dumps({'status':'in_progress','maps':rows}),encoding='utf-8')
