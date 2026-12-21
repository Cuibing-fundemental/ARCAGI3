import json
from pathlib import Path
from pipeline_new.store import Store
s=Store(); config=json.loads(Path('.local/run_1_to_5_config.json').read_text()); heads=s.heads(config['project_id'])
for number in ('1','2','3','4'):
 h=heads[number]; print('HEAD',json.dumps({'stage':number,'status':h['status'],'directory':h['directory'],'published_at':h['published_at']}))
 if number in ('2','3','4'):
  check=json.loads((Path(h['directory'])/'check_result.json').read_text()); print('CHECK_SUMMARY',json.dumps({k:v for k,v in check.items() if k not in ('cases','assumptions')}))
for number,name in [('2','game.py'),('3','adapter.py'),('4','curriculum.json')]:
 p=Path(heads[number]['directory'])/name
 print('ARTIFACT',number,name)
 for index,line in enumerate(p.read_text().splitlines(),1): print(f'{index:04d}: {line}')
