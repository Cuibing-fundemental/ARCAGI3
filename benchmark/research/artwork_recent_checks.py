from pathlib import Path
from pipeline_new.common import read_json
from pipeline_new.store import Store
import json
s=read_json(Path('.local/artwork_preview_state.json')); store=Store(Path('.local'));events=[];cursor=0
while rows:=store.events(s['tasks'][-1]['id'],cursor):events.extend(rows);cursor=rows[-1]['id']
for e in [e for e in events if e['kind'] in {'tool_result','tool_error','check_started','check_complete'}][-5:]:
    print(json.dumps(e)[-1800:])
