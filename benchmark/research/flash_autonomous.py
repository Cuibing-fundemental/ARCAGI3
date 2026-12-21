"""Start and observe a fresh, unassisted LS20 acceptance run."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import httpx
from pipeline_new.common import file_hash, read_json, write_json
from pipeline_new.store import Store
from pipeline_new.secrets import Credentials

root = Path.cwd()
state_path = root / '.local/flash_autonomous_state.json'
store = Store(root / '.local')
base = 'http://127.0.0.1:8817'
if sys.argv[1] == 'start':
    assert not state_path.exists(), 'Acceptance state already exists'
    active = [t['id'] for p in store.projects() for t in store.tasks(p['id']) if t['status'] in {'running','queued','cancelling'}]
    assert not active, active
    # Restart only the verified loopback workbench, to load the new contract.
    pid = 5907
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    assert 'pipeline_new.cli serve --host 127.0.0.1 --port 8817' in command
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        try:
            httpx.get(base + '/api/meta', timeout=.3, trust_env=False)
            time.sleep(.1)
        except httpx.HTTPError:
            break
    with (root / '.local/webui-server.log').open('a') as log:
        process = subprocess.Popen([sys.executable, '-B', '-m', 'pipeline_new.cli', 'serve', '--host', '127.0.0.1', '--port', '8817'],
            cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(100):
        try:
            meta = httpx.get(base + '/api/meta', timeout=1, trust_env=False)
            meta.raise_for_status()
            assert 'max_repair_rounds' in meta.json()['default_budget']
            break
        except httpx.HTTPError:
            time.sleep(.1)
    old = read_json(root / '.local/flash_1_to_5_state.json')
    for profile_id in set(old['profiles'].values()):
        assert Credentials(store.root).get(profile_id)['model'] == 'deepseek-v4-flash'
    budget = {**old['budget'], 'max_repair_rounds': 6, 'total_seconds': 18000, 'teaching_stages': 5}
    manifest = {p.relative_to(root).as_posix(): file_hash(p) for name in ['pipeline_new','prompts','templates']
                for p in (root/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    with httpx.Client(base_url=base, headers={'X-Workbench':'1'}, timeout=45, trust_env=False) as client:
        response = client.post('/api/projects', json={'name':'LS20 Flash P0 autonomous fresh 2026-11-17'})
        response.raise_for_status(); project = response.json()
        assert project['contract_version'] == 2
        response = client.post('/api/projects/'+project['id']+'/tasks', json={
            'stage':1, 'continuous':True, 'profiles':old['profiles'], 'budget':budget})
        response.raise_for_status(); task=response.json()
    state={'project_id':project['id'], 'task_id':task['id'], 'model':'deepseek-v4-flash', 'budget':budget,
           'pipeline_manifest':manifest,'human_artifact_interventions':[], 'started_at':time.time(), 'server_pid':process.pid}
    write_json(state_path,state)
    print(json.dumps({k:v for k,v in state.items() if k!='pipeline_manifest'}),flush=True)
else:
    state=read_json(state_path);task=store.task(state['task_id'])
    events=[];cursor=0
    while rows:=store.events(task['id'],cursor):
        events.extend(rows);cursor=rows[-1]['id']
    output={k:task.get(k) for k in ['id','stage','status','usage','repair_rounds','error']}
    output['elapsed_seconds']=round(time.time()-state['started_at'])
    output['tool_error_count']=sum(e['kind']=='tool_error' for e in events)
    output['last_tool_errors']=[{'stage':e.get('stage'),'tool':e.get('tool'),'error':e.get('error','')[-650:]} for e in events if e['kind']=='tool_error' and e.get('stage')==task['stage']][-2:]
    output['heads']={k:v['status'] for k,v in store.heads(state['project_id']).items()}
    output['events']=[e for e in events if e['kind'] in {'stage_started','stage_complete','tool_error','automatic_repair','api_response','task_failed'}][-4:]
    if task.get('attempts'):
        work=Path(task['attempts'][-1]['directory'])/'work'
        output['work']=str(work)
        if (work/'search_results.json').is_file():
            rows=read_json(work/'search_results.json')['results']
            output['search']=[{k:r.get(k) for k in ['level_id','status','reason','missing_rules']} for r in rows]
    output['events'] = [{k:(str(v)[-600:] if k=='error' else v) for k,v in e.items() if k not in {'usage','progress','result','directory'}} for e in output['events']]
    print(json.dumps(output)[:12000],flush=True)



