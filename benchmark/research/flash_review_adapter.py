import json, os, signal, subprocess, sys, time
from pathlib import Path
import httpx
from pipeline_new.common import write_json
root=Path.cwd(); path=root/'.local/flash_1_to_5_state.json'; state=json.loads(path.read_text()); base='http://127.0.0.1:8817'; headers={'X-Workbench':'1'}
with httpx.Client(base_url=base,headers=headers,timeout=30,trust_env=False) as c:
    current=state['tasks'][-1]['task_id']; r=c.post('/api/tasks/'+current+'/cancel');r.raise_for_status()
    for p in c.get('/api/projects').json():
        tasks=c.get('/api/projects/'+p['id']).json()['tasks']
        assert not any(t['status'] in {'running','queued','cancelling'} for t in tasks),'Other active tasks prevent restart'
pids=[]
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try: args=(proc/'cmdline').read_bytes().split(b'\0')
    except OSError:continue
    if b'pipeline_new.cli' in args and b'8817' in args:pids.append(int(proc.name))
assert len(pids)==1,pids
os.kill(pids[0],signal.SIGTERM)
for _ in range(100):
    if not Path('/proc/'+str(pids[0])).exists():break
    time.sleep(.1)
with (root/'.local/webui-server.log').open('a') as log:
    proc=subprocess.Popen([sys.executable,'-B','-m','pipeline_new.cli','serve','--host','127.0.0.1','--port','8817'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(100):
    try:httpx.get(base+'/api/meta',timeout=2,trust_env=False).raise_for_status();break
    except httpx.HTTPError:time.sleep(.1)
feedback='''Independent rendering review of the published adapter:
1. Player color_idx and each goal color are ignored: all use P_PLAYER. Give the four logical colors distinct visible colors, including goal requirements.
2. Symmetric shape patterns lose rotation identity. Add explicit orientation cues so every decision-relevant rotation remains distinguishable, including square/circle shapes. Keep shape identity clear.
3. Collectibles and modifiers are drawn from static lists even after collection. Use state.collected and its actual item IDs to hide consumed objects.
4. Conditional holes/platforms are always drawn the same even after their associated goal is completed. Render their current state; do not change game logic.
5. Conveyor directions and locked block required_shape are not visible. Draw direction cues and required identities.
6. Lives and remaining steps are absent. Add a compact visible resource display, preserving the playable map.
7. Preserve the fog information constraint (radius 20 in logical coordinates) and retain all six action mappings.
Keep current correct code; apply focused edits. Author and execute contrastive render checks: changing only player color, player rotation on a symmetric shape, goal color, steps or lives changes the appropriate visible frame; collecting an item removes its visible pixels; differently directed conveyors look different. Use actual 64x64 frames and fixed check, then finish. Do not use the original game source.
'''
with httpx.Client(base_url=base,headers=headers,timeout=30,trust_env=False) as c:
 r=c.post('/api/projects/'+state['project_id']+'/tasks',json={'stage':3,'profiles':state['profiles'],'budget':state['budget'],'review_feedback':feedback});r.raise_for_status();task=r.json()
state['tasks'].append({'stage':3,'task_id':task['id']});write_json(path,state)
print(json.dumps({'task_id':task['id'],'stage':3,'status':task['status'],'server_pid':proc.pid}))
