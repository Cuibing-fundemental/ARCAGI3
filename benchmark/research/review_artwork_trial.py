"""Stop dependent work and request model-led correction of audited artwork."""
from pathlib import Path
import httpx,time,json
from pipeline_new.common import read_json,write_json
from pipeline_new.store import Store
root=Path.cwd(); store=Store(root/'.local'); path=root/'.local/artwork_preview_state.json'
s=read_json(path); task=store.task(s['tasks'][-1]['id'])
with httpx.Client(base_url='http://127.0.0.1:8817',headers={'X-Workbench':'1'},timeout=40,trust_env=False) as c:
    if task['status'] in {'running','queued','cancelling'}:
        r=c.post('/api/tasks/'+task['id']+'/cancel'); r.raise_for_status()
    for _ in range(100):
        if store.task(task['id'])['status'] in {'cancelled','failed','interrupted','complete'}:break
        time.sleep(.2)
    time.sleep(4)
    feedback='''Independent source audit found inaccurate extracted artwork despite format checks passing. Correct stage 1 only, preserving useful existing artifacts. The source sprites sfqyzhzkij (5x5), xvrpzkggig (64x64, currently truncated to 64x12), and irgjxweouz (1x29, currently 1x21) differ from visual_assets.json. Use an executed Python extractor against actual source Sprite.pixels to copy selected matrices exactly; never manually transcribe them. Validate every selected matrix against the loaded source before finish and retain the audit script/output. The model remains responsible for asset selection and semantic summaries.
Audit semantic descriptions against initialization and update code, not guessed names: palette 4 is dark gray, 3 gray, 5 black, 0 white; sfqyzhzkij is the moving two-tone token and must not be replaced with HUD shape pattern. Verify which source sprite is the HUD/presentation overlay versus world background. Describe how the actual HUD shape and target requirement glyphs receive shape, remapped color and rotation, their scale/layers, visibility and matching feedback. Do not change original artwork to make a guessed description true. Preserve all seven original maps and raw instances. Fix any such inconsistencies in core/additional rules and maps as well. Run full stage check after the pixel fidelity audit.'''
    r=c.post('/api/projects/'+s['project_id']+'/tasks',json={'stage':1,'continuous':False,'profiles':s['profiles'],'budget':s['budget'],'review_feedback':feedback});r.raise_for_status();new=r.json()
    s=read_json(path);s['tasks'].append({'stage':1,'id':new['id'],'review':True});s['status']='running';s.setdefault('interventions',[]).append({'reason':'Independent source audit found three inaccurate asset matrices and inaccurate semantic labels','feedback':feedback,'cancelled_task':task['id'],'review_task':new['id']});write_json(path,s)
print(json.dumps({'review_task':new['id'],'stage':1}))
