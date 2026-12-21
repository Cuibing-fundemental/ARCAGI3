import json
from pathlib import Path
import httpx
from pipeline_new.secrets import Credentials
from pipeline_new.agent import endpoint
s=json.loads(Path('.local/flash_1_to_5_state.json').read_text())
p=Credentials(Path('.local')).get(s['profiles']['1'])
with httpx.Client(timeout=45, trust_env=False) as c:
    for fields in ({'max_tokens':128},{'max_completion_tokens':128},{'max_tokens':128,'max_completion_tokens':128}):
        body={'model':p['model'],'messages':[{'role':'user','content':'Read the following test data, then reply OK. '+('abc ' * 6000)}],**fields}
        r=c.post(endpoint(p['base_url']),headers={'Authorization':'Bearer '+p['api_key']},json=body)
        result=r.json()
        print(json.dumps({'fields':fields,'status':r.status_code,'usage':result.get('usage'),'error':result.get('error'),'finish_reason':(result.get('choices') or [{}])[0].get('finish_reason')}),flush=True)
