import json
import httpx
with httpx.Client(base_url='http://127.0.0.1:8817', timeout=10, trust_env=False) as client:
    print('META', json.dumps(client.get('/api/meta').json(), ensure_ascii=True))
    print('PROFILES', json.dumps(client.get('/api/profiles').json(), ensure_ascii=True))
    for project in client.get('/api/projects').json():
        data = client.get('/api/projects/' + project['id']).json()
        print('PROJECT', json.dumps({k: data.get(k) for k in ('id','name','game_id','source_digest','heads')}, ensure_ascii=True))
        for task in data['tasks'][:12]:
            print('TASK', json.dumps({k: task.get(k) for k in ('id','stage','start_stage','status','profiles','budget','created_at','error')}, ensure_ascii=True))
