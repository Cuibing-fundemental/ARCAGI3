import concurrent.futures,hashlib,json,time,os
from pathlib import Path
import requests
s=json.load(open('data/human-source.json')); ds=Path('data/human');cache=Path('data/ranges');cache.mkdir(exist_ok=True)
jobs=[];size=2*1024*1024
for e in s['files']:
    name=Path(e['path']).name
    if not (ds/name).exists():
        jobs.extend((e,start,min(e['size'],start+size)-1) for start in range(0,e['size'],size))
def fetch(job):
    e,start,end=job
    part=cache/(Path(e['path']).name+f'.{start}')
    if part.exists() and part.stat().st_size==end-start+1:return
    u=f"https://hf-mirror.com/datasets/{s['repository']}/resolve/{s['revision']}/{e['path']}?range_start={start}"
    for i in range(5):
        try:
            r=requests.get(u,headers={'Range':f'bytes={start}-{end}'},timeout=(12,30))
            assert r.status_code==206 and r.headers.get('Content-Range')==f"bytes {start}-{end}/{e['size']}" and len(r.content)==end-start+1,(r.status_code,r.headers.get('Content-Range'))
            part.write_bytes(r.content);return
        except Exception:
            if i==4:raise
            time.sleep(1+i)
with concurrent.futures.ThreadPoolExecutor(20) as pool:
    for i,_ in enumerate(pool.map(fetch,jobs)):
        if i%20==0:print('Range',i,len(jobs),flush=True)
for e in s['files']:
    name=Path(e['path']).name; dest=ds/name
    if dest.exists():continue
    tmp=cache/(name+'.joined')
    with tmp.open('wb') as f:
        for start in range(0,e['size'],size):f.write((cache/(name+f'.{start}')).read_bytes())
    assert hashlib.sha256(tmp.read_bytes()).hexdigest()==e['lfs']['oid']
    tmp.replace(dest)
print('Shards verified',flush=True)
