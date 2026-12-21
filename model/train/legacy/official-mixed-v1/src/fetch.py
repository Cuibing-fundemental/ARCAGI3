import concurrent.futures,hashlib,json,time
from pathlib import Path
import requests
repo='magic-sword/arc_agi_3_public_demo_human_testing'
rev='455b7c58eaa9d5ea05f91cd1b5b603121599e758'
index=requests.get(f'https://hf-mirror.com/api/datasets/{repo}/tree/main/data',timeout=30).json()
dst=Path('data/human')
dst.mkdir(exist_ok=True)
def fetch(e):
    path=dst/Path(e['path']).name
    if path.exists() and path.stat().st_size==e['size']:return
    url=f'https://hf-mirror.com/datasets/{repo}/resolve/{rev}/{e["path"]}?download=true'
    for i in range(3):
        try:
            r=requests.get(url,stream=True,timeout=(10,40));r.raise_for_status()
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as f:
                for chunk in r.iter_content(1024*1024):f.write(chunk)
            assert tmp.stat().st_size==e['size']
            if e.get('lfs',{}).get('oid'):assert hashlib.sha256(tmp.read_bytes()).hexdigest()==e['lfs']['oid']
            tmp.replace(path);print('Ready',path,flush=True);return
        except Exception as ex:print(type(ex).__name__,str(ex).split('?')[0][:180],flush=True);time.sleep(2)
    raise RuntimeError(str(path))
Path('data/human-source.json').write_text(json.dumps(dict(repository=repo,revision=rev,files=index),indent=2))
with concurrent.futures.ThreadPoolExecutor(7) as p:list(p.map(fetch,index))
