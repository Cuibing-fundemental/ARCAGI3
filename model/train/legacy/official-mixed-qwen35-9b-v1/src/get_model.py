from pathlib import Path
import json, hashlib, requests, os
run=Path.cwd()
dest=run.parent/'models/modelscope/Qwen3.5-9B'
dest.mkdir(exist_ok=True)
cache=Path('/root/autodl-tmp/models/Qwen3.5-9B')
manifest=json.loads((run/'data/modelscope-files.json').read_text())['Data']['Files']
for r in manifest:
    if r['Type']!='blob':continue
    name=r['Path'];p=dest/name;p.parent.mkdir(exist_ok=True,parents=True)
    source=cache/name
    def matches(x):
        if not x.is_file() or x.stat().st_size!=r['Size']:return False
        with x.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==r['Sha256']
    if not matches(p):
        if matches(source):
            os.link(source,p)
        else:
            url=f"https://modelscope.cn/models/Qwen/Qwen3.5-9B/resolve/{r['Revision']}/{name}"
            tmp=p.with_suffix('.download')
            with requests.get(url,stream=True,timeout=(20,120)) as response,tmp.open('wb') as out:
                response.raise_for_status()
                for chunk in response.iter_content(2**20):out.write(chunk)
            assert matches(tmp),name
            tmp.replace(p)
    print('Verified',name,r['Size'],flush=True)
(run/'logs/model.ready').touch()
