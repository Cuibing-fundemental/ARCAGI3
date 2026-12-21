"""Fetch a pinned public ModelScope checkpoint for local low-memory training."""
import concurrent.futures, hashlib, json, os, time
from pathlib import Path
import requests
base="https://www.modelscope.cn/api/v1/models/Qwen/Qwen3.5-4B/repo"
folder=Path(__file__).resolve().parent/"artifacts"/"Qwen3.5-4B"
folder.mkdir(exist_ok=True,parents=True)
def download(f):
    name=f["Name"]
    path=folder/name
    if path.exists() and path.stat().st_size==f["Size"] and hashlib.file_digest(path.open("rb"),"sha256").hexdigest()==f["Sha256"]:
        return
    tmp=path.with_suffix(path.suffix+".part")
    for i in range(6):
        try:
            n=tmp.stat().st_size if tmp.exists() else 0
            url=base+"?Revision=master&FilePath="+name
            with requests.get(url,stream=True,headers={"Range":f"bytes={n}-"} if n else {},timeout=60) as response:
                response.raise_for_status()
                if response.status_code!=206: n=0
                with tmp.open("ab" if n else "wb") as stream:
                    for chunk in response.iter_content(1024*1024):
                        stream.write(chunk)
            assert tmp.stat().st_size==f["Size"],tmp.stat().st_size
            assert hashlib.file_digest(tmp.open("rb"),"sha256").hexdigest()==f["Sha256"]
            tmp.replace(path)
            print(name,"verified",flush=True)
            return
        except Exception as exc:
            print("retry",name,type(exc).__name__,flush=True)
            time.sleep(5)
    raise RuntimeError(name)

if __name__=="__main__":
    data=requests.get(base+"/files?Revision=master&Recursive=true",timeout=30).json()["Data"]["Files"]
    files=[f for f in data if f["Name"].endswith((".jinja",".json",".txt",".safetensors")) or f["Name"]=="LICENSE"]
    print("SHA",[(f["Name"],f["Sha256"]) for f in files])
    (folder/"provenance.json").write_text(json.dumps(files))
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(download,files))
