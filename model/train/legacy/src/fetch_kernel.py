"""Fetch the exact pip-selected wheel in byte ranges and check the index digest."""
import concurrent.futures
import hashlib
import html.parser
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit, unquote
import requests

root=Path(os.environ["ROOT"])
log=(root/"logs/triton-install.log").read_text()
url=re.search(r"Downloading (http[^ ]+)",log).group(1)
name=Path(urlsplit(url).path).name
directory=root/"cache/wheels"
directory.mkdir(exist_ok=True)
dest=directory/name
index=requests.get("http://mirrors.aliyun.com/pypi/simple/triton/",timeout=15)
index.raise_for_status()
urls=re.findall(r'href="([^"]+)"',index.text)
expected=next(link.rsplit("#sha256=",1)[1] for link in urls if name+"#sha256=" in unquote(link))
response=requests.get(url,headers={"Range":"bytes=0-0"},timeout=10)
assert response.status_code==206
size=int(response.headers["Content-Range"].split("/")[-1])
temporary=dest.with_suffix(".part")
with temporary.open("wb") as f: f.truncate(size)
def fetch(part):
    lo=size*part//12
    hi=size*(part+1)//12-1
    for attempt in range(3):
        try:
            with requests.get(url,headers={"Range":f"bytes={lo}-{hi}"},stream=True,timeout=30) as response,temporary.open("r+b") as f:
                assert response.status_code==206 and response.headers["Content-Range"]==f"bytes {lo}-{hi}/{size}"
                f.seek(lo)
                for chunk in response.iter_content(256*1024): f.write(chunk)
                assert f.tell()==hi+1
            return
        except Exception:
            if attempt==2: raise
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
    list(pool.map(fetch,range(12)))
with temporary.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==expected
temporary.rename(dest)
print("Verified wheel",dest,expected)
