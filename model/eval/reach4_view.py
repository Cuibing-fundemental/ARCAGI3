"""Self-contained offline maximum-handoff comparison with every observed action and 64x64 board."""
import argparse
import csv
import struct
import numpy as np
from collections import defaultdict
from reach4_core import *
from reach4_analysis import trusted
from reach4_verify import OUT


def dense(x):
    return json.dumps(x,separators=(",",":"),allow_nan=False,ensure_ascii=True)


def render_blob(row,frames):
    # The first block describes actions. Following it are the original native
    # 64x64 observations, two four-bit color indices per byte.
    doc=dense(row).encode()
    raw=bytearray(struct.pack("<I",len(doc)))
    raw.extend(doc)
    for i,(h,encoded) in enumerate(frames.items()):
        buf=zlib.decompress(base64.b64decode(encoded,validate=True))
        assert len(buf)==4096 and hashlib.sha256(buf).hexdigest()==h
        data=np.frombuffer(buf,dtype=np.uint8)
        assert data.max()<16
        raw.extend(((data[::2]<<4)|data[1::2]).tobytes())
    assert len(raw)==len(doc)+4+len(frames)*2048
    compressed=gzip.compress(raw,compresslevel=5,mtime=0)
    assert gzip.decompress(compressed)==raw
    return base64.b64encode(compressed).decode("ascii")


class Game:
    def __init__(self,name,row,images):
        self.name=name
        self.route=row["actions"]
        self.frames={}
        self.ids={}
        self.rules={}
        self.prefix=[self.image(h,images) for h in row["frames"]]
        self.runs=defaultdict(list)
        self.analysis=[]

    def image(self,h,store):
        if h not in self.ids:
            self.ids[h]=len(self.frames)
            self.frames[h]=store[h]
        return self.ids[h]

    def rule(self,stage,value):
        if stage=="repeat":return -1
        return self.rules.setdefault(value,len(self.rules))

    def add(self,stage,k,t,pred,outcome,branch,images,summary):
        status,n,first=outcome
        assert [k,status,n,first]==summary["attempts"][k-1]
        assert (k in summary["won"])==(status=="advance")
        assert len(self.runs[stage])==k-1
        if branch:
            assert branch["events"][0]==pred and self.route[t]!=pred[0]
            assert branch["status"]==status and n==len(branch["events"])
            moves=[[event[0],self.rule(stage,event[1]),self.image(h,images)]
                   for event,h in zip(branch["events"],branch["frames"],strict=True)]
        else:
            assert self.route[t]==pred[0]
            if k==1:assert status=="advance" and n==1
            else:assert self.runs[stage][-1][:2]==[status,n-1]
            moves=self.rule(stage,pred[1])
        self.runs[stage].append([status,n,moves])

    def pack(self):
        m=len(self.route)
        assert all(len(series)==m for series in self.runs.values())
        return render_blob(dict(actions=self.route,frames=self.prefix,images=len(self.frames),
                        rules=list(self.rules),series=self.runs,analysis=self.analysis),self.frames)


def produce(stages,dest):
    summary=read_json(dest/"results.json")
    assert stages==summary["stages"]
    games={}
    ids=keys("test")
    headers={n:dict(key=n,m=len(LEVELS[n]["path"]),source=LEVELS[n]["source"],
                    game=LEVELS[n]["game"],models={}) for n in ids}
    reference_hash=None
    for stage in stages:
        table=trusted(stage)
        path=HERE/"artifacts/reach4-study/repeat-ascending" if stage=="repeat" else ROOT/stage/"test"
        base=load(path/"prefixes.json.gz")
        previous=sha(path/"prefixes.json.gz")
        if reference_hash is None:
            reference_hash=previous
            games={n:Game(n,b,base["images"]) for n,b in base["bases"].items()}
        else:assert reference_hash==previous
        assert list(games)==ids
        for n,row in table.items():
            headers[n]["models"][stage]={k:v for k,v in row.items() if k in
                            ("k","points","won","contiguous","continuous_score","nonmonotone","full")}
        count=0
        for idx,group in enumerate(schedule(base["bases"]),1):
            layer=load(path/"parts"/f"{idx:03}.json.gz")
            branches={r["key"]:r for r in layer["trials"]}
            for (name,t),pred in zip(group,layer["predictions"],strict=True):
                games[name].add(stage,idx,t,pred,layer["results"][name],branches.get(name),
                                layer["images"],table[name])
                count+=1
        assert count==5863
        print("Integrated",stage,"attempts",count,"boards",sum(len(g.frames) for g in games.values()),flush=True)
    # These proofs are prepared only after every policy decision has been recorded.
    allowed=read_json(OUT/"checked/custom-ceiling.json")
    reference={(d["key"],r["k"]):r["solution"] for d in allowed["levels"] for r in d["records"]}
    with (dest/"paths.csv").open(encoding="utf-8-sig",newline="") as fp:
        for case in csv.DictReader(fp):
            key,k=case["key"],int(case["k"])
            game=games[key]
            assert len(game.analysis)==k-1
            route=reference[key,k]
            for s in stages:
                if game.runs[s][k-1][0]=="advance":assert route is not None
            game.analysis.append(dict(viable=int(case["viable"]),size=int(case["options"]),
               kept={s:int(case[s+"_kept"]) for s in stages},example=route))
    assert sum(len(g.analysis) for g in games.values())==787
    overview=dict(stages=stages,groups=summary["groups"],levels=list(headers.values()),
             paired={k:{c:{x:y for x,y in data.items() if x in ("delta","lo","hi","p","families")}
                  for c,data in summary["comparisons"][k].items()} for k in ("all","custom","official")})
    template=(OUT/"viewer-template.html").read_text(encoding="utf-8")
    assert template.count("@@HEADER@@")==template.count("@@BLOBS@@")==1
    html=template.replace("@@HEADER@@",dense(overview)).replace("@@BLOBS@@",dense({n:g.pack() for n,g in games.items()}))
    result=dest/"review.html"
    result.write_text(html,encoding="utf-8")
    print("Viewer",result.name,result.stat().st_size,sha(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    dest=OUT/"partial" if args.partial else OUT
    produce(read_json(dest/"results.json")["stages"],dest)
