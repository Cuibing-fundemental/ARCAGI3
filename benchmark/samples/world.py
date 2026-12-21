"""Native game boundary. No policy or training logic."""
from pathlib import Path
import hashlib, json, sys
from collections import Counter, defaultdict
import numpy as np

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"inputs"
ROOT=HERE.parent
REMOTE=(ROOT/"official-mixed-v1/data").is_dir()
DB=ROOT/"official-mixed-v1/data" if REMOTE else LOCAL
DS=HERE/"datasets"
RULE_SRC=ROOT/"rule-sft-20261214" if REMOTE else LOCAL
sys.path[:0]=[str(ROOT/"data/pipeline" if REMOTE else LOCAL),str(RULE_SRC)]
from pipeline_new.common import load_module, read_json
from arcengine import ARCBaseGame, ActionInput, GameAction
if REMOTE:
    sys.modules["pipeline_new.rendering"]=load_module(ROOT/"official-mixed-v1/src/rendering_snapshot.py",prefix="pipeline_new.render")

def digest(grid):
    return hashlib.sha256(np.asarray(grid,np.uint8).tobytes()).hexdigest()

def save(path, obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,separators=(",",":"),allow_nan=False))
    tmp.replace(path)

def registry():
    anchors=read_json(DB/("anchors.json" if REMOTE else "official_anchors.json"))
    paths=read_json(DB/"official_paths.json")
    count=Counter(k.split("-")[0] for k in paths)
    spec={}
    for key in sorted(paths):
        g=key.split("-")[0]
        idx=int(key[-2:])-1
        cutoff=(count[g]+1)//2
        split="test" if idx>=cutoff else ("dev" if idx+1==cutoff and cutoff>=4 else "train")
        assert anchors[key]["verified"]
        spec[key]=dict(source="official",game=g,index=idx,start=anchors[key]["initial_frame"],
                       split=split,budget=256,path=paths[key]["actions"])
    base=DB/("designed" if REMOTE else "custom")
    for d in sorted(base.iterdir()):
        if not d.is_dir(): continue
        for v in "abc":
            course=read_json(d/(("playable-" if REMOTE else "")+v+".json"))
            for idx,(level,record,limit) in enumerate(zip(course["levels"],course["verification"],course["input_limits"],strict=True)):
                key=f"{d.name}-{v}-{idx+1:02d}"
                split="test" if v=="c" else "dev" if v=="b" and idx in (1,4) else "train"
                spec[key]=dict(source="custom",game=d.name,index=idx,start=record["frame_hashes"][0],split=split,
                    budget=limit,level=level,path=record["actions"],hashes=record["frame_hashes"])
    assert len(spec)==453 and len(paths)==183
    return spec

LEVELS=registry()
def group(key):
    r=LEVELS[key]
    return r["source"]+"-"+r["game"]

def keys(split):
    return [k for k,r in LEVELS.items() if r["split"]==split]

def setup(r):
    g=r["game"]
    if r["source"]=="official":
        path=next((DB/"official"/g).glob("*/*.py")) if REMOTE else DB/"official"/(g+".py")
        mod=load_module(path)
        cls,=[c for c in vars(mod).values() if isinstance(c,type) and c.__module__==mod.__name__ and issubclass(c,ARCBaseGame)]
        engine=cls()
        initial=engine.perform_action(ActionInput(id=GameAction.RESET),raw=True)
        idx=r["index"]
        if idx:
            engine._score=idx
            engine.set_level(idx)
            frame=engine.camera.render(engine.current_level.get_sprites())
        else:
            frame=initial.frame[-1]
        assert engine.level_index==idx
    else:
        loc=DB/("designed" if REMOTE else "custom")/g
        game=load_module(loc/("stage2/game.py" if REMOTE else "game.py"))
        adapter=load_module(loc/("stage3/adapter.py" if REMOTE else "adapter.py"))
        engine=adapter.create_adapter(game.create_game(),[r["level"]],0)
        engine.set_level_input_limits([r["budget"]])
        frame=engine.perform_action(ActionInput(id=GameAction.RESET),raw=True).frame[-1]
        assert engine.game_model.coordinate_clicks or 6 not in engine.get_actions()
    return engine,np.array(frame,np.uint8)

def valid(engine,source):
    return list(engine.get_actions() if source=="custom" else engine._available_actions)

def step(engine,a,source,index):
    if source=="custom":
        cmd=engine.to_arc_action(a)
    elif a>=4096:
        cmd=ActionInput(id=GameAction.ACTION6,data={"x":a%64,"y":(a//64)%64})
    else:
        cmd=ActionInput(id=GameAction.from_id(a))
    res=engine.perform_action(cmd,raw=True)
    won=res.levels_completed>index or engine.level_index>index or res.state.value=="WIN"
    state="advance" if won else "lost" if res.state.value=="GAME_OVER" else "running"
    return np.array(res.frame[-1],np.uint8),state

class Episode:
    def __init__(self,key):
        self.key=key
        self.source=LEVELS[key]["source"]
        self.budget=LEVELS[key]["budget"]
        self.engine,self.grid=setup(LEVELS[key])
        self.index=self.engine.level_index
        assert digest(self.grid)==LEVELS[key]["start"],key
        self.status="running"
        self.history=[]
        self.frames=[self.grid]

    def legal(self):
        return valid(self.engine,self.source)

    def play(self,a):
        assert self.status=="running" and type(a)==int
        assert (a if a<4096 else 6) in self.legal() and a!=6 and a<8192,(self.key,a,self.legal())
        self.grid,self.status=step(self.engine,a,self.source,self.index)
        self.history.append(a)
        self.frames.append(self.grid)
        if self.status=="running" and len(self.history)>=self.budget:
            self.status="budget"

    def prefix(self,n):
        assert n<=len(LEVELS[self.key]["path"])
        for a in LEVELS[self.key]["path"][:n]:
            self.play(a)
        assert self.status=="running"
        return self

def cache_group(name):
    with np.load(DS/(name+".npz")) as z:
        return z["frames"],json.loads(str(z["meta"]))

def replay(name):
    frames,meta=[],[]
    for k,r in LEVELS.items():
        if group(k)!=name: continue
        e=Episode(k)
        for t,a in enumerate(r["path"]):
            h=digest(e.grid)
            if "hashes" in r: assert h==r["hashes"][t]
            frames.append(e.grid)
            legal=e.legal()
            e.play(a)
            assert e.status==("advance" if t+1==len(r["path"]) else "running"),(k,t,e.status)
            meta.append([k,r["split"],t,a,h,e.status,legal])
        if "hashes" in r: assert digest(e.grid)==r["hashes"][-1]
    np.savez_compressed(DS/(name+".npz"),frames=np.stack(frames),meta=json.dumps(meta))
    return name,len(meta)

def audit():
    import multiprocessing as mp
    DS.mkdir(exist_ok=True)
    names=sorted(set(map(group,LEVELS)))
    with mp.get_context("fork").Pool(3,maxtasksperchild=1) as pool:
        print("Verified paths",pool.map(replay,names,chunksize=1),flush=True)
    manifest={k:{f:r[f] for f in ("source","game","start","split","budget")} for k,r in LEVELS.items()}
    counts=Counter()
    hashes=defaultdict(set)
    for name in names:
        frames,meta=cache_group(name)
        if not REMOTE:
            with np.load(LOCAL/"cache"/(name+".npz")) as old:
                assert np.array_equal(frames,old["frames"])
        for key,s,t,a,h,status,legal in meta:
            counts[s]+=1
            hashes[s].add(h)
            m=manifest[key]
            m.setdefault("frames",[]).append(h)
            m.setdefault("actions",[]).append(a)
    print("Levels",Counter((x["split"],x["source"]) for x in manifest.values()),"steps",counts)
    print("Train/test shared frames",len(hashes["train"]&hashes["test"]))
    assert not hashes["train"]&hashes["test"]
    assert not hashes["train"]&hashes["dev"]
    assert sum(counts.values())==10348
    save(DS/"manifest.json",manifest)
    print("Manifest",hashlib.sha256((DS/"manifest.json").read_bytes()).hexdigest())

if __name__=="__main__":
    audit()
