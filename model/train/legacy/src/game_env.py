import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "data/pipeline"), str(ROOT / "data/duck")]
from pipeline_new.common import load_module, read_json
from pipeline_new.actions import decode_click, encode_click
from arcengine import ActionInput, GameAction
from inference.utils.grid_utils import format_grid_ascii

run_python = load_module(ROOT / "data/duck/inference/agent/python_tool_sandbox.py").run_sandboxed_python
NAMES = {1:"UP", 2:"DOWN", 3:"LEFT", 4:"RIGHT", 5:"SPACE", 6:"MOUSE"}
GAMES = {}
LEVELS = {}
SYSTEM = """You play a single 64x64 ARC puzzle. Win within its action budget. Return only Python code for Duck's Python tool. For a button use action("RIGHT"); for a click use action({"action":"MOUSE","row":12,"col":23}). You may issue multiple actions or inspect current_frame.ascii, current_frame.segmentation and history. You receive the next board after each tool call. The compact board lists inclusive row/column ranges; unlisted cells have the indicated background color. Use visual feedback to plan. Coordinates start at zero."""
HINT = {"ar25":"Move the selected piece or mirror so pieces and their reflections cover the goal outline. Clicking can select a control.",
        "cd82":"Match the target by layering ink on the panel. Move between stencil stations, click a color swatch, and press SPACE to stamp."}

for family in HINT:
    path = ROOT / "data/games" / family
    domain = load_module(path / "stage2/game.py").create_game
    adapter = load_module(path / "stage3/adapter.py").create_adapter
    GAMES[family] = domain, adapter
    for group in "abc":
        course = read_json(path / f"playable-{group}.json")
        for i,(level,budget) in enumerate(zip(course["levels"],course["input_limits"],strict=True)):
            key = f"{family}-set{group}-l{i+1:02d}"
            LEVELS[key] = (family, group, level, budget)
manifest = {item["solo_id"]: item for item in read_json(ROOT / "data/manifest.json")}
assert all(row[3] == manifest[k]["action_budget"] for k,row in LEVELS.items())

def board_summary(grid):
    bg = int(np.bincount(grid.flatten()).argmax())
    ascii_rows = format_grid_ascii(grid.tolist()).splitlines()
    from inference.utils.grid_utils import ARC_COLOR_CHARS
    bg_char = ARC_COLOR_CHARS[bg]
    lines = [f"Background={bg_char}."]
    for _,same in itertools.groupby(enumerate(ascii_rows), key=lambda e:e[1]):
        rows = list(same)
        parts = []
        for ch,block in itertools.groupby(enumerate(rows[0][1]), key=lambda e:e[1]):
            cols = [c for c,_ in block]
            if ch != bg_char:
                parts.append(f"{span(cols[0],cols[-1])}={ch}")
        if parts:
            lines.append(f"r{span(rows[0][0],rows[-1][0])} " + " ".join(parts))
    return "\n".join(lines)

def span(a,b):
    return str(a) if a == b else f"{a}-{b}"

def native_code(n):
    if n < 4096:
        return f'action("{NAMES[n]}")'
    x,y = decode_click(n)
    return f'action({{"action":"MOUSE","row":{y},"col":{x}}})'

class Episode:
    def __init__(self, key):
        self.key = key
        self.family,_,level,self.budget = LEVELS[key]
        domain,adapter = GAMES[self.family]
        self.engine = adapter(domain(),[level],0)
        self.engine.set_level_input_limits([self.budget])
        self.history = []
        self.actions = []
        self.turns = []
        self.feedback = ""
        self.receive(self.engine.perform_action(ActionInput(id=GameAction.RESET),raw=True),"RESET")

    def receive(self, frame, action):
        self.grid = np.asarray(frame.frame[-1],dtype=np.uint8)
        self.state = self.engine._state.value
        board = {"grid":self.grid.tolist(),"ascii":format_grid_ascii(self.grid.tolist()),
                 "step":len(self.actions),"level":0,"shape":[64,64]}
        self.history.append({"action":action,"frame":board})

    def payload(self):
        return {"current_frame":self.history[-1]["frame"],"history":self.history[-4:],
                "valid_actions":self.valid(),"last_action_result":{"level_completed":self.state=="WIN","state":self.state}}

    def valid(self):
        return [NAMES[n] for n in self.engine.get_actions()] if self.state == "NOT_FINISHED" else []

    def execute(self, items):
        for item in items:
            if self.state != "NOT_FINISHED": break
            name = item["action"].upper()
            if name not in self.valid(): raise ValueError("Unavailable action")
            code = encode_click(item["col"],item["row"]) if name=="MOUSE" else next(i for i,n in NAMES.items() if n==name)
            frame = self.engine.perform_action(self.engine.to_arc_action(code),raw=True)
            self.actions.append(code)
            self.receive(frame,native_code(code))
        return {"action_result":{"state":self.state,"level_completed":self.state=="WIN"},"state":self.payload()}

    def observation(self):
        recent = [native_code(i) for i in self.actions[-8:]]
        return f"{HINT[self.family]}\nAllowed: {self.valid()}. Actions remaining: {self.budget-len(self.actions)}. Recent: {recent}.\nTool feedback: {self.feedback}\n"+board_summary(self.grid)

    def tool(self, code):
        clean = code.strip()
        if clean.startswith("```") and clean.endswith("```"):
            clean = "\n".join(clean.splitlines()[1:-1])
        result = run_python(code=clean,initial_state=self.payload(),timeout_seconds=3,action_handler=self.execute)
        self.feedback = (result["error"] or result["stdout"] or str(result.get("result") or "OK"))[:320]
        return self.feedback

    def record(self):
        return {"key":self.key,"family":self.family,"state":self.state,"reward":int(self.state=="WIN"),
                "action_budget":self.budget,"actions":self.actions,"turns":self.turns}

def prepare():
    train = [k for k,row in LEVELS.items() if row[1]!="c"]
    test = [k for k,row in LEVELS.items() if row[1]=="c"]
    def fingerprint(key):
        data = {k:v for k,v in LEVELS[key][2].items() if k!="id"}
        return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    assert not set(map(fingerprint,train)).intersection(map(fingerprint,test))
    reset_hash = lambda ep: hashlib.sha256(ep.grid.tobytes()).hexdigest()
    test_frames = {reset_hash(Episode(k)) for k in test}
    demos = []
    train_frames = set()
    for key in train:
        family,group,level,_ = LEVELS[key]
        ep = Episode(key)
        train_frames.add(reset_hash(ep))
        verified = read_json(ROOT/"data/games"/family/f"playable-{group}.json")["verification"]
        ref = next(v for v in verified if v["id"]==level["id"])
        hashes = [reset_hash(ep)]
        for n in ref["actions"]:
            code = native_code(n)
            demos.append({"key":key,"observation":ep.observation(),"code":code})
            feedback = ep.tool(code)
            assert feedback=="OK", (key,code,feedback)
            hashes.append(reset_hash(ep))
        assert ep.state=="WIN" and hashes == ref["frame_hashes"], key
    assert not train_frames.intersection(test_frames)
    groups=[]
    for i in range(8):
        for family in HINT:
            group="ab"[i%2]
            groups.append(f"{family}-set{group}-l{i//2+1:02d}")
    result={"train":train,"test":test,"groups":groups,"train_frames_disjoint_from_test":True}
    (ROOT/"data/split.json").write_text(json.dumps(result,indent=2))
    (ROOT/"data/sft.jsonl").write_text("".join(json.dumps(d)+"\n" for d in demos))
    print("Expert replay and split verified",len(demos),len(train),len(test),flush=True)

if __name__=="__main__": prepare()
