import copy
import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path
from collections import deque
from functools import lru_cache
import numpy as np

RUN=Path(__file__).resolve().parents[1]
ROOT=RUN.parent
sys.path.insert(0,str(ROOT/'src'))
import game_env as legacy
from game_env import Episode as DuckEpisode, NAMES, native_code, encode_click, decode_click, run_python
from pipeline_new.common import load_module, read_json
from pipeline_new import __path__ as pipeline_path
from arcengine import ARCBaseGame, ActionInput, GameAction
NAMES[7]='UNDO'
render_path=RUN/'src/rendering_snapshot.py'
spec=importlib.util.spec_from_file_location('pipeline_new.rendering',render_path)
render=importlib.util.module_from_spec(spec);sys.modules[spec.name]=render;spec.loader.exec_module(render)
OFFICIAL={p.parents[1].name:(p.parent,read_json(p)) for p in sorted((RUN/'data/official').glob('*/*/metadata.json'))}
def save(file,obj):
    p=RUN/file; tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=True));tmp.replace(p)
def rows(file):return [json.loads(s) for s in (RUN/file).read_text().splitlines()]
def append(file,obj):
    with (RUN/file).open('a') as f:f.write(json.dumps(obj,separators=(',',':'))+'\n')
def hx(grid):return hashlib.sha256(np.asarray(grid,dtype=np.uint8).tobytes()).hexdigest()
def encode_move(n,data):
    return encode_click(int(data['x']),int(data['y'])) if n==6 else n
def arc_action(n):
    if n>=4096:
        x,y=decode_click(n); return ActionInput(id=GameAction.ACTION6,data={'x':x,'y':y})
    return ActionInput(id=GameAction.from_id(n))
@lru_cache(None)
def official_class(f):
    folder,meta=OFFICIAL[f];module=load_module(folder/(f+'.py'))
    return next(cls for cls in vars(module).values() if isinstance(cls,type) and cls.__module__==module.__name__ and issubclass(cls,ARCBaseGame))
def official_start(f,index):
    engine=official_class(f)()
    initial=engine.perform_action(ActionInput(id=GameAction.RESET),raw=True)
    if index:
        engine._score=index
        engine.set_level(index)
        grid=engine.camera.render(engine.current_level.get_sprites())
    else:grid=initial.frame[-1]
    assert engine.level_index==index and len(engine._levels)==len(OFFICIAL[f][1]['baseline_actions'])
    return engine,np.asarray(grid,dtype=np.uint8)
@lru_cache(None)
def designed_data(f,g):
    path=RUN/'data/designed'/f
    return (load_module(path/'stage2/game.py').create_game,load_module(path/'stage3/adapter.py').create_adapter,
            read_json(path/f'playable-{g}.json'))
def start_test(key):
    f,g,n=key.split('-')
    domain,adapter,course=designed_data(f,g[-1])
    i=int(n[1:])-1;limit=course['input_limits'][i]
    e=adapter(domain(),[course['levels'][i]],0); e.set_level_input_limits([limit])
    response=e.perform_action(ActionInput(id=GameAction.RESET),raw=True)
    return e,np.asarray(response.frame[-1],dtype=np.uint8),limit

def observation(grid,valid,recent,feedback):
    # Lossless row compression. Every row and column retains its screen coordinate.
    from inference.utils.grid_utils import format_grid_ascii
    import itertools
    text=[]
    for line,group in itertools.groupby(enumerate(format_grid_ascii(grid.tolist()).splitlines()),key=lambda e:e[1]):
        numbers=[i for i,_ in group]; head=str(numbers[0]) if len(numbers)==1 else f'{numbers[0]}-{numbers[-1]}'
        text.append(head+' '+line)
    return 'Allowed: '+','.join(NAMES[a] for a in valid)+'. Recent: '+str([native_code(a) for a in recent[-6:]])+'. Tool feedback: '+feedback[:200]+'\n'+'\n'.join(text)

SYSTEM='Play this ARC puzzle and complete the current level. Return Python code for Duck. Use action("RIGHT") for buttons or action({"action":"MOUSE","row":12,"col":23}) for a click. Multiple actions and current_frame.ascii or current_frame.segmentation are available. Rows have zero-based indices or inclusive row ranges; each character is one pixel. Use visual feedback. No rule hints are supplied.'
class Play(DuckEpisode):
    def __init__(self,key,engine,grid,limit,official=False):
        self.key=key;self.family=key.split('-')[0];self.engine=engine;self.official=official
        self.initial_index=engine.level_index
        self.budget=limit;self.history=[];self.actions=[];self.turns=[];self.feedback=''
        self.accept(grid,'RESET','NOT_FINISHED')
    def accept(self,grid,name,status):
        from inference.utils.grid_utils import format_grid_ascii
        self.grid=np.asarray(grid,dtype=np.uint8);self.state=status
        data=self.grid.tolist()
        self.history.append({'action':name,'frame':dict(grid=data,ascii=format_grid_ascii(data),step=len(self.actions),level=0,shape=[64,64])})
        self.history=self.history[-4:]
    def valid_ids(self):
        if self.state!='NOT_FINISHED':return []
        return list(self.engine._available_actions if self.official else self.engine.get_actions())
    def valid(self):return [NAMES[n] for n in self.valid_ids()]
    def execute(self,items):
        for item in items:
            if self.state!='NOT_FINISHED':break
            name=item['action'].upper()
            if name not in self.valid():raise ValueError('Unavailable action')
            n=encode_click(item['col'],item['row']) if name=='MOUSE' else next(i for i,s in NAMES.items() if s==name)
            self.actions.append(n)
            r=self.engine.perform_action(arc_action(n) if self.official else self.engine.to_arc_action(n),raw=True)
            state=self.engine._state.value
            if self.official and (r.levels_completed>self.initial_index or self.engine.level_index>self.initial_index):state='WIN'
            if len(self.actions)>=self.budget and state=='NOT_FINISHED':state='BUDGET'
            self.accept(r.frame[-1],native_code(n),state)
        return {'action_result':{'state':self.state,'level_completed':self.state=='WIN'},'state':self.payload()}
    def observation(self):
        return observation(self.grid,self.valid_ids(),self.actions,self.feedback)
