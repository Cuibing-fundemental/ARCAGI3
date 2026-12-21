from learn import training_start
from mixed_env import *
anchors=read_json(RUN/'data/anchors.json');refs=read_json(RUN/'data/official_paths.json')
for key,a in anchors.items():
    for near in (False,True):
        engine,grid=training_start(key,a,near)
        env=Play(key,engine,grid,6,True)
        ref=refs[key]['actions'][len(a['prefix']) if near else 0:]
        for n in ref[:2]:
            feedback=env.tool(native_code(n))
            assert feedback=='OK',(key,n,feedback)
        if near and a['verified']:assert env.state=='WIN',(key,ref)
print('Checked every entry and near-goal transition through Duck',len(anchors),flush=True)
