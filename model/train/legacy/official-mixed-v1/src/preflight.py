from mixed_env import *
from collections import Counter
manifest=read_json(ROOT/'data/manifest.json')
report={}
for family,(_,meta) in OFFICIAL.items():
    for i,_ in enumerate(meta['baseline_actions']):
        e,grid=official_start(family,i)
        assert grid.shape==(64,64)
    report[family]=len(meta['baseline_actions'])
print('Official',report,flush=True)
checks=[]
for m in manifest:
    key=m['solo_id']
    e,grid,lim=start_test(key)
    course=designed_data(m['game'],m['set_id'])[2]
    ref=course['verification'][m['number']-1]
    assert lim==m['action_budget'] and hx(grid)==ref['frame_hashes'][0]
    for idx,n in enumerate(ref['actions'],1):
        r=e.perform_action(e.to_arc_action(n),raw=True)
        assert hx(r.frame[-1])==ref['frame_hashes'][idx],key
    assert e._state.value=='WIN'
    checks.append(key)
assert len(checks)==len(set(checks))==270 and len(report)==25 and sum(report.values())==183
save('data/coverage.json',dict(official=report,test_ids=checks))
print('Verified all levels',len(checks),flush=True)
