from mixed_env import *
from concurrent.futures import ProcessPoolExecutor
def make(item):
    key,ref=item
    f,_,n=key.split('-'); i=int(n[1:])-1
    e,g=official_start(f,i);initial=hx(g)
    p=Play(key,e,g,len(ref['actions'])+1,True)
    target=max(0,len(ref['actions'])-2)
    anchor=hx(g)
    ok=False;problem=None
    try:
        for j,a in enumerate(ref['actions']):
            if j==target:anchor=hx(p.grid)
            data=dict(action=NAMES.get(a,'MOUSE'))
            if a>=4096:x,y=decode_click(a);data.update(row=y,col=x)
            p.execute([data])
            if p.state!='NOT_FINISHED':
                ok=p.state=='WIN' and j+1==len(ref['actions'])
                break
    except Exception as ex:problem=str(ex)
    return key,dict(verified=ok,prefix=ref['actions'][:target] if ok else [],anchor_frame=anchor if ok else initial,
                    initial_frame=initial,human_first_matches=initial==ref['initial_frame'],problem=problem)
if __name__=='__main__':
    refs=read_json(RUN/'data/official_paths.json')
    with ProcessPoolExecutor(4) as pool: anchors=dict(pool.map(make,refs.items()))
    save('data/anchors.json',anchors)
    print('Verified near-goal starts',sum(a['verified'] for a in anchors.values()),'/',len(anchors))
