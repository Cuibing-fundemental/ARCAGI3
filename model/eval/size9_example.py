"""Reproduce the first-batch training example used in the model-size comparison."""
from base64 import b64decode
from pathlib import Path
from last_view_data import encode
from last_plan import sha
from last_history import snapshot
from world import HERE, DB, Episode, LEVELS, digest, load_module, read_json, save

OUT=HERE/"size9-study"
KEY="ar25-a-07"
N=16


def main():
    data=[]
    for group in ("terminal","bonus"):
        f=HERE/"runs/last-rule9"/group/"rl/rollouts/001.json"
        trace=read_json(f)[N]
        assert trace["key"]==KEY and trace["prefix"]==2 and trace["limit"]==5
        assert trace["status"]=="cutoff"
        assert trace["notes"][0]["rule"]=="After D, color 11 loses pixels."
        assert trace["notes"][0]["assessment"]==dict(local=[2,2],external=[26,26],reward=1.0,parsed=True)
        assert trace["steps"][0][0]==5 and LEVELS[KEY]["path"][:3]==[2,2,4]
        data.append(dict(source=f.relative_to(HERE).as_posix(),sha=sha(f),
                         start=trace["start"],actions=[r[0] for r in trace["steps"]]))
    assert data[0]["actions"]==data[1]["actions"]
    adapter=DB/"custom"/"ar25"/"adapter.py"
    assert load_module(adapter).STYLE["allowance_colors"][0]==11
    assert LEVELS[KEY]["budget"]==18
    e=Episode(KEY).prefix(2)
    assert digest(e.grid)==data[0]["start"]==data[1]["start"]
    samples=[]
    images=OUT/"tex"/"figures"
    images.mkdir(parents=True,exist_ok=True)
    for i,grid in enumerate(e.frames):
        counts=[int((v==11).sum()) for v in (grid,grid[:,-1],grid[:,:-1])]
        assert counts==[136-4*i,64-4*i,72]
        figure=images/("ar25-%d.png"%i)
        figure.write_bytes(b64decode(encode(grid)))
        samples.append(dict(frame=digest(grid),values=counts,figure=figure.name,sha=sha(figure)))
    alternatives={}
    for move in snapshot(e)[0]["options"].values():
        game=Episode(KEY).prefix(2)
        game.play(move)
        alternatives[move]=int((game.grid==11).sum())
    assert all(alternatives[k]<128 for k in range(1,6))
    report=dict(key=KEY,trial=N+1,groups=data,frames=samples,counts_after_action=alternatives,
                adapter=sha(adapter),path=LEVELS[KEY]["path"])
    save(OUT/"checked"/"example.json",report)
    print("Training case verified",report["key"],report["trial"],alternatives)


if __name__=="__main__":main()
