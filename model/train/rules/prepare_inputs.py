"""Export only the observable inputs for the final evaluation."""
import json
from make_data import OUT,write
from known import GUIDE


def rows(name):
    return [json.loads(l) for l in (OUT/(name+".jsonl")).read_text().splitlines()]


def make():
    write("blind",[dict(id=r["id"],kind=r["kind"],labels=r["labels"],names=r["names"],rows=r["rows"]) for r in rows("test")])
    write("open",[dict(id=r["id"],prompt=r["prompt"]) for r in rows("books-test")])
    guides=[]
    for cond in ["full","palette","actions","events"]:
        for r in rows("guide-test"):
            lines=r["prompt"].splitlines()[len(GUIDE.splitlines()):]
            if cond=="palette":
                lines=[x for x in lines if x.startswith("Episode.")]
            if cond=="actions":
                lines=["Episode." if x.startswith("Episode.") else x.split(" -> ")[0] for x in lines]
            if cond=="events":
                lines=["Episode." if x.startswith("Episode.") else x for x in lines]
            guides.append(dict(id=r["id"]+"-"+cond,prompt=GUIDE+"\n"+"\n".join(lines)))
    write("known-blind",guides)
    write("panel-examples",[r for i,r in enumerate(rows("blind")) if i%20==0])


if __name__=="__main__":
    make()
