"""Pack an offline viewer showing measured rollouts in their real adaptive order."""
from collections import defaultdict
from reach4_jump_report import REPORT,trusted
from reach4_view import dense,render_blob
from reach4_core import read_json,sha


def build():
    report=read_json(REPORT/"results.json")
    stages=report["stages"]
    metadata=dict(stages=stages,groups=report["groups"],paired=report["comparisons"],extra=report["extra"])
    books={}
    for s in stages:
        assert sha(REPORT/"checked"/f"{s}-test.json")==report["checks"][s]
        result,doc=trusted(s)
        by_key=defaultdict(list)
        for t in doc["trials"]:by_key[t["key"]].append(t)
        books[s]=(doc,by_key,{r["key"]:r for r in result["records"]})
    levels=[]
    blobs={}
    total=0
    for key,b in books[stages[0]][0]["bases"].items():
        images={}
        ids={}
        rules={}
        def add(raw,h):
            if h not in ids:
                ids[h]=len(ids)
                images[h]=raw["images"][h]
            return ids[h]
        orders={}
        meta=dict(key=key,source=b["source"],m=b["m"],models={})
        prefix=[add(books[stages[0]][0],h) for h in b["frames"]]
        for s in stages:
            raw,by_key,levels_s=books[s]
            assert raw["bases"][key]==b
            row=levels_s[key]
            meta["models"][s]=dict(k=row["k"],points=row["points"],full=int(row["k"]==row["m"]),
                trace=row["trace"],won=row["tested_wins"])
            orders[s]={}
            for t in by_key[key]:
                actions=[]
                for ev in t["events"]:
                    rule=-1 if s=="repeat" else rules.setdefault(ev[1],len(rules))
                    actions.append([ev[0],rule,add(raw,ev[-1])])
                orders[s][str(t["k"])]=[t["status"],actions]
        payload=dict(series=orders,rules=list(rules),actions=b["actions"],frames=prefix,images=len(images))
        blobs[key]=render_blob(payload,images)
        total+=len(images)
        levels.append(meta)
    metadata["levels"]=levels
    template=(REPORT/"viewer-template.html").read_text()
    assert template.count("@@BLOBS@@")==template.count("@@HEADER@@")==1
    html=template.replace("@@HEADER@@",dense(metadata)).replace("@@BLOBS@@",dense(blobs))
    dest=REPORT/"review.html"
    tmp=REPORT/"tmp/review-writing.html"
    tmp.parent.mkdir(exist_ok=True)
    tmp.write_text(html,encoding="utf-8")
    tmp.replace(dest)
    print("Offline adaptive replay",len(stages),"conditions",total,"frames",dest.stat().st_size,sha(dest))


if __name__=="__main__":build()
