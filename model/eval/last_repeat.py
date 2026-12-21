"""Rerun the original repeat-last control on every matched handoff and full opening."""
from multiprocessing import get_context
import sys
from world import HERE, save, keys, read_json
from play import summary
from last_verify import OUT, file_name, EVAL
sys.path.append(str(HERE/"sft-talk"))
from repeat_policy import rollout


def main():
    dest=OUT/"checked"/"repeat"
    ids=keys("test")
    for n in EVAL:
        with get_context("fork").Pool(4,maxtasksperchild=15) as pool:
            records=pool.map(rollout,[(key,n) for key in ids],chunksize=3)
        assert len(records)==177 and [r["key"] for r in records]==ids
        if n in (3,5,7):
            old=read_json(HERE/"runs/windows357/controls/repeat"/file_name(n))
            assert old==records
        save(dest/file_name(n),records)
        print("Repeat control",n,{k:v["wins"] for k,v in summary(records).items()},flush=True)


if __name__=="__main__":
    main()
