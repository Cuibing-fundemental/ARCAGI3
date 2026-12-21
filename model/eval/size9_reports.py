"""Build local 9B analysis modules by applying only path, identifier and shape changes."""
from size9_prepare import HERE, make

OUT=HERE/"size9-study"
PINS={
 "verify":"c202168d1e2b8c00f6ed62992c7e39390dd82844e6e3f1cf195542ac19828616",
 "analysis":"f4dbbc5947794129ee71026c63f539db10a8e9fef2493bf35bd8667b65fd41b3",
 "flip_analysis":"bbe03d98b0de935fba57436a383da526fc968cebd343b1aabed266e9f2f3024e",
 "view_data":"377369e0619c17262f1669102842b91deddd2853d1cb7123c183a83bf1f64d11",
 "check_results":"d37d40da925c970bd66a3f95da5dc240ab66ae2fc19fc91a22e56758d712ae84",
}

LOCAL={
 "verify":[("from last_plan import","from size9_plan import"),("runs/last-rule4","runs/last-rule9"),
           ('OUT=HERE/"last-study"','OUT=HERE/"size9-study"'),("10469376","13860864"),
           ('BFS_FILE=OUT/"bfs.json"','BFS_FILE=HERE/"last-study/bfs.json"'),
           ('assert params["seed"]==4711','assert params["size"]=="9B" and params["precision"]=="bf16"\n    assert params["seed"]==4711')],
 "analysis":[("last_verify","size9_verify"),("main4/sft","main9/sft"),
             ('OUT/"checked"/"repeat"','HERE/"last-study/checked/repeat"')],
 "flip_analysis":[("last_analysis","size9_analysis"),("last_flip","size9_flip"),
             ('    write_csv(OUT/"divergences.csv",pivotal)',
              '    if pivotal:write_csv(OUT/"divergences.csv",pivotal)\n    else:(OUT/"divergences.csv").write_text("key,window,first_difference\\n",encoding="utf-8-sig")')],
 "view_data":[("last_analysis","size9_analysis"),("last_verify","size9_verify"),('CACHE=HERE/"artifacts"/"last-study"','CACHE=HERE/"artifacts"/"size9-study"')],
 "check_results":[("runs/last-rule4","runs/last-rule9"),("last_verify.py","size9_verify.py"),("last_flip.py","size9_flip.py")],
}


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    for name,pin in PINS.items():
        if name=="check_results":
            make(HERE/"last-study/check_results.py",OUT/"check_results.py",pin,LOCAL[name])
        else:
            make(HERE/f"last_{name}.py",HERE/f"size9_{name}.py",pin,LOCAL[name])
