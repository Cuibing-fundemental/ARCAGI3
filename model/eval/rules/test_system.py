"""Local CPU checks for frame coding, scoring, isolation and inference adapters."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from books import changes, evidence
from make_data import HERE, OUT, load, SPLIT
from score import transfer, compare
from summarize import make_prompts,read_episodes,validate_claims
from score_books import parse,assess_one


def lines(name):
    return [json.loads(s) for s in (OUT/(name+".jsonl")).read_text().splitlines()]


class Tests(unittest.TestCase):
    def test_masks(self):
        a=np.zeros((64,64),np.uint8)
        a[21:23,15:18]=4
        b=np.roll(a,(0,2),axis=(0,1))
        self.assertEqual(changes(a,b)[4][1],"shifts right")
        self.assertEqual(changes(b,a)[4][1],"shifts left")
        c=a.copy()
        c[27,29]=4
        self.assertEqual(changes(a,c)[4][1],"grows")
        c[21,15]=0
        self.assertEqual(changes(a,c)[4][1],"rearranges")
        d=a.copy()
        d[0,:]=12
        self.assertEqual(changes(a,d),{})

    def test_filter(self):
        facts=[("key J",[(4,"shifts left")])]*2+[("key J",[])]+[("key H",[])]*3
        self.assertEqual(evidence(facts),{"key J":[4,"shifts left",2,3],"key H":None})
        x=validate_claims("key J -> color 4 shifts left (3/3)\nkey H -> color 4 shifts right (1/3)",facts)
        self.assertTrue(x[0]["supported"])
        self.assertFalse(x[0]["count_correct"])
        self.assertFalse(x[1]["supported"])

    def test_scoring(self):
        row={"outcomes":[[1,-1,0,1]]}
        self.assertEqual(transfer(row,0,1),62.5)
        self.assertEqual(transfer(row,0,-1),37.5)
        one=dict(by_game={"a":{"f1":100.},"b":{"f1":50.}},mean={"f1":75.})
        self.assertEqual(compare(one,one)["f1"]["ci95"],[0.,0.])

    def test_cache_prompts(self):
        for g in SPLIT:
            frames,meta=load(HERE/"cache"/f"official-{g}.npz")
            for mode in ["open","guide"]:
                items=make_prompts(frames,meta,mode,"support",4711)
                self.assertTrue(items)
                self.assertTrue(all(g not in x["prompt"] for x in items))

    def test_external_episodes(self):
        a=np.zeros((64,64),np.uint8)
        a[21:23,15:18]=4
        b=np.roll(a,2,axis=1)
        ep=dict(actions=[4,3]*4+[{"x":16,"y":22}],frames=[a.tolist(),b.tolist()]*5,cleared=True)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"example.json"
            p.write_text(json.dumps({"episodes":[ep]}))
            frames,meta=read_episodes(p)
            self.assertEqual(meta[-2][3],4096+64*22+16)
            prompt=make_prompts(frames,meta,"open","input",8)[0]
            self.assertIn("key M",prompt["prompt"])
            self.assertIn("click c4",make_prompts(frames,meta,"guide","input",8)[0]["prompt"])
            ep["actions"].append(2)
            p.write_text(json.dumps({"episodes":[ep]}))
            with self.assertRaises(ValueError):
                read_episodes(p)

    def test_isolation(self):
        for name in ["train","mixed","books-train"]:
            for r in lines(name):
                self.assertEqual("train",SPLIT[r["game"]])
                self.assertNotIn("guide",r["kind"])
        for name in ["blind","open","known-blind"]:
            for r in lines(name):
                self.assertFalse(set(r)&{"answer","outcomes","gold","test","margins","facts"})
        for r in lines("guide-mix"):
            if r["kind"]!="guide":
                self.assertEqual(r["source"],"custom")
        a=lines("guide-train")
        b=lines("guide-test")
        for r in b:
            used={i for s in a if r["game"]==s["game"] for i in s["used"]}
            self.assertFalse(set(r["used"])&used)

    def test_open_support(self):
        for name in ["books-dev","books-test"]:
            for r in lines(name):
                a={i+j for i in r["support"] for j in (0,1)}
                b={i+j for ids in r["held"].values() for i in ids for j in (0,1)}
                self.assertFalse(a&b)
                self.assertEqual(list(parse(r["answer"]))[0][0],next(iter(r["gold"])))


if __name__=="__main__":
    unittest.main()
