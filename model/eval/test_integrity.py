"""Invariants for held-out decisions and paired analysis, independent of GPU."""
import unittest, json
from collections import Counter, defaultdict
from unittest.mock import patch
from pathlib import Path
import numpy as np
import perception as vis
from world import DS, LEVELS, group, keys, read_json, cache_group, Episode, digest, step
from analyze import paired
from induction import panels

class Audit(unittest.TestCase):
    def test_split(self):
        self.assertEqual([len(keys(s)) for s in ("train","dev","test")],[234,42,177])
        records=read_json(DS/"manifest.json")
        self.assertEqual(set(records),set(LEVELS))
        all_sets={}
        for s in ("train","dev","test"):
            all_sets[s]={h for k in keys(s) for h in records[k]["frames"]}
            for k in keys(s):
                self.assertLessEqual(len(records[k]["actions"]),records[k]["budget"])
                self.assertEqual(records[k]["start"],records[k]["frames"][0])
        for a,b in (("train","test"),("train","dev"),("dev","test")):
            self.assertFalse(all_sets[a]&all_sets[b])
        self.assertEqual(sum(len(r["frames"]) for r in records.values()),10348)

    def test_evaluation_isolation(self):
        # Mutate held-out cached boards, actions and hashes, keep the live screen fixed.
        # The training library and rule questions must remain identical.
        original=cache_group
        def poison(name):
            frames,m=original(name)
            for i,row in enumerate(m):
                if row[1]!="train":
                    frames[i]=0
                    row[3],row[4]=8188,"invalid"
            return frames,m
        for name in sorted(set(map(group,LEVELS))):
            key=next(k for k in keys("test") if group(k)==name)
            e=Episode(key)
            args=(key,e.grid,e.legal(),[],None)
            old=vis.Library(name).build(*args)
            with patch.object(vis,"cache_group",poison):
                new=vis.Library(name).build(*args)
            self.assertEqual(old,new)
            with patch("induction.cache_group",poison):
                questions=panels(name,"train",2,"probe")
            self.assertEqual(questions,panels(name,"train",2,"probe"))

    def test_candidates(self):
        for split in ("train","dev","test"):
            rows=read_json(DS/f"actions_{split}.json")
            labs=read_json(DS/f"labels_{split}.json")
            for r,m in zip(rows,labs,strict=True):
                self.assertEqual(r["key"],m["key"])
                self.assertEqual(r["t"],m["t"])
                self.assertTrue(set(m["same"])<=set(r["options"]))
                self.assertEqual(len(r["options"]),len(set(r["options"].values())))
                self.assertNotIn(6,r["options"].values())
                if r["action"]<4096:
                    self.assertIn(r["label"],m["same"])
                self.assertTrue(all(z in vis.KEYS or 4096<=z<8192 for z in r["options"].values()))

    def test_manual(self):
        training=read_json(DS/"rule_train.json")
        test=read_json(DS/"rule_test.json")
        questions=sum(read_json(DS/"manuals.json").values(),[])
        outcome=read_json(DS/"transfer_test.json")
        self.assertEqual(len(outcome),1224)
        self.assertTrue(set(outcome)<={r["id"] for r in questions})
        self.assertFalse(set(r["question"] for r in training)&set(r["question"] for r in test+questions))
        for r in training+test+questions:
            col=r["y"]//2
            score=r["margins"][col]
            self.assertGreater(abs(score),max(abs(v) for i,v in enumerate(r["margins"]) if i!=col))
            self.assertEqual(r["y"]%2,int(score<0))

    def test_bootstrap(self):
        groups=["a","a","b","b","b"]
        x=paired(groups,[1,1,-1,0,0])
        self.assertAlmostEqual(x["delta"],.2)
        self.assertEqual(x["hi"],1.)
        self.assertAlmostEqual(x["lo"],-1./3)
        self.assertAlmostEqual(x["p"],1.)
        x=paired(groups,[0]*5)
        self.assertEqual((x["lo"],x["hi"],x["p"]),(0,0,1))
if __name__=="__main__":
    unittest.main(verbosity=2)
