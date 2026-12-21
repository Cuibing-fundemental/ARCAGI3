"""Small, deterministic invariants for the paired size comparison. No CUDA required."""
import ast
import unittest
import numpy as np
from last_plan import schedule as schedule4, check_inputs as inputs4, SFT as SFT4
from size9_plan import schedule as schedule9, check_inputs as inputs9, SFT as SFT9
from size9_verify import HERE, OUT, ROOT, read_json, sha
from size9_analysis import ARMS, DISPLAY
from size9_compare import metrics
from size9_cross_analysis import summarise
from weights import read as tensors
from size9_flip import inverse
from last_branches import verified


class SizeComparison(unittest.TestCase):
    def test_input_weights(self):
        inputs4();inputs9()
        for d,count in ((SFT4,10469376),(SFT9,13860864)):
            weights=tensors(d/"adapter_model.safetensors")
            self.assertEqual(sum(t.size for t in weights.values()),count)
            self.assertTrue(all(np.isfinite(v).all() for v in weights.values()))
            self.assertEqual(len(weights),132)
        self.assertNotEqual(SFT4,SFT9)

    def test_paired_schedule_and_evidence(self):
        self.assertEqual(schedule4(4711,6),schedule9(4711,6))
        self.assertEqual(len(schedule9(4711,6)),59)
        self.assertEqual(len(verified()),755)
        self.assertEqual(ROOT.name,"last-rule9")
        self.assertEqual(OUT.name,"size9-study")
        for k in (3,5,7,0):
            name=f"test-tail{k}.json" if k else "test-full.json"
            prefix=HERE/"runs"/("windows357" if k else "")
            records=[read_json(prefix/size/"sft"/name) for size in ("main4","main9")]
            self.assertEqual(len(records[0]),177)
            for a,b in zip(*records,strict=True):
                for col in ("key","start","prefix","limit"):self.assertEqual(a[col],b[col])

    def test_source_computations(self):
        def functions(path):
            tree=ast.parse((HERE/path).read_text())
            return {x.name:ast.dump(x,include_attributes=False) for x in tree.body if isinstance(x,ast.FunctionDef)}
        for a,b,exceptions in (("last_rl.py","size9_rl.py",{"load_policy","scripts","arguments"}),
                              ("last_plan.py","size9_plan.py",{"check_inputs"}),
                              ("last_flip.py","size9_flip.py",{"main"}),
                              ("last_verify.py","size9_verify.py",{"check_model","verify_train"})):
            x,y=functions(a),functions(b)
            self.assertEqual(set(x),set(y))
            self.assertTrue(all(x[n]==y[n] for n in x if n not in exceptions))

    def test_increment_not_endpoint(self):
        paired=[]
        for i,name in enumerate(("ls20-c-04","lp85-c-04","sb26-c-01")):
            row=dict(key=name,window=0)
            for m in ("4B","9B"):
                for stage in ARMS:
                    row[m+"_"+stage+"_won"]=int(i==0 or (i==1 and m=="9B") or (i==2 and stage=="bonus"))
            paired.append(row)
        tested=metrics(paired)
        self.assertAlmostEqual(tested["scale"]["bonus"]["delta"],1/3)
        self.assertAlmostEqual(tested["interactions"]["bonus-terminal"]["delta"],0.)
        self.assertEqual(tested["interactions"]["bonus-terminal"]["gain_4B"],1)
        self.assertEqual(tested["interactions"]["bonus-terminal"]["gain_9B"],1)

    def test_counterfactual_keeps_trigger(self):
        for sentence in ("After R, color 9 moves up.","After clicking color 4, color 11 gains pixels."):
            self.assertEqual(inverse(inverse(sentence)),sentence)
        self.assertIsNone(inverse("No action observed yet."))


if __name__=="__main__":
    unittest.main(verbosity=2)
