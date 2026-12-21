"""Small engine-level invariants independent of network and GPU availability."""
import copy
from collections import Counter
import unittest
from world import LEVELS, keys, Episode, read_json, DS
from last_history import rule_prompt, action_prompt, snapshot
from last_reward import parse, training_score, independent_counts
from last_plan import schedule, WINDOWS
from last_verify import recompute, check_returns
from play import Game


class LastStudyTests(unittest.TestCase):
    def test_observed_and_opposite(self):
        game=Episode("ls20-a-01").prefix(2)
        for s,expected in [
            ("After R, color 9 moves right.",.94),
            ("After R, color 9 moves left.",0.),
            ("After U, color 9 moves up.",0.),
            ("After R, color 9 stays still.",0.),
            ("After R, color 17 moves up.",0.),
            ("After R, color 9 moves right. After R, color 9 moves left.",0.),
            ("",0.),
        ]:
            r=training_score(game,s)
            self.assertAlmostEqual(r["reward"],expected)
            self.assertEqual(r,recompute(game.key,game.frames,game.history,s))
        self.assertEqual(parse("After clicking color 15, color 4 loses pixels."),("click-15",4,"loses pixels"))
        self.assertEqual(parse("After S, color 11 gains pixels."),("S",11,"gains pixels"))
        self.assertIsNone(parse("After clicking color 28, color 4 loses pixels."))

    def test_training_rejects_test_and_official(self):
        for key in ("ls20-c-04","ls20-official-l01"):
            with self.assertRaises(AssertionError):
                training_score(Episode(key).prefix(1),"After R, color 9 moves right.")

    def test_suffix_never_enters_either_prompt(self):
        # Change only the unplayed continuation in memory and check every model input.
        for key in ("ls20-a-04","ls20-c-04","lp85-a-08","ar25-official-l07"):
            for n in (5,7,10):
                g=Game(key,tail=n)
                e=g.e
                original=LEVELS[key]["path"]
                q=snapshot(e)
                try:
                    LEVELS[key]["path"]=original[:g.prefix]+[-812345]*n
                    changed=snapshot(e)
                    self.assertEqual(q,changed)
                    self.assertNotIn(key,q[1])
                    self.assertNotIn(key,q[0]["obs"])
                finally:
                    LEVELS[key]["path"]=original
                text="After L, color 3 moves left."
                self.assertIn(text,action_prompt(q[0],text))
                self.assertNotIn(text,action_prompt(q[0],""))
                self.assertEqual(e.history,original[:g.prefix])
                self.assertEqual(len(e.frames),len(e.history)+1)

    def test_shortest_schedule(self):
        jobs=schedule(4711,6)
        self.assertEqual(len(jobs),59)
        same=[(k,key) for k,b in jobs for key in b]
        self.assertEqual(len(same),len(set(same)))
        self.assertEqual(Counter(k for k,key in same),{5:90,6:73,7:57,8:48,9:41,10:33})
        self.assertEqual(len({key for k,key in same}),90)
        self.assertEqual(len({LEVELS[key]["game"] for k,key in same}),13)
        for k,key in same:
            r=LEVELS[key]
            self.assertTrue(k in WINDOWS and r["split"]=="train" and r["source"]=="custom" and len(r["path"])>k)

    def test_native_prediction_scope(self):
        from last_analysis import immediate_prediction
        # Two equivalent clicks and one other trigger. A visible timer can be
        # predicted without distinguishing the action that caused the change.
        row={"choices":[
            {"action":4100,"condition":"click-4","status":"running","effects":[[1,"moves left"],[2,"gains pixels"]]},
            {"action":4101,"condition":"click-4","status":"running","effects":[[1,"moves left"],[2,"gains pixels"]]},
            {"action":4102,"condition":"click-4","status":"advance","effects":[]},
            {"action":4103,"condition":"click-7","status":"running","effects":[[2,"gains pixels"]]}]}
        a=immediate_prediction(row,"After clicking color 4, color 1 moves left.",4100)
        b=immediate_prediction(row,"After clicking color 4, color 2 gains pixels.",4103)
        c=immediate_prediction(row,"After U, color 2 gains pixels.",4103)
        self.assertEqual((a["probe_n"],a["probe_hit"],a["probe_specific"],a["used_trigger"]),(2,2,1,1))
        self.assertEqual((b["probe_confirmed"],b["probe_specific"],b["used_trigger"]),(1,0,0))
        self.assertEqual((c["probe_testable"],c["probe_confirmed"]),(0,0))

    def test_credit_timing(self):
        # An end-of-step sentence can influence its own score. The later move cannot.
        a={"status":"cutoff","notes":[{"assessment":{"reward":1},"rule_adv":.25,"action_adv":0.}]}
        b={"status":"cutoff","notes":[{"assessment":{"reward":0},"rule_adv":-.25,"action_adv":0.}]}
        self.assertEqual(check_returns([a,b],.25,1),(2,0))
        for record in [a,b]:
            record["notes"][0]["rule_adv"]=0.
        self.assertEqual(check_returns([a,b],0.,1),(0,0))
        a["status"]="advance"
        a["notes"][0].update(rule_adv=1.,action_adv=1.)
        b["notes"][0].update(rule_adv=-1.,action_adv=-1.)
        self.assertEqual(check_returns([a,b],0.,1),(2,1))


if __name__=="__main__":
    unittest.main(verbosity=2)
