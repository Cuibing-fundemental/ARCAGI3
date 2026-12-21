"""Small independent tests of the score and the exact reuse of shared histories."""
import unittest
from reach4_history import *
from reach4_core import *
from reach4_metric import score
from perception import candidate
import tempfile


class Repeat:
    def predict(self,states):
        out=[]
        for q in states:
            preferred=q.last_action if q.last_action in q.options.values() else q.nearest
            if (preferred<4096 and preferred not in q.options.values()) or (preferred>=4096 and not any(a>=4096 for a in q.options.values())):
                char=""
            else:char=candidate(dict(options=q.options),preferred)
            logits=[float(i==char) for i in q.options]
            out.append(encode_event(q,[0.]*len(q.rules),logits))
        return out


def direct(policy,key,k):
    p=Player(key)
    for a in LEVELS[key]["path"][:-k]:p.play(a)
    events=[]
    frames=[digest(p.e.grid)]
    for _ in range(k):
        pred=policy.predict([p.ask()])[0]
        events.append(pred)
        result=p.play(pred[0])
        frames.append(digest(p.e.grid))
        if result!="running":return result,events,frames
    return "cutoff",events,frames


class Metric(unittest.TestCase):
    def test_scale(self):
        for m in range(1,257):
            self.assertEqual(score(m,m),100)
            self.assertEqual(score(m,0),0)
            if m>5:self.assertEqual(score(m,5),50)
            for k in range(1,m+1):self.assertLess(score(m,k-1),score(m,k))
        self.assertEqual(score(4,2),50)
        self.assertEqual(score(9,7),75)
        for m,k in [(0,1),(0,0),(2,-1),(3,4),(2,0.5)]:
            with self.assertRaises(ValueError):score(m,k)

    def test_nonmonotone(self):
        r=level_summary("toy","custom",10,[1,5,8])
        self.assertEqual(r["k"],8)
        self.assertEqual(r["nonmonotone"],1)
        self.assertEqual(r["points"],80)
        self.assertEqual(r["contiguous"],1)

    def test_padded_batches(self):
        from reach4_packing import plan
        from random import Random
        rng=Random(717)
        self.assertEqual(list(plan([])),[])
        widths=[1500]+[350]*9
        self.assertEqual(len(list(plan(widths))),2)
        for n in (1,2,5,17,79,177,256):
            lengths=[rng.randint(32,2800) for _ in range(n)]
            sorted_ids=sorted(range(n),key=lambda i:-lengths[i])
            packages=list(plan(lengths))
            self.assertEqual([i for group,_ in packages for i in group],sorted_ids)
            for group,width in packages:
                self.assertLessEqual(len(group),80)
                self.assertLessEqual(width*len(group),20480)
                self.assertEqual(width,((max(lengths[x] for x in group)+31)//32)*32)
            greedy_cost=0
            j=0
            while j<n:
                width=32*((lengths[sorted_ids[j]]+31)//32)
                m=min(80,20480//width,n-j)
                greedy_cost+=width*m+1024
                j+=m
            self.assertLessEqual(sum(len(g)*w+1024 for g,w in packages),greedy_cost)

    def test_history(self):
        name=max(keys("dev"),key=lambda x:len(LEVELS[x]["path"]))
        g=Player(name)
        for a in LEVELS[name]["path"][:-1]:g.play(a)
        n=len(LEVELS[name]["path"])-1
        self.assertGreater(n,9)
        self.assertEqual(n,len(g.stream.changes))
        self.assertEqual(n+1,len(g.e.frames))
        self.assertEqual(n,sum(m for _,m in g.stream.events))
        self.assertEqual(n,sum(g.stream.by_trigger.values()))
        q=g.ask()
        self.assertNotIn(name,q.decision(0))
        self.assertIn("".join(g.stream.changes),q.decision(0))

    def test_reuse(self):
        policy=Repeat()
        names=["ls20-c-01","ft09-c-01","ar25-c-08","lp85-c-04","sb26-c-04"]
        names.append(min((k for k in keys("test") if LEVELS[k]["source"]=="official"),key=lambda k:len(LEVELS[k]["path"])))
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            prefix,idx=reference(names)
            data=blank_bases(prefix)
            dump(d/"prefixes.json.gz",prefix)
            frames=prefix["images"]
            previous=None
            for i,pairs in enumerate(schedule(data),1):
                self.assertTrue(all(len(data[name]["actions"])-t==i for name,t in pairs))
                results=compute_layer(policy,data,idx,pairs,i,previous)
                self.assertEqual(results["k"],i)
                previous=results
                frames.update(results["images"])
                dump(d/"parts"/f"{i:03}.json.gz",results)
            for h,raw in frames.items():self.assertEqual(h,hashlib.sha256(zlib.decompress(base64.b64decode(raw))).hexdigest())
            result=assemble(d)
            self.assertLess(result["distinct_decisions"],result["logical_decisions"])
            for r in result["records"]:
                winners=[]
                for k,status,events,obs in trajectories(d,r):
                    self.assertEqual((status,events,obs),direct(policy,r["key"],k))
                    if status=="advance":winners.append(k)
                self.assertEqual(r["won"],winners)


if __name__=="__main__":unittest.main()
