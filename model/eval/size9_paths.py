"""Recover alternative shortest continuations in custom held-out handoffs, entirely offline."""
import argparse
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from world import HERE, DB, DS, LEVELS, Episode, keys, digest, load_module, read_json, save
from last_bfs import SETS, bfs
from last_branches import verified as checked
from last_plan import WINDOWS, sha, certificate
from last_analysis import write_csv, verified_rows as policy4
from size9_analysis import verified_rows as policy9
from analyze import paired

OUT=HERE/"size9-study"
FILE=OUT/"checked"/"optimal-actions.json"
BFS_PROOF=HERE/"last-study"/"bfs.json"
ARMS=("sft","terminal","bonus")
AGENTS=tuple(str(size)+"B_"+a for size in (4,9) for a in ARMS)


class Optimal:
    """Retain all equal-depth parents up to the first goal layer, using the project's BFS keys."""
    def __init__(self,key):
        self.name=key
        spec=LEVELS[key]
        assert spec["split"]=="test" and spec["source"]=="custom"
        self.length=len(spec["path"])
        assert certificate(key)["bfs_steps"]==self.length
        g=spec["game"]
        self.game=game=load_module(DB/"custom"/g/"game.py").create_game()
        assert game.search_actions_complete
        script=SETS/g/"search.py"
        opt=load_module(script) if script.is_file() else None
        self.actions=getattr(opt,"actions",bfs.__globals__["checked_search_actions"])
        self.identity=ident=getattr(opt,"key",None)
        self.base=base=game.initial_game(spec["level"],0)
        if ident is None:
            try:
                hash(base)
                self.identity=ident=lambda s:s
            except TypeError:
                self.identity=ident=lambda s:bfs.__globals__["digest"](game.serialize_state(s))
        self.ids=ids={ident(base):0}
        self.depth=depth=[0]
        incoming=[[]]
        front=[(0,base)]
        solutions={}
        self.expanded=0
        for d in range(1,self.length+1):
            nex=[]
            for origin,s in front:
                self.expanded+=1
                for action in self.actions(game,s):
                    child=game.transition(s,action)
                    if game.is_goal(child):
                        assert d==self.length,(key,d,self.length)
                        solutions.setdefault(origin,(action,))
                        continue
                    if d==self.length or game.is_terminal(child):continue
                    h=ident(child)
                    node=ids.get(h)
                    if node is None:
                        node=len(depth)
                        ids[h]=node
                        depth.append(d)
                        incoming.append([])
                        nex.append((node,child))
                    if depth[node]==d:incoming[node].append((origin,action))
            front=nex
        assert solutions,key
        reverse=list(solutions)
        for node in reverse:
            for origin,action in incoming[node]:
                if origin in solutions:continue
                solutions[origin]=(action,)+solutions[node]
                reverse.append(origin)
        assert len(solutions[0])==self.length
        self.solutions=solutions
        self.unknown=0
        self.recovered=0
        self.native=0

    def extra(self,child,left):
        # A raw click may be outside the solver's representative action set.
        # For an unseen state, search the remaining budget from that state as well.
        self.unknown+=1
        front=[(child,())]
        seen={self.identity(child)}
        for i in range(left):
            nex=[]
            for state,path in front:
                for a in self.actions(self.game,state):
                    r=self.game.transition(state,a)
                    if self.game.is_goal(r):
                        assert i==left-1
                        self.recovered+=1
                        return path+(a,)
                    if i==left-1 or self.game.is_terminal(r):continue
                    h=self.identity(r)
                    if h in seen:continue
                    seen.add(h)
                    nex.append((r,path+(a,)))
            front=nex
        return None

    def suffix(self,state,d):
        assert 1<=d<=self.length
        if self.game.is_goal(state):
            assert d==self.length
            return ()
        if self.game.is_terminal(state) or d==self.length:return None
        node=self.ids.get(self.identity(state))
        if node is None or self.depth[node]>d:return self.extra(state,self.length-d)
        if self.depth[node]<d:return None
        return self.solutions.get(node)

    def initial(self,t):
        s=self.base
        for d,a in enumerate(LEVELS[self.name]["path"][:t],1):
            s=self.game.transition(s,a)
            assert self.suffix(s,d) is not None
        return s

    def replay(self,t,actions,observed):
        ep=Episode(self.name).prefix(t)
        assert t+len(actions)==self.length
        for i,act in enumerate(actions):
            ep.play(act)
            if i<len(observed):assert digest(ep.grid)==observed[i]
            assert ep.status==("advance" if i==len(actions)-1 else "running")
        self.native+=1

    def describe(self):
        return dict(expanded=self.expanded,good_states=len(self.solutions),
                    outside=self.unknown,extra_solutions=self.recovered,replayed=self.native)


def survey(job):
    k,items=job
    graph=Optimal(k)
    data=[]
    for case,known in items:
        n=case["window"]
        t=case["prefix"]
        assert t+n==graph.length
        state=graph.initial(t)
        row=dict(key=k,window=n,prefix=t,start=case["start"],actions=[])
        for option in case["choices"]:
            a=option["action"]
            r=graph.game.transition(state,a)
            witness=graph.suffix(r,t+1)
            if witness is not None:
                assert option["status"]=="running"
                graph.replay(t,(a,)+witness,[option["after"]])
            row["actions"].append(dict(a=a,reference=int(option["letter"] in known),suffix=witness))
        exact=LEVELS[k]["path"][t]
        assert graph.suffix(graph.game.transition(state,exact),t+1) is not None
        row["includes_exact"]=int(any(o["a"]==exact for o in row["actions"]))
        data.append(row)
    return k,data,graph.describe()


def policies(job):
    k,items=job
    graph=Optimal(k)
    rows=[]
    for record,reports in items:
        n=record["window"]
        t=record["prefix"]
        initial=graph.initial(t)
        options={o["a"]:o for o in record["actions"]}
        row=dict(key=k,window=n,prefix=t,n_options=len(options),
                 n_optimal=sum(r["suffix"] is not None for r in options.values()))
        for name,report in reports.items():
            actions=[step[0] for step in report["steps"]]
            observations=[step[1] for step in report["steps"]]
            assert record["start"]==report["start"] and report["prefix"]==t and report["limit"]==n
            state=initial
            best=0
            tail=None
            for j,a in enumerate(actions,1):
                state=graph.game.transition(state,a)
                solution=graph.suffix(state,t+j)
                if solution is None:break
                tail=solution
                best=j
            if best:graph.replay(t,tuple(actions[:best])+tail,observations[:best])
            first=options[actions[0]]
            win=int(report["status"]=="advance")
            assert (best>0)==(first["suffix"] is not None) and win==int(best==n)
            for label,value in dict(action=actions[0],reference=first["reference"],opt1=int(best>0),
                                    opt2=int(best>=2),opt3=int(best>=3),kept=best,won=win,
                                    witness=" ".join(map(str,tail)) if best else "").items():
                row[name+"_"+label]=value
        rows.append(row)
    return k,rows,graph.describe()


def run_jobs(jobs,workers,fn):
    proof=read_json(BFS_PROOF)
    workload=sorted(jobs.items(),key=lambda r:-proof[r[0]]["expanded"])
    assert len(jobs)==62
    stats={}
    table={}
    with get_context("fork").Pool(workers,maxtasksperchild=6) as pool:
        for k,samples,result in pool.imap_unordered(fn,workload):
            stats[k]=result
            assert result["expanded"]>=proof[k]["expanded"]
            for row in samples:table[k,row["window"]]=row
            if len(stats)%10==0:print("Verified levels",len(stats),"of",len(jobs),flush=True)
    assert len(table)==241
    return [table[p] for p in sorted(table)],stats


def do_survey(workers):
    jobs=defaultdict(list)
    labels={(r["key"],r["t"]):r["same"] for r in read_json(DS/"labels_test.json")}
    for (key,n),case in checked().items():
        if LEVELS[key]["source"]!="custom":continue
        jobs[key].append((case,labels[key,case["prefix"]]))
    rows,stats=run_jobs(jobs,workers,survey)
    count=Counter()
    for row in rows:
        options=row["actions"]
        count["missing_exact"]+=1-row["includes_exact"]
        count["missing_reference"]+=int(not any(r["reference"] for r in options))
        count["missing_optimal"]+=int(not any(r["suffix"] is not None for r in options))
        count["several"]+=int(sum(r["suffix"] is not None for r in options)>1)
        count["alternative"]+=int(any(r["suffix"] is not None and not r["reference"] for r in options))
        count["other_way"]+=sum(r["suffix"] is not None and not r["reference"] for r in options)
        count["no_way"]+=sum(r["suffix"] is None and r["reference"] for r in options)
        count["total"]+=len(options)
    save(FILE,dict(proof=sha(BFS_PROOF),report=dict(count),stats=stats,rows=rows))
    print("Survey",dict(count),sum((Counter(t) for t in stats.values()),Counter()))


def summarize(rows):
    groups={"all":rows,"multiple":[r for r in rows if r["n_optimal"]>1],
            "single":[r for r in rows if r["n_optimal"]==1],
            "none":[r for r in rows if not r["n_optimal"]]}
    for n in WINDOWS:groups[str(n)]=[r for r in rows if r["window"]==n]
    out={}
    for tag,data in groups.items():
        if not data:continue
        rec=dict(n=len(data),levels=len({r["key"] for r in data}),agents={},scale={})
        out[tag]=rec
        for name in AGENTS:
            tot={field:sum(r[name+"_"+field] for r in data)
                 for field in ("reference","opt1","opt2","opt3","kept","won")}
            tot["additional"]=sum(r[name+"_opt1"]>r[name+"_reference"] for r in data)
            tot["invalid"]=sum(r[name+"_opt1"]<r[name+"_reference"] for r in data)
            tot["fraction"]=sum(r[name+"_kept"]/r["window"] for r in data)/len(data)
            rec["agents"][name]=tot
        if tag=="all":
            for arm in ARMS:
                rec["scale"][arm]={}
                for field in ("reference","opt1","opt2","opt3","won"):
                    diffs=[r["9B_"+arm+"_"+field]-r["4B_"+arm+"_"+field] for r in data]
                    rec["scale"][arm][field]=paired([LEVELS[r["key"]]["game"] for r in data],diffs)
    return out


def do_policies(workers):
    doc=read_json(FILE)
    assert doc["proof"]==sha(BFS_PROOF)
    cases={(r["key"],r["window"]):r for r in doc["rows"]}
    jobs=defaultdict(list)
    for n in WINDOWS:
        memory={}
        for s,fn in [(4,policy4),(9,policy9)]:
            for arm in ARMS:
                memory[str(s)+"B_"+arm]={r["key"]:r for r in fn(arm,n)[0]}
        for key in keys("test"):
            if (key,n) not in cases:continue
            jobs[key].append((cases[key,n],{name:idx[key] for name,idx in memory.items()}))
    rows,stats=run_jobs(jobs,workers,policies)
    write_csv(OUT/"paths.csv",rows)
    report=summarize(rows)
    save(OUT/"paths.json",dict(proof=sha(FILE),stats=stats,groups=report))
    print("Optimal path checks",report["all"]["agents"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--survey",action="store_true")
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    (do_survey if args.survey else do_policies)(args.workers)
