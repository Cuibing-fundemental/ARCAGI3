"""Offline only. Measure alternative shortest continuations on the 90 held-out custom levels."""
import argparse
from collections import Counter,defaultdict
from multiprocessing import get_context
from world import HERE,DB,DS,keys,load_module,LEVELS,save,digest,read_json
from last_bfs import SETS,bfs
from last_plan import certificate
from reach4_history import Player,_isolated_game
from reach4_verify import OUT
from reach4_metric import score
from reach4_analysis import table,trusted
from reach4_core import ROOT,load,schedule,sha

OUTPUT=OUT/"checked"/"custom-options.json"
EVIDENCE=HERE/"last-study"/"bfs.json"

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
        ep=_isolated_game(self.name).prefix(t)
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
    name,empty=job
    graph=Optimal(name)
    path=LEVELS[name]["path"]
    actor=Player(name)
    menus=[]
    for a in path:
        q=actor.ask()
        menus.append((digest(actor.e.grid),q.options))
        actor.play(a)
    rows=[]
    for k in range(1,len(path)+1):
        t=len(path)-k
        before,menu=menus[t]
        initial=graph.initial(t)
        assert graph.suffix(graph.game.transition(initial,path[t]),t+1) is not None
        choices=[]
        for letter,a in menu.items():
            child=graph.game.transition(initial,a)
            solution=graph.suffix(child,t+1)
            if solution is not None:
                ep=_isolated_game(name).prefix(t)
                assert digest(ep.grid)==before
                ep.play(a)
                after=digest(ep.grid)
                assert ep.status==("advance" if k==1 else "running")
                for v in solution:ep.play(v)
                assert ep.status=="advance" and len(ep.history)==len(path)
                graph.native+=1
            else:after=None
            choices.append(dict(letter=letter,move=a,path=solution,after=after))
        rows.append(dict(key=name,k=k,t=t,m=len(path),start=before,reference=path[t],choices=choices))
    return name,rows,graph.describe()


def inspect(job):
    name,cases=job
    graph=Optimal(name)
    rows=[]
    for example,runs in cases:
        k,t=example["k"],example["t"]
        candidates={c["move"]:c["path"] for c in example["choices"]}
        initial=graph.initial(t)
        row=dict(key=name,m=graph.length,k=k,prefix=t,options=len(candidates),
                 viable=sum(p is not None for p in candidates.values()))
        for stage,tail in runs.items():
            actions=tail["moves"]
            state=initial
            depth=0
            witness=None
            for i,a in enumerate(actions,1):
                state=graph.game.transition(state,a)
                extension=graph.suffix(state,t+i)
                if extension is None:break
                depth=i
                witness=extension
            if depth:graph.replay(t,tuple(actions[:depth])+witness,tail["observations"][:depth])
            assert (depth>0)==(candidates[actions[0]] is not None)
            assert (depth==k)==tail["win"]
            row.update({stage+"_first":actions[0],stage+"_kept":depth,stage+"_win":int(depth==k),
                        stage+"_completion":" ".join(map(str,witness)) if depth else ""})
        rows.append(row)
    return name,rows,graph.describe()


def execute(fn,jobs,workers):
    proof=read_json(EVIDENCE)
    assert len(jobs)==90
    queue=sorted(jobs.items(),key=lambda pair:-proof[pair[0]]["expanded"])
    entries=[]
    report={}
    with get_context("fork").Pool(workers,maxtasksperchild=4) as pool:
        for name,rows,stats in pool.imap_unordered(fn,queue):
            assert stats["expanded"]>=proof[name]["expanded"]
            report[name]=stats
            entries.extend(rows)
            if len(report)%15==0:print("Searched custom levels",len(report),flush=True)
    assert len(entries)==787
    return sorted(entries,key=lambda r:(r["k"],r["key"])),report


def process_menu(workers):
    labels={(r["key"],r["t"]):r["same"] for r in read_json(DS/"labels_test.json")}
    custom={name:None for name in keys("test") if LEVELS[name]["source"]=="custom"}
    rows,details=execute(survey,custom,workers)
    totals=Counter()
    best=Counter()
    for r in rows:
        valid={c["letter"] for c in r["choices"] if c["path"] is not None}
        covered=set(labels[r["key"],r["t"]])
        totals.update(starts=1,actions=len(r["choices"]),viable=len(valid),
             missing_exact=int(not any(c["move"]==r["reference"] for c in r["choices"])),
             without_label=int(not covered),without_option=int(not valid),multiple=int(len(valid)>1),
             alternative=int(bool(valid-covered)),recovered=int(bool(valid) and not covered),
             same_image_dead_end=int(bool(covered-valid)))
        if valid:best[r["key"]]=r["k"]
    totals["first_step_bound"]=sum(score(len(LEVELS[n]["path"]),best[n]) for n in custom)/len(custom)
    assert totals["viable"]==sum(v["replayed"] for v in details.values())
    save(OUTPUT,dict(rows=rows,details=details,counts=dict(totals),script=sha(__file__),proof=sha(EVIDENCE)))
    print("Custom menu checks",dict(totals),flush=True)


def collect(stage,records):
    levels=trusted(stage)
    path=HERE/"artifacts/reach4-study/repeat-ascending" if stage=="repeat" else ROOT/stage/"test"
    bases=load(path/"prefixes.json.gz")["bases"]
    prior={}
    for k,items in enumerate(schedule(bases),1):
        if k>42:break
        layer=load(path/"parts"/f"{k:03}.json.gz")
        nodes={r["key"]:r for r in layer["trials"]}
        for (name,t),pred in zip(items,layer["predictions"],strict=True):
            if LEVELS[name]["source"]!="custom":continue
            if name in nodes:
                moves=[event[0] for event in nodes[name]["events"]]
                observed=nodes[name]["frames"]
            else:
                moves=[pred[0]]+(prior[name]["moves"] if name in prior else [])
                observed=[bases[name]["frames"][t+1]]+(prior[name]["observations"] if name in prior else [])
            assert len(moves)==len(observed)==layer["results"][name][1]
            prior[name]=dict(moves=moves,observations=observed,win=k in levels[name]["won"])
            records[name,k][stage]=prior[name]


def process_results(dest,workers):
    menu=read_json(OUTPUT)
    assert menu["script"]==sha(__file__) and menu["proof"]==sha(EVIDENCE)
    summary=read_json(dest/"results.json")
    stages=summary["stages"]
    paths=defaultdict(dict)
    for stage in stages:collect(stage,paths)
    assert len(paths)==787
    jobs=defaultdict(list)
    for r in menu["rows"]:jobs[r["key"]].append((r,paths[r["key"],r["k"]]))
    cases,report=execute(inspect,jobs,workers)
    table(dest/"paths.csv",cases)
    result={}
    for label,subset in {"all":cases,"at_least_3":[r for r in cases if r["k"]>=3],
                          "at_least_5":[r for r in cases if r["k"]>=5],
                          "prefix_5_to_10":[r for r in cases if r["prefix"] and 5<=r["k"]<=10],
                          "opening":[r for r in cases if r["prefix"]==0]}.items():
        values={stage:dict(steps=[sum(r[stage+"_kept"]>=t for r in subset) for t in range(1,6)],
                           wins=sum(r[stage+"_win"] for r in subset)) for stage in stages}
        result[label]=dict(n=len(subset),available=sum(r["viable"]>0 for r in subset),values=values)
    for stage in stages:
        assert result["all"]["values"][stage]["wins"]==summary["groups"]["custom"][stage]["successful_starts"]
    assert result["prefix_5_to_10"]["n"]==241
    save(dest/"paths.json",dict(menu=menu["counts"],details=report,summary=result))
    print("At least 5 steps",result["at_least_5"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--survey",action="store_true")
    p.add_argument("--partial",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    cfg=p.parse_args()
    if cfg.survey:process_menu(cfg.workers)
    else:process_results(OUT/"partial" if cfg.partial else OUT,cfg.workers)
