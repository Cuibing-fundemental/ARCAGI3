"""Optional exact CUDA graph replay of the installed 4B delta-rule function in inference only."""
from collections import Counter,OrderedDict
import time
import os
import torch


class Graphs:
    def __init__(self,original,layers,ceiling=4096,max_entries=24,delay=2):
        self.fn=original
        self.delay=delay
        self.layers=layers
        self.ceiling=ceiling
        self.entries=OrderedDict()
        self.calls=Counter()
        self.max_entries=max_entries
        self.pool=torch.cuda.graph_pool_handle()
        self.stream=torch.cuda.Stream()
        self.events=Counter()
        self.allocated=0

    def compute(self,values):
        q,k,v,g,beta=values
        return self.fn(q,k,v,g=g,beta=beta,initial_state=None,output_final_state=False,
                       use_qk_l2norm_in_kernel=True,cu_seqlens=None)[0]

    def record(self,values):
        reference=self.compute(values)
        static=tuple(t.clone(memory_format=torch.contiguous_format) for t in values)
        storage=sum(t.numel()*t.element_size() for t in static)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            warm=self.compute(static)
        torch.cuda.current_stream().wait_stream(self.stream)
        assert torch.equal(warm,reference)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,pool=self.pool,stream=self.stream):
            out=self.compute(static)
        graph.replay()
        assert torch.equal(out,reference)
        self.events["captures"]+=1
        self.allocated+=storage
        return graph,static,out,storage

    def __call__(self,query,key,value,*,g,beta,**kw):
        if (not torch.is_inference_mode_enabled() or query.shape[0]*query.shape[1]>self.ceiling
            or kw.get("initial_state") is not None or kw.get("output_final_state")
            or not kw.get("use_qk_l2norm_in_kernel") or kw.get("cu_seqlens") is not None
            or not set(kw)<={"initial_state","output_final_state","use_qk_l2norm_in_kernel","cu_seqlens"}):
            return self.fn(query,key,value,g=g,beta=beta,**kw)
        args=(query,key,value,g,beta)
        shape=tuple((t.shape,t.dtype) for t in args)
        self.calls[shape]+=1
        if shape not in self.entries:
            if self.calls[shape]<=self.delay*self.layers:
                return self.compute(args),None
            while self.entries and (len(self.entries)>=self.max_entries or self.allocated>1024**3):
                _,old=self.entries.popitem(last=False)
                self.allocated-=old[-1]
                del old
                self.events["evictions"]+=1
            self.entries[shape]=self.record(args)
        else:
            self.entries.move_to_end(shape)
        graph,static,out,storage=self.entries[shape]
        for buf,source in zip(static,args,strict=True):buf.copy_(source)
        graph.replay()
        materialized=out.clone()
        if self.calls[shape]==self.delay*self.layers+2:
            assert torch.equal(materialized,self.compute(args))
            self.events["checked"]+=1
        self.events["replays"]+=1
        return materialized,None


def install(p,**kwargs):
    modules=[m for m in p.net.modules() if hasattr(m,"chunk_gated_delta_rule")]
    assert modules and all(m.chunk_gated_delta_rule is modules[0].chunk_gated_delta_rule for m in modules)
    source=modules[0].chunk_gated_delta_rule
    assert source.__name__=="torch_chunk_gated_delta_rule"
    wrapper=Graphs(source,len(modules),**kwargs)
    for module in modules:module.chunk_gated_delta_rule=wrapper
    return wrapper


def unplug(p,wrapper):
    for m in p.net.modules():
        if getattr(m,"chunk_gated_delta_rule",None) is wrapper:
            m.chunk_gated_delta_rule=wrapper.fn


@torch.inference_mode()
def benchmark(p):
    import random
    from reach4_core import ROOT,save
    rng=random.Random(4711)
    shapes=[(1,128),(3,128),(1,576),(3,544),(2,1024),(6,512),(16,128),(4,1024)]
    records=[]
    jobs=[]

    def timed(a,b):
        torch.cuda.synchronize()
        start=time.perf_counter()
        for t in range(8):p.logits(a if t%2 else b)
        torch.cuda.synchronize()
        return (time.perf_counter()-start)/8

    for n,d in shapes:
        samples=[([rng.randrange(32,45000) for _ in range(d-j)],list(range(26))) for j in range(n)]
        other=[([rng.randrange(32,45000) for _ in range(d-j)],[0,1,2,3]) for j in range(n)]
        ref=p.logits(samples)
        expected=p.logits(other)
        before=timed(samples,other)
        jobs.append((n,d,samples,other,ref,expected,before))
    graph=install(p,ceiling=4096,delay=0)
    for n,d,samples,other,ref,expected,before in jobs:
        observed=p.logits(samples)
        second=p.logits(other)
        assert torch.equal(ref,observed) and torch.equal(second,expected)
        after=timed(samples,other)
        assert torch.equal(p.logits(samples),ref) and torch.equal(p.logits(other),expected)
        records.append(dict(n=n,d=d,before_ms=round(before*1000,2),after_ms=round(after*1000,2),
                   speedup=round(before/after,3),memory=graph.allocated,events=dict(graph.events)))
        print("Identical logits",records[-1],flush=True)
    for _ in range(2):
        rng.shuffle(jobs)
        for n,d,samples,other,ref,expected,before in jobs:
            assert torch.equal(p.logits(samples),ref) and torch.equal(p.logits(other),expected)
    assert graph.events["captures"]==graph.events["checked"]==len(shapes)
    save(ROOT/"profile/graph.json",records)
    print("Graph benchmark complete",flush=True)


if __name__=="__main__":
    from reach4_infer import load_policy
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0"
    os.environ["REACH4_GRAPHS"]="0"
    policy=load_policy("base")
    benchmark(policy)
