"""Minimize right-padding plus a fixed per-forward cost for sorted variable-length inputs."""


def plan(lengths,limit=20480,max_batch=80,overhead=1024):
    """Return stable groups without changing tokens, order among ties or legal options."""
    assert limit>0 and max_batch>0 and overhead>=0
    order=sorted(range(len(lengths)),key=lambda i:-lengths[i])
    aligned=[((lengths[i]+31)//32)*32 for i in order]
    assert all(0<x<=limit for x in aligned)
    n=len(order)
    fee=[0]*(n+1)
    cuts=[None]*n
    for i in range(n-1,-1,-1):
        upper=min(n-i,max_batch,limit//aligned[i])
        cost,negative=min((nxt*aligned[i]+overhead+fee[i+nxt],-nxt) for nxt in range(1,upper+1))
        fee[i]=cost
        cuts[i]=i-negative
    i=0
    while i<n:
        stop=cuts[i]
        yield order[i:stop],aligned[i]
        i=stop
