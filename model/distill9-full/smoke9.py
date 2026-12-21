"""Verify full-context gradients at increasing lengths, without saving model updates."""
import sys
import time
import torch
from train9 import OUT, read_json, student, initial, examples, micro, teacher_step, direct_loss

def main():
    p=student(initial(),True)
    p.model.train()
    sample=read_json(OUT/"pilot-verified.json")
    rows=examples(p,{(t["key"],t["t"]):t for t in sample})
    chains=sorted([row for row in rows if row[4]],key=lambda r:len(r[4][0]))
    assert len(sample)==len(chains)>0
    batch=[chains[0]]
    for n in [0]+[int(v) for v in sys.argv[1:]]:
        if n:
            row=chains[0]
            tok,prefix,length=row[-1]
            body=tok[prefix:-4]
            size=n-prefix-4
            assert size>0 and len(body)==length
            tokens=tok[:prefix]+(body*(1+size//length))[:size]+tok[-4:]
            assert len(tokens)==n
            batch=[row[:-1]+((tokens,prefix,size),)]
        else:
            batch=[chains[-1]]
        p.model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        loss=teacher_step(p,batch,sum(r[2] for r in batch))
        grad=float(torch.nn.utils.clip_grad_norm_(p.params,1.,error_if_nonfinite=True))
        assert grad>0 and loss>0
        print("Reasoning gradient verified",len(batch),len(batch[0][4][0]),loss,grad,
              round(torch.cuda.max_memory_allocated()/2**30,3),round(time.monotonic()-start,3),flush=True)
    p.model.zero_grad(set_to_none=True)
    direct_loss(p,chains[:2]).backward()
    print("Direct after reasoning",float(torch.nn.utils.clip_grad_norm_(p.params,1.,error_if_nonfinite=True)),flush=True)

if __name__=="__main__":
    main()
