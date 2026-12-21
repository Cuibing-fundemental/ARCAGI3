"""Check the auxiliary objective, including its longest batch, before committing to a run."""
from train9 import OUT, read_json, student, initial, examples, micro, teacher_loss
import torch

def main():
    p=student(initial(),True)
    p.model.train()
    sample=read_json(OUT/"pilot-verified.json")
    rows=examples(p,{(t["key"],t["t"]):t for t in sample})
    chains=[row for row in rows if row[4]]
    assert len(sample)==len(chains)>1
    for batch in micro(chains,lambda r:len(r[4][0])):
        p.model.zero_grad(set_to_none=True)
        loss=teacher_loss(p,batch)/sum(r[2] for r in batch)
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(p.params,1.,error_if_nonfinite=True))
        assert grad>0 and float(loss.detach())>0
        print("Reasoning gradient verified",len(batch),len(batch[0][4][0]),float(loss.detach()),grad,
              round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)

if __name__=="__main__":
    main()
