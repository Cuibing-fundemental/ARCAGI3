"""Check summed gradients, optimizer state recovery and the unmodified batch schedule."""
import hashlib
from pathlib import Path
import tempfile
from train9 import (OUT, student, initial, examples, schedule, read_json, save, torch, gradients, rank_size, sync,
                    ensure_equal, teacher_step, direct_loss, tasks, snapshot, restore, get_cosine_schedule_with_warmup)

def test_parallel():
    rank,world=rank_size()
    assert world==2
    rows=read_json(OUT/"pilot-verified.json")
    p=student(initial(),True)
    data=examples(p,{(r["key"],r["t"]):r for r in rows})
    plan=list(schedule(data))
    assert len(plan)==2 and all(len(e)==210 for e in plan)
    base=OUT.parents[1]/"distill9-20261218"/"runs"/"train"/"cot"/"protocol.json"
    assert read_json(base)["plan"]==hashlib.sha256(str(plan).encode()).hexdigest()
    p.model.train()
    ensure_equal(p)
    opt=torch.optim.AdamW(p.params,lr=2.5e-5,weight_decay=.01,fused=True)
    sched=get_cosine_schedule_with_warmup(opt,29,420)
    partial=[r for r in data if r[4]]
    assert len(partial)>0
    selected=min(partial,key=lambda r:len(r[4][0]))
    work=[r for r in data if r[4] is None][:19]+[selected]
    direct,aux,peak=gradients(p,work)
    assert direct>0 and aux>0
    reference=torch.cat([t.grad.flatten() for t in p.params]).detach().cpu()
    if rank==0:
        p.model.zero_grad(set_to_none=True)
        total=sum(r[2] for r in work)
        a=b=0.
        for is_reasoning,batch in tasks(work,1)[0]:
            if is_reasoning:
                b+=teacher_step(p,batch,total)
            else:
                val=direct_loss(p,batch)/total
                val.backward()
                a+=float(val.detach())
        check=torch.cat([t.grad.flatten() for t in p.params]).detach().cpu()
        error=(reference-check).norm()/check.norm()
        cosine=torch.nn.functional.cosine_similarity(reference,check,dim=0)
        assert abs(direct-a)<.0002 and abs(aux-b)<.0002 and float(error)<.003 and cosine>.99998
        print("Gradient agreement",float(error),float(cosine),direct,aux,peak,flush=True)
        offset=0
        for t in p.params:
            t.grad=reference[offset:offset+t.numel()].reshape(t.shape).to(t.device)
            offset+=t.numel()
    torch.nn.utils.clip_grad_norm_(p.params,1.,error_if_nonfinite=True)
    opt.step()
    sched.step()
    ensure_equal(p)
    opt.zero_grad(set_to_none=True)
    if rank==0:
        with tempfile.TemporaryDirectory(dir=OUT) as d:
            path=Path(d)
            save(path/"protocol.json",{"mode":"smoke"})
            snapshot(path,p,opt,sched,[{"step":1}],[])
            check=p.params[0].detach().clone()
            with torch.no_grad():p.params[0].zero_()
            log,candidates=restore(path,p,opt,sched)
            assert log==[{"step":1}] and not candidates and torch.equal(p.params[0],check)
            assert sched.last_epoch==1
    sync()
    ensure_equal(p)
    for i in range(2):
        direct,aux,peak=gradients(p,data[20*i:20*i+20])
        torch.nn.utils.clip_grad_norm_(p.params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        ensure_equal(p)
    if rank==0:print("Parallel optimizer, schedule and recovery verified",flush=True)
