"""Run a language and timing check on training histories only."""
from last_history import snapshot
from world import HERE, Episode, LEVELS, keys
from network import Policy, config
import torch, argparse, time, os, random, sys

def main():
    p=config(argparse.ArgumentParser())
    p.add_argument("--base", action="store_true")
    args=p.parse_args()
    policy=Policy(args)
    if not args.base:
        policy.adapt(HERE/"runs/main4/epoch3",train=False)
    data=[]
    pool=[k for k in keys("train") if len(LEVELS[k]["path"])>5]
    random.Random(483).shuffle(pool)
    for key in ["ls20-a-04","lp85-a-03","ar25-official-l02","sk48-official-l02","tr87-b-03"]+pool[:43]:
        e=Episode(key).prefix(len(LEVELS[key]["path"])-5)
        row,question=snapshot(e)
        data.append(policy.start+question+policy.end)
    print("Example",repr(data[0]),flush=True)
    tok=policy.tok
    tok.padding_side="left"
    print("Stop",policy.net.generation_config.eos_token_id,tok.pad_token_id,tok.eos_token_id,flush=True)
    with torch.no_grad():
        for n in (5,24,48):
            batch=tok(data[:n],padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
            start=time.time()
            out=policy.net.generate(**batch,max_new_tokens=36,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)
            tokens=out[:,batch["input_ids"].shape[-1]:].cpu().tolist()
            print("Batch",n,"shape",batch.input_ids.shape,"time",time.time()-start,"peak",torch.cuda.max_memory_allocated()/2**30,flush=True)
            for i,t in enumerate(tokens[:(5 if n!=24 else n)]):
                print(i,repr(tok.decode(t,skip_special_tokens=True)),flush=True)
            if n==5:print("First IDs",tokens[0],flush=True)
    print("Finished rule generation check",flush=True)

if __name__=="__main__":
    main()
