"""Single-token constrained policy with gradients through selected decoder layers."""
from world import HERE, ROOT, REMOTE, DS, save, read_json
from induction import LETTERS
from perception import prompt, manual_text
from pathlib import Path
import argparse, random, os, time, sys, json, math
import numpy as np
import torch
import torch.nn.functional as F
import transformers, peft
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, BitsAndBytesConfig
from peft import get_peft_model, LoraConfig, PeftModel

ABC="ABCDEFGHIJKLMNOPQRSTUVWXYZ"
def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def checkpoint(size):
    if os.environ.get("ARC_MODELS"):
        return Path(os.environ["ARC_MODELS"])/("Qwen3.5-"+size)
    return (ROOT/"models/modelscope" if REMOTE else HERE/"artifacts")/("Qwen3.5-"+size)

def info():
    return dict(torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,
                device=torch.cuda.get_device_name(0),python=sys.version)

def config(p):
    p.add_argument("--size",default="4B")
    p.add_argument("--precision",choices=["nf4","bf16"],default="bf16" if REMOTE else "nf4")
    p.add_argument("--layers",type=int,default=12)
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--seed",type=int,default=4711)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--inference",type=int,default=6 if REMOTE else 4)
    p.add_argument("--checkpointing",action="store_true")
    p.add_argument("--out",default="runs/smoke")
    return p

class Policy:
    def __init__(self,args):
        self.args=args
        seed_all(args.seed)
        path=checkpoint(args.size)
        print("Base",path,info(),vars(args),flush=True)
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        example=self.tok.apply_chat_template([dict(role="user",content="TEXT_SLOT")],tokenize=False,
                                enable_thinking=False,add_generation_prompt=True)
        self.start,self.end=example.split("TEXT_SLOT")
        tokens=[self.tok.encode(c,add_special_tokens=False) for c in ABC]
        assert all(len(k)==1 for k in tokens)
        opts={}
        if args.precision=="nf4":
            opts["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=torch.bfloat16,
                     bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True)
        self.net=Qwen3_5ForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map={"":"cuda"},
                        attn_implementation="sdpa",local_files_only=True,**opts)
        self.model=self.net
        self.model.requires_grad_(False)
        self.model.eval()
        self.windows={}
        self.out_weights=self.net.lm_head.weight.detach()[[k[0] for k in tokens]].contiguous()
        self.size=len(self.net.model.layers)
        self.manuals=read_json(DS/"manuals.json")
        self.ruleitems=sum(self.manuals.values(),[])
        self.reference=self.compile({p["id"]:p["y"] for p in self.ruleitems})
        print("Loaded",self.size,"layers, GiB",torch.cuda.memory_allocated()/2**30,flush=True)

    def adapt(self,path=None,train=True):
        if self.net!=self.model:
            self.net=self.model.unload()
            self.model=self.net
        if path is None:
            args=self.args
            layers=list(range(max(0,self.size-args.layers),self.size))
            adapter=LoraConfig(r=args.rank,lora_alpha=2*args.rank,lora_dropout=0.0,task_type="CAUSAL_LM",
                target_modules=["q_proj","k_proj","v_proj","o_proj","in_proj_qkv","out_proj","gate_proj","up_proj","down_proj"],
                layers_to_transform=layers)
            self.model=get_peft_model(self.net,adapter)
        else:
            self.model=PeftModel.from_pretrained(self.net,path,is_trainable=train)
        if train and self.args.checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        self.model.train(train)
        self.params=[p for p in self.model.parameters() if p.requires_grad]
        self.model.print_trainable_parameters()

    def compile(self,answers):
        return {name:manual_text(items,answers) for name,items in self.manuals.items()}

    def encode(self,content,choices):
        x=self.tok.encode(self.start+content+self.end,add_special_tokens=False)
        allow=[ABC.index(c) for c in choices]
        assert allow and len(allow)==len(set(allow))
        return x,allow

    def logits(self,samples):
        n=len(samples)
        length=((max(len(x) for x,_ in samples)+31)//32)*32
        padded=[x+[self.tok.pad_token_id]*(length-len(x)) for x,_ in samples]
        inputs=torch.tensor(padded,device="cuda")
        idx=torch.arange(n,device="cuda")
        last=torch.tensor([len(x)-1 for x,_ in samples],device="cuda")
        # No left padding. Every output is strictly before the right padding.
        h=self.net.model(input_ids=inputs,use_cache=False).last_hidden_state[idx,last]
        values=F.linear(h.float(),self.out_weights.float())
        mask=torch.tensor([[k in a for k in range(26)] for x,a in samples],device="cuda")
        return values.masked_fill(~mask,-1e8)

    @torch.no_grad()
    def predict(self,samples,batch=None):
        if not samples: return np.empty((0,26))
        self.model.eval()
        batch=batch or self.args.inference
        order=sorted(range(len(samples)),key=lambda j:len(samples[j][0]))
        result=np.empty((len(samples),26),dtype=np.float32)
        for i in range(0,len(samples),batch):
            ids=order[i:i+batch]
            result[ids]=self.logits([samples[j] for j in ids]).cpu().numpy()
        return result

    def rules(self,items):
        scores=self.predict([self.encode(r["question"],LETTERS) for r in items])
        return scores[:,:6].argmax(1).tolist()

    def infer_manual(self):
        preds=self.rules(self.ruleitems)
        ans={p["id"]:a for p,a in zip(self.ruleitems,preds)}
        return ans,self.compile(ans)

def smoke(args):
    policy=Policy(args)
    rows=read_json(DS/"actions_train.json")
    data=[policy.encode(prompt(r,"Demo rules."),r["options"]) for r in rows[::10]]
    data.sort(key=lambda t:-len(t[0]))
    print("Token range",len(data[-1][0]),len(data[0][0]),flush=True)
    batch=data[:args.inference]
    t0=time.time()
    initial=policy.predict(batch)
    print("First forward",time.time()-t0,initial.argmax(1).tolist(),flush=True)
    t0=time.time()
    result=policy.predict(data[:args.inference*4])
    print("Batch forward",round((time.time()-t0)/len(result),4),"sec/example",torch.cuda.max_memory_allocated()/2**30,flush=True)
    policy.adapt()
    opt=torch.optim.AdamW(policy.params,lr=1e-4,fused=True)
    for i in range(5):
        policy.model.train()
        t0=time.time()
        opt.zero_grad(set_to_none=True)
        batch=data[:args.batch]
        batch=[(x+[1]*max(0,640-len(x)),a) for x,a in batch]
        x=policy.logits(batch)
        y=torch.tensor([a[0] for _,a in batch],device="cuda")
        loss=F.cross_entropy(x,y)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(policy.params,1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        print("Smoke update",i,round(loss.item(),6),round(norm.item(),6),"sec",round(time.time()-t0,4),
            "peak",torch.cuda.max_memory_allocated()/2**30,flush=True)
    print("Memory",torch.cuda.mem_get_info(),flush=True)

if __name__=="__main__":
    smoke(config(argparse.ArgumentParser()).parse_args())
