"""Check the actual attention kernels, adapter routing, backward, and cached decode."""
import json
import os
import time
from pathlib import Path

start=time.time()
import torch
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
from peft import get_peft_model,LoraConfig
root=Path(os.environ["ROOT"])
config=AutoConfig.from_pretrained(root/"models/modelscope/Qwen3.5-4B")
config.text_config.num_hidden_layers=4
config.text_config.layer_types=config.text_config.layer_types[:4]
config.text_config.vocab_size=512
config.text_config.eos_token_id=2
config.vision_config.depth=1
config._attn_implementation="sdpa"
with torch.device("cuda"):
    model=Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16)
model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,
    target_modules=r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|out_proj))",task_type="CAUSAL_LM"))
x=torch.randint(20,512,(1,257),device="cuda")
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
model.train()
model(x,use_cache=False,logits_to_keep=3).logits.float().mean().backward()
assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters() if p.requires_grad)
model.eval()
with torch.inference_mode():
    out=model.generate(x,do_sample=False,min_new_tokens=2,max_new_tokens=2,pad_token_id=0,eos_token_id=2)
assert out.shape==(1,259)
print("Kernel and adapter checks passed",time.time()-start,torch.cuda.max_memory_allocated()/2**20)
