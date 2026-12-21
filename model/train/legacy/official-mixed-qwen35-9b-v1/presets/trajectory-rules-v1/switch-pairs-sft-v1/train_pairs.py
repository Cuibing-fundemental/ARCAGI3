"""Train a fresh attention LoRA using intact pairs and an anti-repeat contrast on verified switches."""
import math
import random
import time
import hashlib
from prepare_pairs import HERE, PRESET, read, records, write
from policy import load, torch
from two_stage import ACT_SYSTEM, RULE_SYSTEM, actor_text, chat
from torch.nn import functional as F
from mixed_env import native_code

def loss_for_response(tok, model, system, prompt, target, competing=None):
    context = chat(tok, system, prompt)
    suffix = tok.encode(target, add_special_tokens=False) + [tok.eos_token_id]
    assert len(context) + len(suffix) <= 6144
    ids = torch.tensor([context + suffix], device="cuda")
    logits = model(ids, use_cache=False, logits_to_keep=len(suffix) + 1).logits[0, :-1].float()
    ce = F.cross_entropy(logits, ids[0, -len(suffix):])
    if competing is None:
        return ce
    wrong = tok.encode(competing, add_special_tokens=False) + [tok.eos_token_id]
    where = next(i for i, (a, b) in enumerate(zip(suffix, wrong)) if a != b)
    return ce + 0.5 * F.softplus(logits[where, wrong[where]] - logits[where, suffix[where]])

def train():
    start = time.monotonic()
    assert torch.cuda.device_count() == 1 and "5090" in torch.cuda.get_device_name(0)
    split = read(HERE / "split.json")
    pairs = read(HERE / "train.json")
    notes = {r["key"]: r for r in records(PRESET / "data/rule_targets.jsonl")}
    units = [[(RULE_SYSTEM, notes[k]["probe"]["evidence"], notes[k]["rule"], None)] for k in split["train_levels"]]
    for r in pairs:
        rule = notes[r["key"]]["rule"]
        actions = [native_code(r[k]) for k in ("a", "b")]
        first = (ACT_SYSTEM, actor_text(rule, r["first"]["obs"]), actions[0], None)
        second = (ACT_SYSTEM, actor_text(rule, r["second"]["obs"]), actions[1],
                  actions[0] if r["bucket"] == "switch" else None)
        units.append([first, second])
    random.Random(1209).shuffle(units)
    tok, model = load("new")
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    batches = []
    batch = []
    for unit in units:
        if len(batch) + len(unit) > 8:
            batches.append(batch)
            batch = []
        batch.extend(unit)
    if batch:
        batches.append(batch)
    stats = []
    for i, batch in enumerate(batches, 1):
        opt.zero_grad()
        value = 0.
        for item in batch:
            loss = loss_for_response(tok, model, *item) / len(batch)
            loss.backward()
            value += float(loss.detach())
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        assert math.isfinite(norm) and math.isfinite(value)
        opt.step()
        stats.append(dict(step=i, examples=len(batch), loss=value, grad_norm=norm))
        if i % 25 == 0:
            print("Completed update", i, "of", len(batches), flush=True)
    dst = HERE / "sft_pair_adapter"
    model.save_pretrained(dst)
    torch.cuda.synchronize()
    write(HERE / "training.json", dict(seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
        gpu=torch.cuda.get_device_name(), trainable=sum(p.numel() for p in params), rules=len(split["train_levels"]),
        pairs=len(pairs), batches=len(batches), updates=stats, initialization="fresh base LoRA", epoch=1,
        rank_weight=0.5, adapter_sha256=hashlib.sha256((dst/"adapter_model.safetensors").read_bytes()).hexdigest()))
    print("Training complete", flush=True)

if __name__ == "__main__":
    train()

