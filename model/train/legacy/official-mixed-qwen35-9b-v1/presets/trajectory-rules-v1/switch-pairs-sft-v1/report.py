"""Verify paired outputs and write the Chinese experiment report."""
import hashlib
import json
import zipfile
from collections import Counter
from prepare_pairs import HERE, PRESET, read, write, native_code

STAGES = ("base","sft","pair")
LABEL = {"base":"基座","sft":"现有 SFT","pair":"新成对 SFT"}
GROUP = {"panel_switch":"两步内必须换动作的残局","switch":"旧 SFT 未见的中间换动作对",
         "panel_repeat":"末两步重复对照","repeat":"旧 SFT 未见的中间重复对照"}

def measure(rows):
    return dict(n=len(rows), first=sum(r["first"]==r["a"] for r in rows),
                second=sum(r["live"]==r["b"] for r in rows),
                stale_exact=sum(r["stale"]==r["b"] for r in rows),
                both=sum(r["first"]==r["a"] and r["live"]==r["b"] for r in rows),
                switched_from_expert=sum(r["live"]!=r["a"] for r in rows),
                predicted_different=sum(r["first"]!=r["live"] for r in rows),
                live_only=sum(r["live"]==r["b"] and r["stale"]!=r["b"] for r in rows),
                stale_only=sum(r["live"]!=r["b"] and r["stale"]==r["b"] for r in rows),
                corrected_repeat=sum(r["a"]!=r["b"] and r["stale"]==r["a"] and r["live"]==r["b"] for r in rows),
                image_flip=sum(r["live"]!=r["stale"] for r in rows),
                duplicate_agreement=sum(r["duplicate_ok"] for r in rows),
                live_win=sum(r.get("live_win",False) for r in rows),
                stale_win=sum(r.get("stale_win",False) for r in rows),
                auto_switch=sum(r.get("auto_second") is not None and r["auto_second"]!=r["first"] for r in rows),
                auto_win=sum(r.get("auto_win",False) for r in rows))

def kind(r):
    if r["a"]>=4096 and r["b"]>=4096:return "click_to_click"
    if r["a"]>=4096:return "click_to_button"
    if r["b"]>=4096:return "button_to_click"
    return "button_to_button"

def paired(rows, models):
    def correct(model, i):
        v=models[model][i]
        return v["a"]==v["first"] and v["b"]==v["live"]
    return {key: [r["id"] for r in rows if (correct("sft",r["id"]),correct("pair",r["id"]))==pattern]
            for key,pattern in (("gained",(False,True)),("lost",(True,False)),("retained",(True,True)))}

def main():
    split=read(HERE/"split.json")
    train=read(HERE/"training.json")
    test=read(HERE/"test.json")
    ids={r["id"] for r in test}
    models={st:read(HERE/(st+"-predictions.json")) for st in STAGES}
    for st in STAGES:
        assert set(models[st])==ids
        for r in test:
            p=models[st][r["id"]]
            assert (r["a"],r["b"],r["bucket"])==(p["a"],p["b"],p["bucket"])
            assert p["input_hash"]==models["base"][r["id"]]["input_hash"]
    assert all(hashlib.sha256((HERE/p).read_bytes()).hexdigest()==d for p,d in split["sha256"].items())
    stats={}; strata={}; changes={}
    resources={st:read(HERE/(st+"-resources.json")) for st in STAGES}
    for group in GROUP:
        cases=[r for r in test if r["bucket"]==group]
        stats[group]={st:measure([models[st][r["id"]] for r in cases]) for st in STAGES}
        strata[group]={k:{st:measure([models[st][r["id"]] for r in cases if kind(r)==k]) for st in STAGES}
                       for k in sorted(set(map(kind,cases)))}
        changes[group]=paired(cases,models)
    weights={x:hashlib.sha256(p.read_bytes()).hexdigest() for x,p in (
        ("sft",PRESET/"results/sft_adapter/adapter_model.safetensors"),
        ("pair",HERE/"sft_pair_adapter/adapter_model.safetensors"))}
    assert weights["pair"]==train["adapter_sha256"] and weights["sft"]!=weights["pair"]
    summary=dict(groups=stats,by_action=strata,changes=changes,weights=weights,resources=resources,
                 data_sha256=split["sha256"],old_training_split="All 183 levels",training=train["batches"])
    write(HERE/"summary.json",summary)
    lines=["# 官方专家相邻状态对 SFT 实验","",
        f'使用本地 ModelScope Qwen3.5-9B，在 autodl-vision 的单张 RTX 5090 上训练并比较基座、现有 SFT 和新 SFT。三个策略在完全相同的 {len(test)} 对专家状态上按相同合法动作语法贪心解码。每个关卡复用同一条基座从该关探测轨迹归纳的规则，以固定规则文本来诊断动作策略。',"",
        "## 样本和训练","",
        f'沿官方 183 条通关轨迹保存相邻两步。固定保留原诊断面板的 36 个完整关卡，其余 147 关进入训练划分。训练包含 {split["training_levels_with_pairs"]} 关的 {split["train_counts"]["switch"]} 对换动作样本和 {split["train_counts"]["repeat"]} 对重复动作样本，以及训练划分全部 147 关的规则监督。每对的两个画面不同。训练动作样本中清除了与测试任一画面哈希相同的状态对，共清除 {split["cross_split_removed"]} 对。',"",
        "对换动作样本，在首步 A 后用 A 替换专家第二步 B，随后继续原专家后缀，确认无法在原剩余步数内照此路径通关。这验证了按原方案继续时需要换动作；中间状态仍可能存在替代路线。另有 28 个固定残局经前次穷举合法按键和适用的所有点击坐标认证，从该起点两步内任何单一重复动作均无法通关。本轮重新检查原始棋盘指纹、专家通关轨迹和重复分支。原 SFT 在全部 183 关训练过，严格残局的 56 个画面中按哈希有 "+str(split["old_seen_states_strict"])+" 个出现在它的动作训练集中。另抽取的中间状态对，其两个画面均未出现在原 SFT 动作训练集。","",
        f'新模型由基座新建 LoRA（秩 16、缩放 32），仅语言注意力投影可训练，共 {train["trainable"]:,} 个参数。每对两步留在同一更新批次，最多 8 个输出样本，混洗一遍，AdamW 学习率 0.0001，梯度范数上限 1。两步均使用目标交叉熵。已验证要换动作的第二步另加权重 0.5 的二选一损失，在专家 B 与重复 A 的首个不同 token 处提高 B 的相对 logit。重复对照只用目标交叉熵。共更新 {train["batches"]} 次，用时 {train["seconds"]/60:.1f} 分钟，峰值分配 {train["peak_mib"]/1024:.2f} GiB。训练与三模型诊断合计 {(train["seconds"]+sum(v["seconds"] for v in resources.values()))/3600:.2f} 卡时。',"",
        "## 同状态动作诊断","",
        "首步和次步分别在专家到达的两个状态上评分。次步前真实执行的是专家 A。换过动作指次步输出不同于 A；两步均对要求首步与 A、次步与 B 分别完全一致，点击精确到坐标。","",
        "| 样本 | 模型 | 对数 | 首步对 | 次步对 | 两步均对 | 专家首步后换动作 |","|---|---|---:|---:|---:|---:|---:|"]
    for group,label in GROUP.items():
        for st in STAGES:
            m=stats[group][st]
            lines.append(f'| {label} | {LABEL[st]} | {m["n"]} | {m["first"]} | {m["second"]} | {m["both"]} | {m["switched_from_expert"]} |')
    lines+=["","## 画面替换与自主执行","",
        "同一批次依次输入真实次帧、旧帧、旧帧、真实次帧。只替换棋盘文本，规则、合法动作、真实历史和反馈全部固定。仅真图正确与仅旧图正确按同一状态配对。模型也可从不变的历史和反馈取得信息。","",
        "| 样本 | 模型 | 真旧图动作不同 | 仅真图正确 | 仅旧图正确 | 从重复 A 纠正到 B | 同图复本一致 |","|---|---|---:|---:|---:|---:|---:|"]
    for group in ("panel_switch","switch"):
        for st in STAGES:
            m=stats[group][st]
            lines.append(f'| {GROUP[group]} | {LABEL[st]} | {m["image_flip"]} | {m["live_only"]} | {m["stale_only"]} | {m["corrected_repeat"]} | {m["duplicate_agreement"]}/{m["n"]} |')
    lines+=["","自主执行从同一残局首帧开始，第二步由各模型自身第一步产生的真实画面和反馈决定。引擎判胜接受等效动作和替代解。","",
           "| 残局 | 模型 | 对数 | 自主换动作 | 自主两步内通关 | 专家代走首步后真图通关 | 专家代走首步后旧图通关 |","|---|---|---:|---:|---:|---:|---:|"]
    for group in ("panel_switch","panel_repeat"):
        for st in STAGES:
            m=stats[group][st]
            lines.append(f'| {GROUP[group]} | {LABEL[st]} | {m["n"]} | {m["auto_switch"]} | {m["auto_win"]} | {m["live_win"]} | {m["stale_win"]} |')
    lines+=["","## 逐对变化",""]
    for group in GROUP:
        g=changes[group]
        lines.append(f'- {GROUP[group]}，以两步均对计，较原 SFT 新增 {len(g["gained"])} 对、失去 {len(g["lost"])} 对、保住 {len(g["retained"])} 对。')
    for group in ("panel_switch","switch"):
        pool=[p for p in models["pair"].values() if p["bucket"]==group]
        best=max(pool,key=lambda p:(p["a"]==p["first"] and p["b"]==p["live"] and p["b"]!=p["stale"],
                                     p["live"]==p["b"] and p["stale"]!=p["b"],p["live"]!=p["stale"],p["id"]))
        n=native_code
        lines.append(f'- {best["id"]}，专家连续两步为 {n(best["a"])}、{n(best["b"])}。新模型首帧输出 {n(best["first"])}，专家首步后看真图输出 {n(best["live"])}，同样历史和反馈下看旧图输出 {n(best["stale"])}。')
    lines+=["","这是单次训练和固定状态诊断。模型同时改变了训练划分、相邻状态采样和第二步目标，各项变化的单独作用尚未区分。测试范围为官方专家状态与指定残局。逐状态原始动作、输入指纹、对照分层及模型适配器指纹随结果保存。"]
    strict=stats["panel_switch"]
    middle=stats["switch"]["pair"]
    repeats=stats["repeat"]["pair"]
    win_ids=[r["id"] for r in models["pair"].values() if r["bucket"]=="panel_switch" and r["auto_win"]]
    unchanged=sum(models["pair"][i]["live"]==models["pair"][i]["stale"] for i in win_ids)
    lines[3:3]=["","## 结果摘要","",
        f'必须换动作的 28 个残局中，自主换动作由现有 SFT 的 {strict["sft"]["auto_switch"]} 对升至新 SFT 的 {strict["pair"]["auto_switch"]} 对，自主通关由 {strict["sft"]["auto_win"]} 升至 {len(win_ids)} 对。通关的状态为 {", ".join(win_ids)}；其中 {unchanged} 对把第二帧换回旧图后仍输出相同动作。',
        f'91 对中间换动作样本中，新模型在专家首步后换动作 {middle["switched_from_expert"]} 次，47 对专家应重复的中间样本中也换了 {repeats["switched_from_expert"]} 次。两组之间的区别很小。保持反馈和历史，单独替换为真实新画面，91 对中出现仅真图答对 {middle["live_only"]} 次、仅旧图答对 {middle["stale_only"]} 次。',
        '本次成对训练恢复了切换倾向，但仍缺乏根据画面判断何时切换的稳定证据。']
    (HERE/"报告.md").write_text("\n".join(lines)+"\n")
    with zipfile.ZipFile(HERE/"结果.zip","w",zipfile.ZIP_DEFLATED) as z:
        for name in ("报告.md","summary.json","split.json","training.json","test.json","train.json",
                     "prepare_pairs.py","train_pairs.py","diagnose.py","report.py","finish.py"):
            z.write(HERE/name,name)
        for st in STAGES:
            for suffix in ("predictions","resources"):
                name=f"{st}-{suffix}.json";z.write(HERE/name,name)
    write(HERE/"delivery.json",{n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ("报告.md","summary.json","结果.zip")})
    print("Verified",len(ids),"paired cases per model",flush=True)

if __name__=="__main__":
    main()

