"""Audit the panel and summarize board substitutions and training coverage."""
from collections import defaultdict
import random
import zipfile
import math
from balanced_data import ROOT, OLD, PRESET, read, write, digest, native_code

STAGES=("sft","pair","balanced")
NAMES={"sft":"原始 SFT","pair":"上一轮成对 SFT","balanced":"本轮配平 SFT"}
SECTIONS={"all":"全部","switch_all":"全部换动作","repeat_all":"全部重复","panel_switch":"严格换动作残局",
          "switch":"中间换动作","panel_repeat":"末段重复","repeat":"中间重复"}

def summarize(rows):
    live=[v["live"]==v["b"] for v in rows]
    old=[v["stale"]==v["b"] for v in rows]
    return dict(n=len(rows),live=sum(live),old=sum(old),first=sum(v["first"]==v["a"] for v in rows),
        both_steps=sum(v["first"]==v["a"] and ok for v,ok in zip(rows,live)),
        live_only=sum(a and not b for a,b in zip(live,old)),old_only=sum(b and not a for a,b in zip(live,old)),
        net=sum(live)-sum(old),flip=sum(v["live"]!=v["stale"] for v in rows),
        switch=sum(v["live"]!=v["a"] for v in rows),auto_switch=sum(v.get("auto_second") is not None and v["auto_second"]!=v["first"] for v in rows),
        auto_win=sum(bool(v.get("auto_win")) for v in rows),with_expert_win=sum(bool(v.get("live_win")) for v in rows))

def cluster_interval(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["key"]].append(int(r["live"]==r["b"])-int(r["stale"]==r["b"]))
    ids=[(sum(v),len(v)) for _,v in sorted(groups.items())]
    randomizer=random.Random(1209)
    deltas=[]
    for _ in range(10000):
        sample=randomizer.choices(ids,k=len(ids))
        deltas.append(100*sum(x for x,n in sample)/sum(n for x,n in sample))
    deltas.sort()
    return [deltas[249],deltas[9749]]

def main():
    info=read(ROOT/"data-info.json")
    lock=read(ROOT/"panel-lock.json")
    test=read(OLD/"test.json")
    training=read(ROOT/"training.json")
    assert digest(OLD/"test.json")==lock["test_sha"]==info["test_sha"]
    assert digest(ROOT/"matched.json")==info["data_sha"]
    keys=[r["id"] for r in test]
    assert len(set(keys))==len(keys)==174
    pred={st:read(ROOT/(st+"-predictions.json")) for st in STAGES}
    for st in STAGES:
        assert set(pred[st])==set(keys)
        for r in test:
            p=pred[st][r["id"]]
            assert p["input_hash"]==pred["sft"][r["id"]]["input_hash"]
            assert (p["a"],p["b"],p["bucket"])==(r["a"],r["b"],r["bucket"])
            assert p["duplicate_ok"]
    prior_agreement={}
    for st in ("sft","pair"):
        ref=OLD/(st+"-predictions.json")
        assert digest(ref)==info["reference_predictions"][st]
        archived=read(ref)
        assert all(archived[i]["input_hash"]==pred[st][i]["input_hash"] for i in keys)
        prior_agreement[st]=sum(archived[i]==pred[st][i] for i in keys)
    subsets={"all":keys,"switch_all":[r["id"] for r in test if r["a"]!=r["b"]],
             "repeat_all":[r["id"] for r in test if r["a"]==r["b"]]}
    for section in ("panel_switch","switch","panel_repeat","repeat"):
        subsets[section]=[r["id"] for r in test if r["bucket"]==section]
    stats={section:{st:summarize([pred[st][i] for i in ids]) for st in STAGES} for section,ids in subsets.items()}
    intervals={st:cluster_interval(list(pred[st].values())) for st in STAGES}
    subset={}
    for st in STAGES:
        prs=[(pred[st][i],pred[st][j]) for i,j in lock["subset"]]
        subset[st]={side:sum(s[side]==s["b"] and r[side]==r["b"] for s,r in prs) for side in ("live","stale")}
        subset[st]["n"]=len(prs)
    resource={st:read(ROOT/(st+"-resources.json")) for st in STAGES}
    assert training["adapter_sha"]==digest(ROOT/"sft_balanced_adapter/adapter_model.safetensors")
    weights={st:digest(p/"adapter_model.safetensors") for st,p in
             (("sft",PRESET/"results/sft_adapter"),("pair",OLD/"sft_pair_adapter"),("balanced",ROOT/"sft_balanced_adapter"))}
    assert len(set(weights.values()))==3 and weights["sft"]==read(OLD/"summary.json")["weights"]["sft"]
    assert weights["pair"]==read(OLD/"summary.json")["weights"]["pair"]
    write(ROOT/"summary.json",dict(sections=stats,net_cluster_bootstrap_pp=intervals,matched_test=subset,
          old_predictions_reproduced=prior_agreement,weights=weights,resources=resource,test_sha=info["test_sha"]))
    per={i:{st:pred[st][i] for st in STAGES} for i in keys}
    write(ROOT/"逐状态.json",per)
    n=stats["all"]["balanced"]
    lo,hi=intervals["balanced"]
    pct=lambda x,total:f"{100*x/total:.1f}%"
    net=lambda m:f"{100*m['net']/m['n']:+.1f}"
    lines=["# 配平专家动作后的三版 SFT 画面对照","",
           f'本轮模型在固定的 174 对状态上看真图选对 {n["live"]} 次（{pct(n["live"],174)}），看旧图选对 {n["old"]} 次（{pct(n["old"],174)}）。配对后只在真图答对 {n["live_only"]} 次、只在旧图答对 {n["old_only"]} 次，净差 {net(n)} 个百分点。按关卡成组重采样的 95% 区间为 [{lo:+.1f}, {hi:+.1f}] 个百分点。',"",
           "## 主要结果","",
           "| 模型 | 真图对 / 174 | 旧图对 / 174 | 仅真图对 | 仅旧图对 | 净差（百分点） | 真旧图输出不同 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for st in STAGES:
        m=stats["all"][st]
        lines.append(f'| {NAMES[st]} | {m["live"]} | {m["old"]} | {m["live_only"]} | {m["old_only"]} | {net(m)} | {m["flip"]} |')
    lines+=["","评分要求下一步与专家动作完全一致，点击精确到坐标。三版共享规则、动作历史、反馈和合法动作。每个状态将真、旧、旧、真四个棋盘放进同一推理批次，旧图使用上一步棋盘，其余输入完全一致。全部 522 个模型状态记录的同图复本均一致。真旧图净差是同一个模型内部的配对差，本表的关卡重采样区间只描述这份固定面板的波动。","",
            "## 分开看换动作与重复动作","",
            "| 状态类型 | 对数 | 模型 | 真图对 | 旧图对 | 仅真图 / 仅旧图对 | 真图下实际换动作 |",
            "|---|---:|---|---:|---:|---:|---:|"]
    for section in ("switch_all","repeat_all","panel_switch","switch","panel_repeat","repeat"):
        for st in STAGES:
            m=stats[section][st]
            lines.append(f'| {SECTIONS[section]} | {m["n"]} | {NAMES[st]} | {m["live"]} | {m["old"]} | {m["live_only"]} / {m["old_only"]} | {m["switch"]} |')
    lines+=["","原 174 对的换动作与重复动作构成为 119 比 55。按两类各占 50% 另算宏平均，以降低测试集构成对总分的影响。","",
            "| 模型 | 真图宏平均 | 旧图宏平均 | 净差（百分点） | 两步必须换动作的 28 个残局自主通关 |",
            "|---|---:|---:|---:|---:|"]
    for st in STAGES:
        g=[stats[k][st] for k in ("switch_all","repeat_all")]
        true,stale=[sum(m[k]/m["n"] for m in g)*50 for k in ("live","old")]
        lines.append(f'| {NAMES[st]} | {true:.1f}% | {stale:.1f}% | {true-stale:+.1f} | {stats["panel_switch"][st]["auto_win"]}/28 |')
    lines+=["","## 上一步动作相同的诊断子集","",
        f'在读取模型结果前，从固定面板内找出 {len(lock["subset"])} 个不重复的配对组。组内同关、同一上步动作（含点击坐标）、同合法动作集，一侧专家要求换，另一侧要求重复，且第二帧不同。下表要求两个状态的下一步都精确命中。','',
        '| 模型 | 两边真图均选对 | 两边旧图均选对 |','|---|---:|---:|']
    for st,m in subset.items():lines.append(f'| {NAMES[st]} | {m["live"]}/{m["n"]} | {m["stale"]}/{m["n"]} |')
    lines+=["","## 训练与复核","",
        f'沿用上一轮按整关的划分，147 关训练、36 关固定诊断。共 {info["groups"]} 个不同棋盘配对组，来自 {info["matched_levels"]} 个关卡、{info["matched_families"]} 个游戏。每组正好一个换动作目标和一个重复目标。点击的行列也必须一致。逐关挑选时优先匹配更长的相同近期动作历史，再优先原轨迹中相近的时刻。没有合格配对的关卡只参加规则监督。动作样本排除了与诊断集前后帧哈希相同的棋盘。上步动作到另一种动作的分布见 data-info.json。',"",
        "两侧来自同关的通关示范。分别把当前专家动作替换成另一侧动作，再走原专家后缀，必须无法按原剩余预算通关才入选。这检验给定路径对动作的要求。另有其他解的可能。","",
        "从同一 ModelScope Qwen3.5-9B 基座新建 LoRA。正常输入上做下一动作交叉熵训练。附加训练时保留同一份规则、同一合法动作和同一上步动作，去掉更早的历史与文字反馈，组内仅棋盘不同。在候选动作首个分歧 token 处，对两侧对称地区分正确与替代动作，并要求两侧的相对偏好随棋盘改变。147 条原规则监督继续混合训练。训练同时改变了数据分布和附加损失，两者的单独作用未做消融。","",
        f'LoRA 秩 16、缩放 32。AdamW 学习率 0.0001、权重衰减 0、梯度裁剪 1，固定种子单遍，共 {len(training["updates"])} 次更新。单张 5090 训练 {training["seconds"]/60:.1f} 分钟，训练峰值分配 {training["peak_mib"]/1024:.2f} GiB。加三版诊断共 {(training["seconds"]+sum(r["seconds"] for r in resource.values()))/3600:.2f} 卡时。两版既有模型均重新推理，与上轮全字段完全一致的记录数分别为 {prior_agreement["sft"]}/174 和 {prior_agreement["pair"]}/174。',"",
        "## 单个状态的画面替换记录",""]
    for label,testfn in (("仅真图正确",lambda r:r["live"]==r["b"]!=r["stale"]),("仅旧图正确",lambda r:r["stale"]==r["b"]!=r["live"])):
        found=[r for r in pred["balanced"].values() if testfn(r)]
        if found:
            r=sorted(found,key=lambda r:r["id"])[0]
            lines.append(f'- {label}，{r["id"]}。上步 {native_code(r["a"])}，专家下一步 {native_code(r["b"])}；本轮真图输出 {native_code(r["live"])}，旧图输出 {native_code(r["stale"])}。')
        else:lines.append(f'- {label}，本轮没有命中该类别的状态。')
    g=stats["switch_all"]["balanced"];r=stats["repeat_all"]["balanced"]
    behavior=sum(pred["balanced"][s]["live"]==pred["balanced"][s]["a"] and
                 pred["balanced"][t]["live"]==pred["balanced"][t]["a"] for s,t in lock["subset"])
    lines[3:3]=["",f'本轮在应重复的状态中答对 {r["live"]}/{r["n"]}，在应切换的状态中答对 {g["live"]}/{g["n"]}。固定面板的 21 组同上步动作对照中，{behavior} 组在两个棋盘上都重复了上一步。']
    if n["live_only"]+n["old_only"]==0:
        lines.insert(5,"逐状态的正确与错误完全重合，上述区间因此退化为零；这份面板无法给出其他关卡上真实效应的上界。")
    for s,t in lock["subset"]:
        a,b=pred["balanced"][s],pred["balanced"][t]
        if a["live"]==a["a"]==b["live"] and a["a"]<6 and a["b"]<6:
            lines.extend(["",f'- 同上一步的实例：{t} 与 {s} 的上一步都是 {native_code(a["a"])}，前一状态专家要求重复，后一状态要求改为 {native_code(a["b"])}。新模型在两个真实棋盘上都输出 {native_code(a["a"])}。'])
            break
    (ROOT/"报告.md").write_text("\n".join(lines)+"\n")
    files=["报告.md","逐状态.json","summary.json","training.json","data-info.json","matched.json","panel-lock.json",
           "balanced_data.py","train_balanced.py","evaluate.py","run_checks.py","summarize.py"]
    with zipfile.ZipFile(ROOT/"结果.zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(ROOT/p,p)
        z.write(OLD/"test.json","test.json")
        for st in STAGES:
            for suffix in ("predictions","resources"):
                name=st+"-"+suffix+".json";z.write(ROOT/name,name)
    write(ROOT/"delivery.json",{name:digest(ROOT/name) for name in ("报告.md","逐状态.json","summary.json","结果.zip")})
    print("Verified three models on 174 pairs",flush=True)

if __name__=="__main__":main()

