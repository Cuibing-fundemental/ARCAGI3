"""Verify panel, model fingerprints and equal training schedule; collect experiment artifacts."""
from pathlib import Path
import json
import zipfile
import hashlib
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/name).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    panel=read("panel.json");runs={a:read(a+"-result.json") for a in ("A","B")}
    initial=read("../training.json")["adapter_sha"]
    for a,r in runs.items():
        assert r["source_sha"]==initial and r["panel_sha"]==sha(D/"panel.json")
        assert r["output_sha"]==sha(D/(a+"-adapter")/"adapter_model.safetensors")
        for s in panel:
            m=r["final"][s]["metrics"];raw=r["final"][s]["raw"]
            assert m["groups"]==len(raw)==len(panel[s])
            assert m["pair_both"]==sum(x["qB"]<.5<y["qB"] for x,y in raw)
    aa,bb=runs["A"],runs["B"];steps=min(len(aa["steps"]),len(bb["steps"]))
    assert [s["ids"] for s in aa["steps"][:steps]]==[s["ids"] for s in bb["steps"][:steps]]
    metrics={a:{s:r["final"][s]["metrics"] for s in panel} for a,r in runs.items()}
    lines=["# 32 组按键决策的小样本 SFT 对照","",
        "两版采用同一配平 SFT 检查点、相同种子与样本顺序。每个样本给出原有规则、当前棋盘、相同的上一步动作和合法动作。A 使用已有完整字符棋盘。B 额外给出本局真实上一帧到当前帧的变化区域、颜色转移和局部坐标，没有使用另一条样本的棋盘、专家下一步或未来画面。","",
        "## 结果","",
        "| 版本 | 组别 | 组数 | 两个状态均选对（二选一） | 全合法动作两边均第一 | 全合法动作正确状态数 | 两图替代动作概率的平均差（百分点） |",
        "|---|---|---:|---:|---:|---:|---:|"]
    names={"train":"训练","validation":"本轮整关留出，起始权重见过这些关","unseen":"起始权重和本轮均未训练的关卡"}
    for a,r in runs.items():
        m=r["curve"][0]
        lines.append(f'| {a} 更新前 | 训练 | 32 | {m["pair_both"]} | {m["free_both"]} | {m["free_states"]}/64 | {100*m["mean_delta"]:+.2f} |')
        for s,m in metrics[a].items():
            lines.append(f'| {a} 更新后 | {names[s]} | {m["groups"]} | {m["pair_both"]} | {m["free_both"]} | {m["free_states"]}/{2*m["groups"]} | {100*m["mean_delta"]:+.2f} |')
    lines+=["","## 样本与指标","",
        "选择 G50T 与 LS20 的走廊移动决策。对两条候选方向，用当前棋盘独立定位唯一的角色图案，读取两个方向下一格的颜色；其中一侧是可通行地板，另一侧是墙。两个候选在本组另一张图上角色互换。再分别用引擎重放正确方向和错误方向，验证前者按该方向移动、后者在有效游戏区域未移动。每组均保存角色坐标、移动步距和目标颜色。该核验说明两个候选可由当前画面区分；全部合法动作可能有其他可走方向。没有人工标注。","",
        f'固定 32 组、64 个状态，来自 {len(set(v["key"] for v in panel["train"]))} 个关卡。从上一轮训练范围内额外留出 {len(panel["validation"])} 组（整关不参与本轮更新）。真正未参与两轮 SFT 的例子有 {len(panel["unseen"])} 组；此处的“两轮”指配平版与以其为起点的这次实验。后者排除了原 174 对诊断的已用棋盘。验证规模不足以估计广泛关卡的通关率。',"",
        "二选一要求两个状态分别严格偏好各自的专家动作。自由选择直接在每个状态的全部合法动作中排名。入选关卡仅支持按键，实际分词和动作语法经逐项断言：所有合法动作共用一个分歧点，后缀在语法下确定。因此该处分数给出的排序和概率与完整合法动作分布完全一致。","",
        "## 训练与检查","",
        "从相同的 BF16 Qwen3.5-9B 与可训练 LoRA（秩 16）开始，AdamW 学习率 0.0001，梯度范数上限 1，权重衰减 0。每次更新 4 组、8 个状态，只计算两个完整候选动作的条件负对数似然。规则保留在输入里，不计算规则文本损失。每 10 步在全部 32 组复算两种指标，首次达到 30/32 组两边均对就停止该版，否则到 160 步。新验证集仅在各臂结束时使用。",""]
    for a,r in runs.items():
        lines.append(f'- {a} 更新 {len(r["steps"])} 次，用时 {r["seconds"]/60:.1f} 分钟，峰值显存 {r["peak_mib"]/1024:.2f} GiB。')
    single={}
    for name in ("single-A","single-B"):
        if (D/(name+"-result.json")).exists():
            r=read(name+"-result.json");single[name]=r["curve"]
            msg=", ".join(f'{x["step"]} 步损失 {x["mean_pair_nll"]:.4f}' for x in r["curve"])
            lines.append(f'- {name} 从同一父检查点对固定的一组做梯度核验：{msg}。')
    summary=dict(metrics=metrics,source_sha=initial,steps={a:len(r["steps"]) for a,r in runs.items()},single=single)
    (D/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (D/"报告.md").write_text("\n".join(lines)+"\n")
    with zipfile.ZipFile(D/"结果.zip","w",zipfile.ZIP_DEFLATED) as z:
        for name in ["报告.md","summary.json","panel.json","inspect_pairs.py","visible.py","prepare.py","fit.py","run.py","report.py"]+list(f.name for f in D.glob("*-result.json")):
            z.write(D/name,name)
    (D/"delivery.json").write_text(json.dumps({x:sha(D/x) for x in ("报告.md","summary.json","结果.zip")},ensure_ascii=False))
    print("Verified models and evaluations",flush=True)
if __name__=="__main__":main()

