"""Summarize paired conditional and full legal-action probabilities."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import math
import zipfile
import numpy as np

OUT=Path(__file__).resolve().parent
def read(n):return json.loads((OUT/n).read_text())
def write(n,obj):(OUT/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def checksum(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def contrast(r,mode,field):
    x=r[mode]
    return x["switch_board"][field]-x["repeat_board"][field]

def interval(keys,values):
    levels=defaultdict(list)
    for k,v in zip(keys,values,strict=True):levels[k].append(v)
    a=np.asarray([(sum(v),len(v)) for k,v in sorted(levels.items())])
    rng=np.random.default_rng(1209)
    idx=rng.integers(0,len(a),size=(5000,len(a)))
    sums=a[idx].sum(axis=1)
    return np.quantile(sums[:,0]/sums[:,1],[0.025,0.975]).tolist()

def measure(rows,mode):
    keys=[r["key"] for r in rows]
    pair=[r[mode] for r in rows]
    n=len(rows)
    diff=np.array([contrast(r,mode,"q_alternative") for r in rows])
    logdiff=np.array([contrast(r,mode,"log_odds") for r in rows])
    firstdiff=np.array([contrast(r,mode,"first_gap") for r in rows])
    out={"n":n,"levels":len(set(keys)),"mean_q_delta":float(diff.mean()),"median_q_delta":float(np.median(diff)),
         "q_delta_ci":interval(keys,diff),"direction_positive":int((logdiff>1e-9).sum()),
         "direction_negative":int((logdiff < -1e-9).sum()),"positive_gt_1pp":int((diff>.01).sum()),
         "positive_gt_5pp":int((diff>.05).sum()),"negative_lt_minus_5pp":int((diff<-.05).sum()),
         "two_correct":sum(p["repeat_board"]["log_odds"]<0<p["switch_board"]["log_odds"] for p in pair),
         "two_reversed":sum(p["switch_board"]["log_odds"]<0<p["repeat_board"]["log_odds"] for p in pair),
         "prefer_repeat_twice":sum(max(v["log_odds"] for v in p.values())<0 for p in pair),
         "prefer_alternative_twice":sum(min(v["log_odds"] for v in p.values())>0 for p in pair),
         "mean_first_gap_delta":float(firstdiff.mean()),"median_first_gap_delta":float(np.median(firstdiff)),
         "first_both_correct":sum(p["repeat_board"]["first_gap"]<0<p["switch_board"]["first_gap"] for p in pair),
         "first_positive":int((firstdiff>1e-9).sum()),"both_raw_correct_directions":sum(
          p["switch_board"]["p_alternative"]>p["repeat_board"]["p_alternative"] and
          p["repeat_board"]["p_repeat"]>p["switch_board"]["p_repeat"] for p in pair)}
    for side in ("repeat_board","switch_board"):
        out[side]={k:float(np.mean([p[side][k] for p in pair])) for k in ("p_alternative","p_repeat","q_alternative","other","log_odds")}
    return out

def main():
    rows=read("probabilities.json");run=read("run.json")
    keys={(r["split"],r["key"],r["sid"],r["rid"]) for r in rows}
    assert len(keys)==len(rows)==run["groups"]==891
    assert Counter(r["split"] for r in rows)=={"train":870,"held":21}
    for r in rows:
        for m in ("last","masked"):
            for p in r[m].values():
                assert abs(p["p_repeat"]+p["p_alternative"]+p["other"]-1)<1e-8
                assert abs(math.log(p["p_alternative"]/p["p_repeat"])-p["log_odds"])<1e-8
    held_families={r["key"].split("-")[0] for r in rows if r["split"]=="held"}
    stats={};by_mode={};interactions={}
    for split in ("train","held","train_in_held_families"):
        rs=[r for r in rows if r["split"]==split or (split=="train_in_held_families" and r["split"]=="train" and r["key"].split("-")[0] in held_families)]
        stats[split]={m:measure(rs,m) for m in ("last","masked")}
        dif=[contrast(r,"masked","q_alternative")-contrast(r,"last","q_alternative") for r in rs]
        interactions[split]=dict(mean=float(np.mean(dif)),ci=interval([r["key"] for r in rs],dif))
        by_mode[split]={}
        for a in (False,True):
            for b in (False,True):
                sub=[r for r in rs if (r["a"]>=4096)==a and (r["b"]>=4096)==b]
                if sub:by_mode[split][f"{int(a)}{int(b)}"]={m:measure(sub,m) for m in ("last","masked")}
    write("summary.json",dict(results=stats,mask_interaction=interactions,by_click_pattern=by_mode,run=run))
    S={"train":"训练","held":"留出","train_in_held_families":"训练中与留出同游戏"}
    M={"last":"保留上一步","masked":"遮掉历史"}
    lines=["# 配平 SFT 的同历史、换棋盘概率诊断","",
       "模型为上一轮配平的 Qwen3.5-9B LoRA。使用实际训练的 870 组，以及此前锁定的 21 组官方留出状态。每组取两个真实决策棋盘，分别要求重复上一步 A、换到当前组的专家替代动作 B。两个棋盘共享关卡规则、合法动作集和固定的动作历史，移除文字反馈。遮历史时使用空历史，A、B 仍只作为外部评分标签。没有向提示写入两个候选答案。",
       "","## 两个动作之间的偏好","",
       "对完整原生动作计算温度 1 的合法动作语法概率。令 q 为只在 A、B 之间重新归一化后 B 的概率。每组各自计算换图效应，即应换棋盘的 q 减去应重复棋盘的 q，再在组间平均。两边均偏对要求前一棋盘偏向 A、后一棋盘偏向 B，两处均严格超过对手。","",
       "| 数据 | 历史 | 组数 | 应重复图 q | 应换图 q | 平均差（百分点） | 中位差（百分点） | 方向正确 | 两边均偏对 |",
       "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split in S:
        for mode,m in stats[split].items():
            lines.append(f'| {S[split]} | {M[mode]} | {m["n"]} | {100*m["repeat_board"]["q_alternative"]:.2f}% | {100*m["switch_board"]["q_alternative"]:.2f}% | {100*m["mean_q_delta"]:+.2f} | {100*m["median_q_delta"]:+.2f} | {m["direction_positive"]} | {m["two_correct"]} |')
    lines+=["","## 原动作空间的概率","",
       "分母包含该棋盘的所有合法按键和点击坐标。下表为逐组动作概率的算术平均，两个指定动作之外的概率属于其他合法动作。","",
       "| 数据 | 历史 | 应重复图 P(A) | 应重复图 P(B) | 应换图 P(A) | 应换图 P(B) | A 降且 B 升的组数 |","|---|---|---:|---:|---:|---:|---:|"]
    for split in ("train","held"):
        for mode,m in stats[split].items():
            values=[f'{m[side][k]*100:.2f}%' for side in ("repeat_board","switch_board") for k in ("p_repeat","p_alternative")]
            lines.append("| "+" | ".join([S[split],M[mode],*values,str(m["both_raw_correct_directions"])] )+" |")
    lines+=["","## 方向、幅度与历史遮挡","",
       "| 数据 | 历史 | 关卡数 | 平均差的关卡聚类区间（百分点） | 正移超过 5 个百分点 | 负移超过 5 个百分点 | 两图都偏重复 | 两图都偏替代 |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for split in ("train","held"):
        for mode,m in stats[split].items():
            lo,hi=m["q_delta_ci"]
            lines.append(f'| {S[split]} | {M[mode]} | {m["levels"]} | [{lo*100:+.2f}, {hi*100:+.2f}] | {m["positive_gt_5pp"]} | {m["negative_lt_minus_5pp"]} | {m["prefer_repeat_twice"]} | {m["prefer_alternative_twice"]} |')
    lines+=["","区间以关卡为单位有放回重采样 5,000 次，保留同关配对组的相关性。留出组数量有限。这是冻结权重上的行为诊断。",""]
    for split in ("train","held"):
        i=interactions[split];lo,hi=i["ci"]
        lines.append(f'- {S[split]}遮掉历史后，相比保留上一步，平均换图效应改变 {100*i["mean"]:+.2f} 个百分点，配对区间 [{lo*100:+.2f}, {hi*100:+.2f}]。')
    lines+=["","## 对照训练时优化的量","",
       "上一轮附加损失作用在 A、B 第一个不同 token 的相对 logit。下表另算这一分歧点，检查是否只在训练目标附近读到了画面信号。全动作还会计入具体坐标等后续分支。","",
       "| 数据 | 历史 | 分歧点平均 logit 差的换图变化 | 正向组数 | 分歧点两边均对 | 完整动作两边均对 |","|---|---|---:|---:|---:|---:|"]
    for split in ("train","held"):
        for mode,m in stats[split].items():
            lines.append(f'| {S[split]} | {M[mode]} | {m["mean_first_gap_delta"]:+.3f} | {m["first_positive"]} | {m["first_both_correct"]} | {m["two_correct"]} |')
    errors=run["implementation_checks"]
    err=max(v for r in errors for v in r["full_reference_log_errors"])
    e2=max(r["gap_error"] for r in errors)
    lines+=["","## 复核与文件","",
        f'使用单张 {run["device"]}，仅前向推理，用时 {run["seconds"]/60:.1f} 分钟，峰值分配显存 {run["peak_mib"]/1024:.2f} GiB。适配器在运行前后 SHA-256 相同，并与上一轮训练记录相符。四类按键与点击组合各取一例，与原策略的逐 token 合法动作评分复算，最大绝对对数概率差 {err:.4f}；与训练代码对应的首分歧 logit 差最大偏差 {e2:.4f}。','',
        'probabilities.json 保存每一组在两种历史、两个棋盘下 A、B 的完整概率、其余动作概率、二选一归一化值和首分歧 logit。summary.json 保存分层统计，run.json 记录模型与输入指纹。']
    train=stats["train"]["last"];held=stats["held"]["last"]
    lines[3:3]=["","保留上一步动作时，训练组能检测到微弱的平均棋盘效应，但只有 "
        +str(train["two_correct"])+"/870 组的两个棋盘都偏向各自正确的动作。留出组是 "
        +str(held["two_correct"])+"/21。仅在训练时优化的首个分歧 token 上评分，训练组也只有 "
        +str(train["first_both_correct"])+"/870 组两边都正确。遮掉动作历史后，训练组两边均偏对 "
        +str(stats["train"]["masked"]["two_correct"])+"/870。当前瓶颈已出现在训练组；留出结果尚不足以单独估计额外的泛化损失。"]
    (OUT/"报告.md").write_text("\n".join(lines)+"\n")
    with zipfile.ZipFile(OUT/"结果.zip","w",zipfile.ZIP_DEFLATED) as z:
        for f in ("报告.md","probabilities.json","summary.json","run.json","measure.py","report.py"):
            z.write(OUT/f,f)
    write("delivery.json",{n:checksum(OUT/n) for n in ("报告.md","probabilities.json","summary.json","结果.zip")})
    print("Verified and packaged 891 groups",flush=True)

if __name__=="__main__":main()

