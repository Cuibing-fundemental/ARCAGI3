# Qwen3.5-9B 末 20 步推理蒸馏

本次实验在 ARCAGI3 当前训练集上比较末段监督学习和带推理的蒸馏。训练、验证、测试分别使用 234、42、177 个关卡。实验代码在本目录，输出在被 Git 忽略的 `runs/`。本地准备数据使用 `model/work/pass-study/`，服务器使用同一清单和标签的 `/root/autodl-tmp/cby/ARCAGI3/pass-20261215/`。服务器实验目录为 `/root/autodl-tmp/cby/ARCAGI3/distill9-20261218/`。

## 数据和教师

每关从成功参考路径末端向前取最多 20 个动作。用原生环境重放前缀，在执行参考动作之前提取观察。候选来自已有动作菜单。若菜单内没有参考动作或可重放验证的等价动作，则跳过该状态。等价的判据沿用原训练标签，非末步要求下一帧摘要和状态一致，末步接受实际进入下一关的动作。非末步画面相同仍可能隐藏内部状态差异。

教师为灵算 `deepseek-v4.1-flash`，请求显式启用思考。教师看过去动作、已观察到的变化、由训练规则目标选取的历史规则、训练集其他关的相似示例和当前菜单。不会发送本关后续动作、答案、关卡 ID 或剩余步数。教师预测一个动作，程序事后用训练标签筛选。只有自然结束、推理非空、格式合法且动作匹配的样本进入额外监督。其余响应同样保留。匹配不能证明每句推理正确。

本地使用已有环境准备数据。若只复核已有数据，使用 `--stats`，不会发起 API 调用。

```bash
cd model/distill9
PY=../../benchmark/pipeline-new/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B prepare9.py
"$PY" -B teacher9.py --stats --export
"$PY" -B archive9.py
"$PY" -B quality9.py
```

首次采集或断点续跑需要本地凭据。以下命令会对尚未缓存的训练样本产生 API 用量。

```bash
source ~/.config/lingsuan/env
"$PY" -B teacher9.py --workers 6 --export
```

- `runs/suffix.json` 保存全部可训练状态。 `runs/teacher/` 保存逐条回复，包含推理、回答、结束原因和用量。
- `runs/raw/` 从启用完整归档时开始保存每次请求和响应的正文。请求体中不含密钥，鉴权头不落盘。
- `runs/api-archive/index.json` 列出试跑、正式采集、核对结果、原始记录标识与哈希。 `all-teacher.jsonl.gz` 将每条样本与请求和回复对应。早期记录的请求根据原脚本重建，原始响应缺失时 `response` 为 null，保留规范化字段 `normalized`。
- `runs/verified.json` 只包含通过核对的训练推理。 `teacher_summary.json` 记录教师配置和总量。 `quality.json` 给出按来源、切换、深度和游戏分组的筛选统计。

## 学生训练和测试

先在服务器复制本目录的 Python 文件与 `env9.sh`，在服务器重新运行 `prepare9.py`。只将本地 `verified.json`、`teacher_summary.json` 复制到远端实验目录的 `runs/`。原始回复和鉴权信息保留在本地。新实验使用独立目录，已有训练记录受协议校验保护。

两组均从原 9B 联合 SFT 验证选中的第 2 轮 LoRA 继续训练。相同样本顺序、直接动作与规则损失、优化器、学习率及选轮方式。每轮 2,303 条动作和 1,896 条规则样本，按每次最多 20 条累计梯度。末段和转向样本加权。优化器为 AdamW，峰值学习率 0.000025，余弦衰减。只更新最后 12 层的秩 16 LoRA。每轮结束跑原生验证，按自适应平均分、成功尝试数、全通数、较早轮次依次选择。

额外监督使用 Qwen 开启思考的聊天模板。输入提示不计损失，完整教师推理、结束标记、答案及消息终止符逐 token 计算全词表交叉熵。每条的推理部分共占额外权重的 70%，关闭思考及空行占 8%，动作占 20%，终止符占 2%。每条除以推理长度后加权。直接动作目标仍使用可接受动作集合。两组的差异同时包含推理文本和以推理为条件的答案监督。

```bash
source env9.sh
"$PY" -B prepare9.py
"$PY" -B evaluate9.py base
"$PY" -B evaluate9.py sft
for arm in actions cot; do
    "$PY" -B train9.py "$arm"
    "$PY" -B evaluate9.py "$arm" --splits test
done
for arm in sft actions cot; do
    "$PY" -B fixed9.py "$arm"
    "$PY" -B merge9.py "$arm"
    "$PY" -B generate9.py "$arm" --paired
done
```

自适应测试从末 1 步开始，成功后向前跳 5 步并限制在路径起点。跳跃失败就从上次成功位置逐步补测到第一次失败。每次从参考前缀开始，之后至多执行剩余步数个原生动作。记录实测成功的最大接手长度。全长不超过 5 的关按比例给分，更长的关前 5 步各 10 分，余下 50 分按剩余长度均分。均分按关卡等权计算。此搜索不保证求得全局最大成功长度。

固定窗口另起新局，验证末 1、5、10 和 20 步。 `exact_success/exact_n` 只统计路径长度足够的关，`all_success/all_n` 将短关从起点计入。两者均只统计实际通关。

原引擎使用未合并的 LoRA 和受约束的单步字母评分。vLLM 使用合并后的 BF16 权重，分别测试直接选择与学生独立生成推理。规则选择始终沿用原单字母模式。动作推理最多 512 个 token，到上限后强制关闭思考并在合法动作中选择。两种引擎受到浮点数值及实现差异影响，应在相同引擎内比较。测试期间不调用教师。

下载结果后可在本地执行 `verify9.py` 重放、`audit9.py` 校验训练日志及权重，最后用 `analyze9.py` 汇总各组。配对差值的主区间按游戏家族重采样 20,000 次，每次保持家族内所有关卡并计算按关等权的分差，取第 2.5 和 97.5 百分位。此区间没有覆盖训练随机种子和教师采样波动。

## 同轮对照与长推理补测

在验证集选择结束后，冻结两组所选轮次。由于选轮不一致，用 `matched9.py` 额外测试只训练 1 轮的规则动作对照。生成推理主对照的上限为 512 个 token，再用同一蒸馏权重追加上限 2,048 的测试。补测不参与模型选择。

```bash
source env9.sh
"$PY" -B matched9.py
"$PY" -B generate9.py cot --limit 2048 --splits test
```

同步服务器输出到本机后，在本目录执行以下核验。生成统计使用原始 token ID，无需联网或重新请求教师。

```bash
PY=../../benchmark/pipeline-new/.venv/bin/python
arms=(base sft actions matched-e1 cot sft-think0 actions-think0 cot-think0 sft-think512 actions-think512 cot-think512 cot-think2048)
"$PY" -B verify9.py "${arms[@]}"
"$PY" -B verify9.py --fixed sft actions cot
"$PY" -B analyze9.py "${arms[@]}"
"$PY" -B audit9.py
"$PY" -B decoding9.py
```
