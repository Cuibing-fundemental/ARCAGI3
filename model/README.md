# 4B 模型训练与评测

主流程使用 Qwen3.5-4B 文本解码器和 PEFT LoRA。Agent 将已观察的游戏帧和动作转为文本特征，先选择规则，再选择合法动作。公开适配器及下载命令见[项目首页](../README.md)。本机可以在 CPU 上生成样本、重放和运行基线。

## 入口与依赖

从仓库根目录执行。`run.py` 将 `train/`、`eval/`、`../benchmark/samples/` 和 `../agent/handoff/` 的源码复制到 `model/work/pass-study/`。旧实验会按同目录模块名导入并校验源码摘要，因此启动时统一整理运行目录。修改源码请编辑原目录。运行目录的脚本会在下次启动时刷新，样本、日志和权重会保留。并行实验请使用独立工作区。

| 操作 | 命令或文件 |
| --- | --- |
| 打包、重放、生成规则和动作候选 | `python model/run.py prepare` |
| 额外生成分支标签并执行完整性测试 | `python model/run.py samples` |
| 接手指标和步长搜索单元测试 | `python model/run.py test` |
| 旧版规则归纳、二选一探针 | `python model/run.py --suite rule-sft replay.py`、`python model/run.py --suite rule-evaluation build.py` |
| 原始联合 SFT、早期 RL | `train/supervised.py`、`train/reinforce.py` |
| 定向 SFT 与增量 RL | `train/reach4_train.py`、`train/reach4_learning.py` |
| 接手评测与核验 | `eval/reach4_jump.py`、`eval/reach4_eval.py`、`eval/reach4_verify.py` |
| 其他历史实验 | `train/legacy/`、`train/rules/`、`eval/rules/`、`eval/probes/` |

数据准备使用[首页](../README.md)的 Python 环境。GPU 实验原环境为 Python 3.12、PyTorch 2.11.0+cu130、Transformers 5.9.0、PEFT 0.19.1、Accelerate 1.16.0 和 NumPy，使用单张 RTX 5090、BF16。下面的 GPU 命令假定已在 AutoDL 将本版源码和数据放在一个独立的项目目录中。旧版实验目录保持原样。

## 原始实验的权重与校验记录

两个目录可分别上传。每份均包含 `adapter_config.json`、`adapter_model.safetensors`、中文说明与 `SHA256SUMS`。配置中的基座标识为 `Qwen/Qwen3.5-4B`，运行时通过本地基座目录加载。每次仅加载一个适配器。

| 目录 | 评测参数 | 原实验的验证选择 | 权重 SHA-256 |
| --- | --- | --- | --- |
| `/root/autodl-tmp/cby/ARCAGI3/modelscope/Qwen3.5-4B/sft` | `tuned` | 定向监督微调第 1 轮 | `674b6067408419bfe98c35bbbb0c849fcb5b9e8c17bfab70f1d10deb89ea0c10` |
| `/root/autodl-tmp/cby/ARCAGI3/modelscope/Qwen3.5-4B/rl` | `rl` | 从上一行继续训练，验证选中 through-2 | `ca2cd7b3a4594d597547b779873f5a9d6cbd27d291c3079f9d662bf31dd1aeff` |

两个权重分别来自 `pass-20261215/runs/reach4/training/{tuned,rl}/final/`，每套有 10,469,376 个参数。历史脚本里的 `sft` 指更早的联合微调基线，因此评测发布目录 `sft/` 时使用参数 `tuned`。

## 直接评测现有 4B 权重

以下示例在 AutoDL 的新代码根目录执行，要求 `benchmark/data/` 已就位。先使用该机已有环境。若换机器，设定对应的 Python 解释器，并将两个环境变量指向本机已有的模型目录。`ARC_MODELS` 下应有 `Qwen3.5-4B/config.json` 和完整基座分片，`ARC_ADAPTERS` 下面直接放 `sft/` 和 `rl/`。

```bash
PROJECT="$PWD"
REMOTE=/root/autodl-tmp/cby/ARCAGI3
source "$REMOTE/train_env.sh"
cd "$PROJECT"
export ARC_MODELS="$REMOTE/models/modelscope"
export ARC_ADAPTERS="$REMOTE/modelscope/Qwen3.5-4B"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 REACH4_GRAPHS=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
(cd "$ARC_ADAPTERS/sft" && sha256sum --check SHA256SUMS)
(cd "$ARC_ADAPTERS/rl" && sha256sum --check SHA256SUMS)
"$PY" -B model/run.py prepare
"$PY" -B model/run.py reach4_jump.py tuned rl --split dev
"$PY" -B model/run.py reach4_jump.py base tuned rl --split test
```

步长搜索从末 1 步开始，成功后每次向前跳 5 步，失败时从上个成功位置逐步补测，首次连续递增失败后停止。输出在 `model/work/pass-study/runs/reach4/jump/<策略>/<划分>/`，包括 `summary.json`、`protocol.json` 和 `rollouts.json.gz`。若要逐档穷举全部合法起点，执行 `"$PY" -B model/run.py reach4_eval.py --stages tuned rl`。两种方法的得分可能不同。

## 从基座重训

沿用上节的 GPU 和基座设置，使用全新工作区。先解除发布权重路径，避免误读现有权重。

```bash
unset ARC_ADAPTERS
"$PY" -B model/run.py samples
"$PY" -B model/run.py supervised.py --size 4B --precision bf16 --batch 4 --inference 16 --out runs/main4
"$PY" -B model/run.py reach4_train.py tuned
"$PY" -B model/run.py reach4_train.py rl
"$PY" -B model/run.py reach4_jump.py tuned rl --split test
```

联合微调按 `runs/main4/selection.json` 选择轮次，原实验选中第 3 轮。定向 SFT 和增量 RL 各自选出的适配器在 `model/work/pass-study/runs/reach4/training/{tuned,rl}/final/`。原生环境 RL 每组采样 6 条轨迹，在末 1 至 10 步范围逐档训练。训练集提供奖励，验证集选择权重，测试集只用于评测。

如果严格复核原实验的联合 SFT 起点，可以设置 `ARC_PIN_ORIGINAL=1` 校验原第 3 轮权重摘要。重新训练可能受硬件和数值差异影响。若已有协议文件和本次源码、数据或权重不一致，请使用新的工作区保留旧记录。
