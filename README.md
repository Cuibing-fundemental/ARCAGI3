# ARCAGI3

本项目用 ARC-AGI-3 官方游戏和自建关卡研究规则归纳、动作选择与中途接手。主实验给 Agent 展示一段参考轨迹，再让它在剩余步数内独立通关。模型根据已观察的动作和画面特征选择规则与动作。

## 从 GitHub 直接运行

打开 [ARCAGI3 CPU baseline](https://github.com/Cuibing-fundemental/ARCAGI3/actions/workflows/baseline.yml)，选择 **Run workflow**，在 `main` 分支运行。任务会从魔搭下载游戏、校验文件、重放样本、执行单元测试，并在 42 个验证关上运行重复上一步动作的基线。完成后在该次运行的 **Artifacts** 中下载 `repeat-dev`，查看 `summary.json`、`protocol.json` 和 `rollouts.json.gz`。

手动触发需要仓库写入权限。其他读者可以先 Fork，在自己的仓库启用 Actions 后运行，或使用下方本地命令。CPU 基线无需 GPU、模型权重或魔搭令牌。

## ModelScope 下载

| 资源 | 内容 | 默认保存位置 |
| --- | --- | --- |
| [ARCAGI3 数据集](https://modelscope.cn/datasets/AstronomerCuibing/ARCAGI3) | 官方游戏、自建关卡、运行环境与参考轨迹 | `benchmark/data/` |
| [ARCAGI3-SFT-LoRA](https://modelscope.cn/models/AstronomerCuibing/ARCAGI3-Qwen3.5-4B-SFT-LoRA) | 定向监督微调，评测参数为 `tuned` | `adapters/sft/` |
| [ARCAGI3-RL-LoRA](https://modelscope.cn/models/AstronomerCuibing/ARCAGI3-Qwen3.5-4B-RL-LoRA) | 在 SFT 基础上继续强化学习，评测参数为 `rl` | `adapters/rl/` |
| [Qwen3.5-4B 基座](https://modelscope.cn/models/Qwen/Qwen3.5-4B) | 两个适配器共用的文本解码器 | `models/Qwen3.5-4B/` |

## 在 Linux 或 WSL 运行 CPU 基线

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Git 后执行以下命令。首次运行会自动准备 Python 3.12、脚本依赖和公开数据。数据集包含会执行的游戏源码，启动脚本先核对发布清单，再逐文件校验。

```bash
git clone https://github.com/Cuibing-fundemental/ARCAGI3.git
cd ARCAGI3
uv run start.py
```

结果保存在 `model/work/pass-study/runs/reach4/jump/repeat/dev/summary.json`。只准备数据时运行 `uv run start.py prepare`。已有相同版本的数据可直接复用，手动下载时请让 `official/`、`custom/`、`runtime/`、`annotations/` 与 `SHA256SUMS` 直接位于 `benchmark/data/` 下。

## 在 GPU 上评测两个 LoRA

在支持 BF16 的单张 NVIDIA GPU 上，从仓库根目录执行。若已跑过 CPU 基线，可以省略第一行。第二行下载约 9.3 GB 的基座权重和两份各约 42 MB 的适配器，并核对适配器配置与权重摘要。

```bash
uv run start.py prepare
uv run start.py models
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.11.0 --torch-backend=auto
uv pip install --python .venv/bin/python transformers==5.9.0 peft==0.19.1 accelerate==1.16.0 numpy pydantic
export ARC_MODELS="$PWD/models" ARC_ADAPTERS="$PWD/adapters"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -B model/run.py reach4_jump.py tuned rl --split dev
```

单独评测时仅保留 `tuned` 或 `rl`。两份 LoRA 各自加载到同一个原始基座上，RL 已经包含 SFT 更新，无需叠加。将最后一行的 `tuned rl --split dev` 换成 `base tuned rl --split test` 可在 177 个测试关上比较基座和两个适配器。结果位于 `model/work/pass-study/runs/reach4/jump/<策略>/<划分>/`。完整训练和评测协议见[模型说明](model/README.md)。

## 项目结构

| 目录 | 主要入口 | 用途 |
| --- | --- | --- |
| [benchmark](benchmark/README.md) | `check.py`、`build.py`、`samples/` | 游戏登记、关卡生成、求解、原生重放和训练样本制作 |
| [agent](agent/README.md) | `handoff/`、`rules/`、`Kaggle-Starter/` | 接手策略、规则辅助、搜索、离线试玩和其他框架 |
| [model](model/README.md) | `run.py`、`train/`、`eval/` | 联合监督微调、定向监督微调、强化学习及评测 |

## 分步运行与开发

数据准备好后，可以使用完整开发环境逐步运行。以下命令均从仓库根目录执行。

```bash
uv sync --project benchmark/pipeline-new --frozen
PY=benchmark/pipeline-new/.venv/bin/python
"$PY" -B benchmark/check.py
"$PY" -B model/run.py prepare
"$PY" -B model/run.py test
"$PY" -B model/run.py reach4_jump.py repeat --split dev
```

最后一条运行优先重复上一步动作的基线。结果在 `model/work/pass-study/runs/reach4/jump/repeat/dev/summary.json`。若要操作游戏，见 [离线试玩](agent/README.md)。要生成训练标签，将 `prepare` 换成 `samples`。GPU 训练及加载已发布权重的命令见 [模型说明](model/README.md)。

## 代码、数据与权重的边界

- `benchmark/data/` 是完整数据集的上传单元。25 个官方版本、74 个自建版本均保留。主实验选用其中 183 个官方关和 270 个自建关，分为 234 个训练关、42 个验证关及 177 个测试关。
- GitHub 仓库只提供代码与说明，数据和适配器通过上方 ModelScope 链接分发。
- [根目录忽略规则](.gitignore) 排除数据、模型文件、虚拟环境、运行输出和历史归档。`model/train/`、`model/eval/` 保持可跟踪。
