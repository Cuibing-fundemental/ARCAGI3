# ARCAGI3

本项目用 ARC-AGI-3 官方游戏和自建关卡研究规则归纳、动作选择与中途接手。主实验给 Agent 展示一段参考轨迹，再让它在剩余步数内独立通关。模型根据已观察的动作和画面特征选择规则与动作。

| 目录 | 主要入口 | 用途 |
| --- | --- | --- |
| [benchmark](benchmark/README.md) | `check.py`、`build.py`、`samples/` | 游戏登记、关卡生成、求解、原生重放和训练样本制作 |
| [agent](agent/README.md) | `handoff/`、`rules/`、`Kaggle-Starter/` | 接手策略、规则辅助、搜索、离线试玩和其他框架 |
| [model](model/README.md) | `run.py`、`train/`、`eval/` | 联合监督微调、定向监督微调、强化学习及评测 |

## 在 Linux 或 WSL 启动

使用 Python 3.12 和 uv。以下命令均从仓库根目录执行。当前工作区已经备好游戏数据和 Python 环境。新克隆需要把数据集仓库的内容放进 `benchmark/data/`，确保其下直接包含 `official/`、`custom/`、`runtime/` 和 `annotations/`。准备好数据后，下面的流程无需模型或 GPU。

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
- 4B 模型的两个发布目录只在 AutoDL 上准备。每个目录是一份独立的 PEFT LoRA，均使用 Qwen3.5-4B 文本解码器。仓库不附带基座、权重或访问凭据。
- [根目录忽略规则](.gitignore) 排除数据、模型文件、虚拟环境、运行输出和历史归档。`model/train/`、`model/eval/` 保持可跟踪。
- 本机 `.local/upstream/` 保留原独立仓库及其工作树。`model/archive/` 保留原始实验、报告、回放及其运行环境。`benchmark/pipeline-new/.local/` 保存旧工作台的本机状态。新流程不依赖这些目录。它们可能含个人配置，上传时只选择指定的数据目录或远端适配器目录。
