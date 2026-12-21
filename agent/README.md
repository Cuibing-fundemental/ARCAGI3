# Agent 与离线试玩

| 目录 | 功能 |
| --- | --- |
| `handoff/` | 维护接手历史、编码可见信息、约束候选并批量推理 |
| `rules/` | 早期规则检索、手册辅助、探测和搜索策略 |
| `Kaggle-Starter/` | 本地随机 Agent、广度和深度优先搜索脚本、浏览器试玩 |
| `ARC-AGI-3-Agents/` | 原始 Agent 框架及测试 |
| `duck-harness/` | 工具型 Agent、推理和轨迹查看器 |

## 无模型基线

先按[项目首页](../README.md)准备数据。以下命令从项目根目录启动，会完整运行验证集。`repeat` 优先重复上一个合法动作，必要时使用相似观察的检索结果。

```bash
PY=benchmark/pipeline-new/.venv/bin/python
"$PY" -B model/run.py prepare
"$PY" -B model/run.py reach4_jump.py repeat --split dev
```

使用训练权重的评测步骤见[模型说明](../model/README.md)。

## 本地游戏和浏览器试玩

`Kaggle-Starter/environment_files` 是指向 `benchmark/data/` 的相对符号链接。请在支持符号链接的 Linux 或 WSL 文件系统中检出。该工具使用独立的 `arc-agi` 环境，首次安装依赖需要网络。

```bash
cd agent/Kaggle-Starter
make setup
.venv/bin/python -B scripts/play_local.py --offline --list
.venv/bin/python -B scripts/play_local.py --offline --game ls20 --max-steps 20
.venv/bin/python -B webui/server.py --host 127.0.0.1 --port 8765
```

访问 [本机试玩页](http://127.0.0.1:8765) 可选择官方和自建版本。命令行的 `play_local.py` 使用官方游戏。修改 `agent/my_agent.py` 可以替换其策略。早期搜索程序在 `scripts/bfs_solve.py`、`scripts/model_bfs.py` 和 `scripts/model_dfs.py`。用于验收自建关的专用求解器见 [benchmark](../benchmark/README.md)。
