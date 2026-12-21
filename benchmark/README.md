# 游戏与样本构造

运行环境和数据放置方法见[项目首页](../README.md)。下文从仓库根目录运行。数据字段、关数与划分见[数据说明](DATASET.md)。

## 核验和重建

```bash
PY=benchmark/pipeline-new/.venv/bin/python
"$PY" -B benchmark/check.py
"$PY" -B benchmark/build.py --output benchmark/generated/layouts
"$PY" -B benchmark/build.py ls20 --verify --output benchmark/generated/ls20
```

1. `check.py` 校验文件摘要，读取每个版本的 `metadata.json`，实例化游戏并重置，要求返回 64 × 64 画面。可用第一个位置参数指定另一份数据集目录。
2. `build.py` 在新目录中将 `generators/` 与数据包里的阶段产物组合。传入一个或多个游戏名可只重建指定家族，默认重建 13 个家族。每个 `visual-sets/<游戏>/build.py` 生成三套布局，脚本会打印与原始布局的比较结果。输出文件位于 `<输出目录>/pipeline-new/.local/visual-sets/<游戏>/sets.json`。
3. `--verify` 额外执行广度优先搜索、原生引擎通关与重置检查、参考画面对照和动作预算核验。`publish.py` 只写本地文件。验证后会把选中的家族更新到 `<输出目录>/Kaggle-Starter/environment_files/`，其他版本沿用原始数据。需全量重建时省略 `ls20`。重新运行请给一个尚不存在的输出目录。

```bash
"$PY" -B benchmark/check.py benchmark/generated/ls20/Kaggle-Starter/environment_files
```

若修改地图，需同时更新参考轨迹和帧缓存，再生成新的训练样本。历史实验的关数和轨迹摘要有固定约束，新增游戏不会自动进入原评测。

## 构造模型样本

```bash
"$PY" -B model/run.py samples
"$PY" -B model/run.py test
```

`samples/pack.py` 从数据集中提取正式实验所需的引擎、游戏、解和复核缓存。`world.py` 在引擎内按顺序重放 10,348 步，核对动作前画面和通关状态。`induction.py` 构造规则问题，`perception.py` 生成动作候选，`branches.py` 通过分支模拟标注可接受动作。完整生成需支持 Linux 的 `fork`。仅运行 `prepare` 可以跳过开销较大的分支标注。

样本输出到 `model/work/pass-study/datasets/`。原实验的 `manifest.json` 摘要应为 `948cddfcd670d886da41098271b559ab3e6393f12d8f89440cdc10cd78784cb3`。`probes/` 还保留了早期二选一规则任务的生成代码。

## 其他构造工具

- `pipeline-new/` 是七阶段生成工作台。运行 `"$PY" benchmark/pipeline-new/run.py serve` 后访问 [本机工作台](http://127.0.0.1:8817)。配置在线生成服务时请使用本机凭据。重建已收录关卡不需要在线服务。
- `generators/visual-pilots/` 和 `visual-courses/` 提供规则、地图及渲染的构造脚本。`click-courses/` 保留早期点击课程。`Pipeline/` 和 `research/` 保存旧版流水线和探索脚本，部分早期脚本依赖原工作台状态。
- `export.py` 供维护者从原始工作区首次打包，参数依次是旧游戏注册目录、流水线目录、包含 `rule-evaluation/` 和 `rule-sft/` 的实验目录、全新的目标路径。在保留原工作区的本机可用下列命令。通常直接使用已生成的 `benchmark/data/` 即可。

```bash
"$PY" -B benchmark/export.py .local/upstream/Kaggle-Starter/environment_files benchmark/pipeline-new model/archive benchmark/generated/export
```

上传 ModelScope 时选取 `benchmark/data/` 的全部内容，包括 `runtime/` 与 `annotations/`。不要上传 `.local/`、`generated/` 或虚拟环境。
