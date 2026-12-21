# ARCAGI3 末段蒸馏实验

先读[实验结果](实验结果.md)，推理长度的单独说明见[教师推理长度与存储](教师推理长度与存储.md)。数据采集已经按用户要求截止。全部结果均为离线证据，不需要再次调用教师。

## 文件位置

- 训练成品为 [Qwen3.5-9B LoRA 包](runs/qwen35-9b-full-cot-lora.zip)。加载前请阅读[适配器说明](adapter-readme.md)，需配合 Qwen3.5-9B 基座使用。
- [最终筛选清单](runs/sft/final/selection.jsonl)对应 463 个训练状态，区分 194 条成功示范、267 条未匹配和 2 条无效动作。[推理示范](runs/sft/final/reasoning.jsonl)仅提供已选样本。其余基础动作及规则仍参与训练。
- [API 原始归档](runs/api-archive/deepseek-v41-full.zip)包含 499 次请求与所有返回，原始流式响应使用 SSE 格式，可以根据 [索引](runs/api-archive/index.json) 的记录标识对应每次调用。请求不含认证头。请妥善保管其中的训练题面和推理数据。
- [逐关得分](runs/levels.json)与[成对分差](runs/comparison.json)可独立读取。以 `cot-think` 开头的对象是本轮合并权重，数字是每次动作的推理上限，0 表示关闭。`short-think` 是旧权重在同配置下的复测。`old-` 前缀代表历史数据。
- `runs/eval` 保存整套接管测试的轨迹、环境摘要、解码生成记录和回放校验。解码记录按题面指纹记录自然结束标记与学生 token 序列。`runs/fixed` 保存固定末段和延长推理补测。
- [训练核验](runs/audit.json)与[延长测试核验](runs/continuation-audit.json)列出权重与配对检查结果。压缩包内的 `SHA256SUMS` 可在解压后校验文件。

## 复核边界

压缩包提供实验结果、教师归档、训练示范、选定适配器与本轮脚本。大型基础模型、旧实验原始目录、完整游戏环境和依赖未打包。要重放或训练，仍需项目里的 `model/work/pass-study`、原始数据、上一轮 `model/distill9` 实验和 AutoDL 的既有训练环境。不要运行教师采集入口重新请求。当前快照已经冻结，独立的模型权重包可直接配合基座加载。
