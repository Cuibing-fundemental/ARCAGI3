# Qwen3.5-9B 完整推理蒸馏适配器

## 使用范围

此压缩包包含 PEFT LoRA 的配置、权重和训练记录。基础模型为 Qwen3.5-9B 的文本解码器，需单独提供。适配器已从原始主模型 SFT 的第 2 轮继续微调，加载时请直接将本包适配器加载到对应的原始 9B 基座，不要叠加旧的 SFT 或快速蒸馏适配器。

本实验只使用状态的文字特征。推理开关由聊天模板和解码流程控制，同一份参数可用于两种模式。评测以白名单约束最终动作，另有基于历史观测的规则选择与动作扣分。普通自由问答不会自动复现接管评测。

## 加载

包内配置沿用训练服务器上的基座路径。其他机器请自行指定基座目录。下例在适配器所在目录执行，使用与训练相同的文本解码器类。

```python
import os
import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from peft import PeftModel

base = os.environ["QWEN35_9B_BASE"]
tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
model = Qwen3_5ForCausalLM.from_pretrained(
    base, dtype=torch.bfloat16, device_map={"": "cuda"},
    attn_implementation="sdpa", local_files_only=True
)
model = PeftModel.from_pretrained(model, ".", is_trainable=False).eval()
```

使用项目里的 `merge9.py` 生成的服务端 BF16 权重位于 `/root/autodl-tmp/cby/ARCAGI3/distill9-full-20261218/runs/merged/cot/`。该目录中的未改动文件可能链接到服务器原始基座。导出整个合并模型时应随之复制其内容。

## 数据与选择

- 训练集合包含 2,303 个合法动作监督状态和 1,896 个规则监督状态，均来自训练关卡的最后至多 20 步。
- 按用户指定截止时间锁定 463 份教师结果，其中 194 条以完整推理和动作参与辅助监督。教师为灵算节点的 DeepSeek V4.1 Flash。
- 两轮各训练 210 步。每轮监督 5,252,486 个 Qwen 推理 token，最长完整序列 59,743 个 token。
- 两轮在 42 个开发关卡上的均分均为 17.867063。第 2 轮有 42 个成功接管试验，第 1 轮有 38 个，按预设同分规则选第 2 轮。两轮开发集轨迹都已用本地原生环境复核。
- 选定的 LoRA 权重 SHA-256 为 `d5ff9e0e4d5698dd805b6d4971231f3b678dd53631618b5ccf3bb5a7be645d7c`。
- 未包含认证凭据、教师请求原文、推理正文和评测题面。
