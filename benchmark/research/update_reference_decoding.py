from pathlib import Path
p=Path('docs/REFERENCE_CONTRACT.md');s=p.read_text();s=s.replace('建议逻辑字段直接使用源参数的实际身份值，避免索引重编码。','绑定如需重编码，可提供 `map_values`、`state_values` 字典：键为逻辑值的规范 JSON 字符串，值为对应原始值；数组可逐元素转换。该声明也可表达明确的空配置默认值；必须与第一步的语义说明一致。建议逻辑字段直接使用源参数的实际身份值，避免索引重编码。');p.write_text(s)
