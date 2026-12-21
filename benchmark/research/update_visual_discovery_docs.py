from pathlib import Path
p=Path('docs/REFERENCE_CONTRACT.md');s=p.read_text();s=s.replace('不得通过错误分类回避检查。','不得通过错误分类回避检查。固定检查还会针对标为非视觉的参数，尝试其它原图中出现的值、布尔反转和有限数值邻域；只有源游戏接受且真实画面发生变化的候选才算证据。检测到变化时，将返回参数名、有效候选和变化区域，要求改正分类并提供探针。未检测到变化不构成不可见性的普遍证明。');p.write_text(s)
