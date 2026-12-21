from pathlib import Path
root=Path.cwd()
text='''# 原图预览的通用参数与视觉验收

此协议仅用于新建的第四版项目且 `reference_preview=true`。不要求新课程地图兼容原游戏布局；后续模型不读取原始代码。协议没有任何特定游戏的字段名、形状、颜色循环或特殊分支。

## 第一步：来源证据和语义解释

阅读原始代码后调用 `capture_source(module, factory)`。选择原始脚本的相对文件名和无参数游戏构造器。固定工具直接加载真实 ARC 游戏，生成：

- `source_snapshot.json`：每关原始参数、原始网格、实际相机、初始化后每个精灵的像素、坐标、图层、旋转、镜像、缩放、显隐和标签。
- `source_spec.json`：仅供第一步的独立重捕获使用。
- `source_frames.json`：固定检查器的画面证据，不开放给第二、三步模型。

捕获全部布局信息不等于选择素材。模型仍须分析规则、选择和总结可复用素材，解释动态玩家、目标、消耗、资源、信息限制和相机界面的绘制关系。`maps.json` 每张原图的 `data.reference` 必须完整复制对应快照对象；实体和规则的语义说明另外保存，不代替原始记录。

新增 `presentation_contract.json`，格式见模板。`parameters` 必须逐项覆盖快照中的原始关卡参数；每项包含说明以及 `initial`、`visual` 两个布尔分类。直接决定初始玩家属性、资源或可见信息的参数应标记 `initial=true`；影响可见画面的参数应标记 `visual=true`。不得通过错误分类回避检查。

`probes` 是模型根据源码解释设计的视觉反事实，每项包含唯一 `id`、`map_id`、说明、原生像素区域 `[x0,y0,x1,y1]`，以及以下变化之一：

- `source_data`：替换原始关卡参数后重新初始化，只能修改已有参数。
- `source_attributes`：初始化后修改原始游戏对象的属性指针，例如 `/display/current_value`。列表、字典和对象属性可以混合；不允许双下划线属性。
- `source_sprites`：通过捕获实例的 `index` 指定移除或显隐，例如 `[{"index":3,"remove":true}]`。

属性或精灵探针用 `parameters` 列表说明其涉及的关卡参数。每个视觉参数须有探针。还应覆盖所有实际存在的动态显示类别：身份和目标要求、未完成/完成、物品消耗、资源中间值、生命减少、受限与不受限观察。资源不能只测满值和零；保持上限不变并改变实际剩余值。形状旋转选择原图案可区分的方向，不可更换对称图案。

固定检查器重新加载源游戏，自己执行变化并抓取实际画面；不能由模型填写预期像素。每个探针必须确实改变其声明区域，否则第一步无法完成。区域应精确对应目标或信息显示，不应一律使用全屏。

## 第二步：完整保留并绑定活动参数

`reference_maps.json` 每张逻辑地图的 `reference` 必须原样复制对应快照对象。游戏可自行选择逻辑字段与地图结构，但不得丢失原位置、目标条件、初始属性、资源或观察条件。原始记录仅作呈现元数据，逻辑状态转移应读取明确的逻辑字段。

新增 `reference_bindings.json`，见模板：`maps` 以原图 ID 为键，其内容必须覆盖该关全部原始参数。每项 `map_path` 指向实际逻辑地图字段，禁止指向归档的 `/reference`。原始值与绑定字段必须一致，不能默认填零或关闭观察限制。第一步标记 `initial=true` 的参数还须通过 `state_path` 指向序列化初始状态，并核对实际初始值。

建议逻辑字段直接使用源参数的实际身份值，避免索引重编码。地图结构仍可自定；规则明确允许的动作必须精确保留，不能为方便增加空操作。

`probes` 必须覆盖第一步的全部探针 ID。每项声明 `map_updates`（逻辑地图 JSON 指针到值）和 `state_updates`（实际状态对象的顶层属性名到值）。第三步固定检查会在独立会话中施加这些变化。对于嵌套不可变状态，可一次替换整个顶层字段。变化必须表达第一步的相同语义，不得改动归档 `reference`。

## 第三步：逐图与区域验收

使用原始图案、调色板、原生坐标、图层和变换。可调用 `pipeline_new.rendering.render_reference(reference, instances)`：它仅负责真实 ARC 相机与精灵的通用合成，不导入原始游戏、不推进逻辑。修改实例副本以反映当前游戏状态；相机界面的资源和观察遮罩按第一步提取的规范绘制。

不要把目标的彩色图案改成白色图案加颜色点，不要重设地板/墙体颜色，不要移动 HUD 或截断资源范围。这些要求是保留来源语义的一般原则，不绑定某个游戏。

固定检查对每张原图比较全部 64×64 原生调色板索引；任何差异都返回该图和首批坐标。还会逐项执行状态/地图反事实，在指定区域比较源游戏实际画面，并确认区域确实发生变化。原图初始帧完全相同仍不能代替动态测试；只在屏幕其他位置发生变化也不能算该信息被正确绘制。

第二、三步看不到固定预期画面文件，只能使用提取的规则、原始实例与素材说明。禁止读隐藏预期、冻结截图、按原图 ID 返回固定帧，或把游戏逻辑移入绘制函数。

这些证据验证捕获场景的参数保留和视觉一致性，不证明全部原图可通关，也不能独立证明模型对所有自然语言规则的解释。
'''
(root/'docs/REFERENCE_CONTRACT.md').write_text(text,encoding='utf-8')
extra={
1:'''\nWhen require_reference_contract and reference_preview are true, read contracts/REFERENCE_CONTRACT.md and templates/presentation_contract.json BEFORE extraction. Call capture_source with the actual source module and zero-argument ARC game factory. Use source_snapshot.json to retain every original parameter and every initialized visual instance mechanically; maps.json data.reference must contain each unchanged captured map object. Do not retype layouts or omit instance transforms. Write presentation_contract.json classifying EVERY raw parameter and author actual source-backed counterfactual probes for decision-relevant identities, goal requirements, resources at intermediate values, consumption/completion and visibility when present. Understand the source camera interfaces and extract their exact rendering formulas and state meanings into the presentation rules/asset usage. A sprite-only dump omits interface-rendered HUDs and observation masks. Probes are evaluated by a fixed source loader; do not write expected screenshots. Parameter names, meanings, probes, regions and reusable artwork must come from this game's source, never from another game's assumptions. Check will independently re-capture all original data and probe frames.\n''',
2:'''\nWhen require_reference_contract and reference_preview are true, read contracts/REFERENCE_CONTRACT.md, stage1/source_snapshot.json, stage1/presentation_contract.json and templates/reference_bindings.json. Preserve each full source snapshot map as the logical map's reference field (rendering metadata, never causal code). Reference layouts must preserve actual source parameters, coordinates and visual instances. Produce reference_bindings.json with maps[source_id][every_raw_parameter] containing map_path and, for initial=true parameters, state_path into serialized initial state. Bind active logical fields outside /reference; retain actual values including arrays, booleans and nulls. Prefer actual palette/identity values over recoded indices. Implement these initial properties in the game rather than unconditionally defaulting them. Add reference_bindings.probes covering every stage1 visual probe with map_updates and state_updates that express the SAME semantic change. The renderer probe state_updates use actual top-level state attribute names. Do not disable fog/observation rules or discard a target condition to make preview loading pass. Source capture is not available in this stage.\n''',
3:'''\nWhen require_reference_contract and reference_preview are true, read contracts/REFERENCE_CONTRACT.md and stage1/presentation_contract.json. Fixed acceptance compares EVERY reference initial frame with the actual source capture and executes EVERY declared counterfactual in its original region. The checker owns the expected pixels; do not read source_frames.json. Render from the unchanged reference instances plus current logical state. You may import pipeline_new.rendering.render_reference for native camera, transforms, layers and transparency. This helper does not implement HUD interfaces or visibility restrictions; extract those formulas from the presentation rules and apply them from current state. Preserve original palette indices, actual colored glyphs and coordinates; do not draw replacement markers, recenter layouts, shift HUDs, cap resource indicators, or disable observation masks. All dynamic decision-relevant content must respond to current state, including original target requirements and consumed/hidden sprites. Initial-frame parity alone cannot pass the counterfactual checks. Inspect generated reference_frames.json only as your own diagnostic output, never use screenshots as renderer inputs.\n'''}
for stage,value in extra.items():
 p=root/'prompts'/f'stage{stage}.txt';p.write_text(p.read_text()+value)
