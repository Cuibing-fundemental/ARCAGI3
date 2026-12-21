# 规则、地图与课程格式规范

所有机器文件采用 UTF-8 JSON，标识、代码和描述使用英文。每个文件均有 `schema_version` 和 `game_id`。正式 JSON Schema 位于 `schemas/`，可执行 `uv run pipeline-new schemas` 更新。

## 规则文件

`core_rules.json` 与 `additional_rules.json` 的结构相同：`schema_version` 为 `pipeline-new/rules/v1`，`kind` 分别为 `core`、`additional`，`rules` 为数组。

每条规则字段：

| 字段 | 类型与含义 |
| --- | --- |
| `id` | 小写字母起始，仅含小写字母、数字、下划线和短横线；跨文件唯一 |
| `description` | 规则描述 |
| `condition` | 精确触发条件 |
| `state_changes` | 状态变化列表；有依据的无变化规则可为空 |
| `execution_order` | 非负整数，说明同一动作内的处理顺序 |
| `dependencies` | 依赖的规则 ID；不得循环 |
| `boundary_cases` | 非空的边界说明列表 |
| `status` | `supported`、`unknown`、`conflict` |
| `scope` | `logic`（默认）或 `presentation`；逻辑机制与纯外观要求分别交由第二、三步实现 |
| `reachable` | 是否存在原游戏支持的可达配置 |
| `exposure_entity_types` | 对应机制的实体类型，用于独立检查教学关卡是否提前暴露 |

核心规则表示最小可玩基础。附加规则通过地图逐步暴露，规则本身始终有效。第二步只以规则为依据设计新的逻辑地图和合理游戏，并用规则用例验证；不要求复现原脚本内部行为。结构和用例检查不能独立证明全部自然语言描述。

第一步产物不记录源码路径、行号或 `source_refs`；规则与地图信息必须自包含。读取历史规则时忽略旧 `source_refs`，不再读取对应源文件。原始游戏脚本仅供第一步提取使用，第二至七步、试玩及导出均不再读取或执行它。

核心规则不能依赖附加规则，以保证仅含基础机制的教学地图也有完整的最小可玩语义。

逻辑规则不能依赖外观规则。形状、颜色、朝向编号及其匹配、碰撞、胜负和雾区等信息约束属于 `logic`；具体像素图案、纯装饰、闪烁等属于 `presentation`。第三步可自选清晰一致的图案，无需还原原始像素。第一步检查拒绝尚未解决的逻辑规则；后续任务启动前也检查这一条件，避免要求第二步修复无法修改的上游规则。外观细节的不确定性不阻塞逻辑生成。

## 第一步参考地图文件

`maps.json`：`schema_version` 为 `pipeline-new/maps/v1`，包含 `game_id`、`entity_types`（实体类型名称到定义的字典）、`assets`（素材字典）和非空 `maps` 数组。

每张地图包含 `id`、`width`、`height`（1 至 64）、`entities`、`initial`、非空 `goals`、`rule_ids`、`data`。

实体包含 `id`、`type`、`position: [x,y]`、`properties`、`rule_ids`。坐标必须在地图内，实体 ID 在地图内唯一，实体类型和规则必须存在。

`initial`、`goals`、`properties` 和 `data` 的内部结构由游戏定义。布局和会影响变体差异的配置必须明确放入 `entities`、`initial`、`goals`；`data` 用于原始关卡索引等附加元数据，不作为变体差异证据。

## 第二步逻辑地图协议与示例

第一步 `maps.json` 的格式仅用于参考材料，不是第二步或第五步必须兼容的结构。

`map_protocol.json` 使用 `schema_version: pipeline-new/map-protocol/v1`：

| 字段 | 含义 |
| --- | --- |
| `game_id`、`description` | 游戏标识与逻辑地图语义说明 |
| `map_schema` | Draft 2020-12 JSON Schema，根类型为对象，描述第二步自主设计的字段 |
| `rule_bindings` | 所有逻辑规则 ID 到 `{description, exposure_schema}` 的映射，谓词检测实际机制暴露；历史外观绑定会被忽略 |
| `variant_fields` | 游戏结构字段的 JSON Pointer，至少一项，不能用 `/id` 或规则标签充数 |
| `unordered_fields` | 顺序不影响语义的数组 JSON Pointer，默认空数组 |

逻辑地图只共同要求 `id` 为非空字符串，其余字段由游戏决定，不强制 `width`、`height`、`entities`、`initial` 或 `goals`。例如可以使用 `length`、`spawn`、`target`，也可以使用网格、图节点或其他结构。所有机制参数、路径等都须成为自包含 JSON 数据。Schema 引用仅允许本地 `#...`，不访问外部资源。

`exposure_schema` 是独立匹配整张地图的 Schema。例如 `{"required":["switches"],"properties":{"switches":{"contains":{"const":"rotate"}}}}` 表示旋转开关暴露旋转规则；它不能依赖 `rule_ids` 元数据。该谓词需与游戏的 `exposed_rules()` 一致。

`example_maps.json` 使用 `pipeline-new/example-maps/v1`，包含 `game_id` 和非空 `maps`。每张图遵守上述协议；至少一张示例有规则用例证明胜利路径。自定义地图 Schema 负责结构和类型，`GameBase.validate_level` 负责坐标范围、实体关系、资源等游戏语义。

## 规则用例

`rule_cases.json` 新生成产物使用 `schema_version: pipeline-new/rule-cases/v2`，包含非空 `cases`、逐规则 `verification` 验证计划，可选 `assumptions` 数组记录规则未明确部分的合理解释。文字、标识符和代码使用英文。旧 v1 仍可读取；未声明验证计划时按动作事件规则检查，但不再强制三类标签配额。

每个用例包含 `id`、非空 `description`、`seed`、`kind`、`rule_ids`、`actions_file`、`action_count`、`expectations`。必须恰好提供 `map_id` 或 `level`：前者引用第二步示例地图，后者内嵌一张符合第二步逻辑地图协议的最小规则测试图。

`actions_file` 相对第二步工作区，文件扩展名为 `.bin`。`action_count` 记录解码后的动作个数。使用 MCP `write_actions` 写文件，JSON 产物只保留路径引用和步数，不内嵌动作序列。MCP 的 `actions` 参数接受普通整数数组，旧的 `1..6` 紧凑数字串也可用。

| 编码 | 二进制布局 |
| --- | --- |
| `uint16le/arc-actions-v1` | 六字节标头 `00 41 52 43 33 01`，随后每步为一个小端 uint16。坐标点击按 `encode_click(x, y)` 编码，原生键 `7` 保留。 |
| `uint8/discrete-1-6` | 无标头，每步一个 `1..6` 的 uint8。旧文件继续按此格式读取。 |

读取时以标头识别宽格式，不根据文件长度猜测编码。在启用坐标点击的游戏里，规则预期的 `available_actions` 仍填原生键类型，例如 `[1, 5, 6, 7]`；动作路径中的真实点击必须携带编码坐标。

`expectations` 长度为 `action_count + 1`，依次对应初始状态及每步结果。每项可增加 `available_actions`（精确的合法动作集合，终局为 `[]`），并包含 `state`（状态字段断言）、`status`（`running`、`won`、`lost`）、`triggered_rules`（该次转移的完整规则事件集合，初始项为空）。`state` 对象可只列相关字段，递归匹配子集，顶层对象不能空；数组和标量精确匹配，空的嵌套对象表示确实为空。断言必须从规则推导，不能为消除失败而抄录错误实现的实际输出。

以下只说明格式，不是 LS20 预置答案。示例路径须另用 `write_actions` 写入，其他触发类型与规则覆盖用例也要补齐：

```json
{
  "schema_version": "pipeline-new/rule-cases/v2",
  "verification": {
    "move": {"mode": "transition", "rationale": "Movement changes the player position."},
    "goal": {"mode": "transition", "rationale": "Reaching the target changes terminal status."}
  },
  "assumptions": ["Movement resolves before target checks."],
  "cases": [{
    "id": "reach-target",
    "description": "Two moves reach the target and win.",
    "map_id": "example-map",
    "seed": 0,
    "kind": "trigger",
    "rule_ids": ["move", "goal"],
    "actions_file": "rule_paths/reach-target.bin",
    "action_count": 2,
    "expectations": [
      {"state": {"x": 0}, "status": "running", "triggered_rules": []},
      {"state": {"x": 1}, "status": "running", "triggered_rules": ["move"]},
      {"state": {"x": 2}, "status": "won", "triggered_rules": ["move", "goal"]}
    ]
  }]
}
```

`verification` 必须恰好覆盖全部支持且可达的逻辑规则，每项必须有 `mode` 和说明选择原因的 `rationale`：

| `mode` | 验证证据 |
| --- | --- |
| `transition` | 至少一个 `trigger` 或 `interaction` 用例真实执行该规则，并检查状态、终局和事件。仅在规则有相应条件或边界时编写 `non_trigger`、`boundary`，不再固定要求三类齐全。 |
| `invariant` | 使用 `invariant` 用例；通过 `check_actions: true` 要求每项预期断言 `available_actions`，或通过非空 `state_paths` 指定必须显式断言的状态 JSON Pointer。无需相应触发事件。 |
| `observation` | 使用 `observation` 用例；`state_paths` 指向实际可见信息，例如 `/visible_cells`，不能只断言迷雾开关。每个路径须在已核对的预期中至少出现两种不同值，可跨状态或跨地图比较，无需伪造迷雾事件。 |

同一个用例中的规则须适用其 `kind`，不能用无关的状态字段代替计划声明的检查字段。`invariant` 和 `observation` 可使用 `action_count: 0`、空 `.bin` 和一项初始断言；事件用例仍至少执行一次合法动作。`interaction` 必须实际执行至少两条声明规则，不再仅因存在多个附加规则就强制提供。动作集合、错误事件、错误状态、不可用动作、漏测规则、空洞观察对照仍会被拒绝。不得为了凑测试而新增动作、改变游戏规则或伪造事件。

整组用例仍必须展示实际状态变化和示例地图的胜利路径。验收作用域为 `rule_game_consistency`，结果包含逐规则 `rule_evidence`。模型选择分类并解释依据，固定检查核对可执行证据；分类与自然语言语义的对应关系没有被独立证明，返回 `verification_plan_independently_proven: false`。预期和实现由同一模型编写，不能把通过解释为独立语义证明或原脚本等价检查。

规则用例、`exposed_rules`、`triggered_rules`、课程的新学/复习/可用规则和 BFS 路径覆盖仅涉及 `scope=logic`。外观规则不要求状态变化或动作触发证据，留给第三步渲染实现。第三步固定检查验证画面格式与引擎适配，不独立证明所有图案的可辨识性，也不检查原始像素等价。

## 教学流程

`curriculum.json`：`schema_version` 为 `pipeline-new/curriculum/v1`，包含 `game_id` 和有序 `stages`。

每阶段包含 `id`、非空 `objectives`、`prerequisites`（此前阶段 ID）、`new_rules`、`review_rules`、`available_rules`、非空 `map_constraints`、`rationale`。

`new_rules` 不得重复引入，`review_rules` 必须此前已引入；`available_rules` 必须等于所有核心逻辑规则加截至当前阶段引入的附加逻辑规则。最后阶段必须覆盖全部支持且可达的附加逻辑规则。

## 生成关卡

`campaigns.json`：`schema_version` 为 `pipeline-new/campaigns/v1`，包含 `game_id`、整数 `seed`、`levels`。

每项包含 `stage_id`、`variant`（`A`、`B`、`C`）、`required_rules`、`map`。`map` 使用第二步 `map_protocol.json` 定义的逻辑地图格式，不使用第一步参考地图格式。每阶段必须恰好有三个变体，地图 ID 全局唯一。

`required_rules` 等于该阶段新规则与复习规则的并集。变体比较只使用协议的 `variant_fields`，规范化 `unordered_fields`，排除 ID、规则标签和装饰。未选中的元数据不构成差异。Domain 负责验证实际地图合法性和实际暴露机制；BFS 负责记录成功路径触发的教学机制。

生成教学地图必须从非终局状态开始，避免已经胜利或失败的初始配置进入课程。


## 分类规则在后续步骤中的覆盖

第二步的验证分类也用于路径覆盖，防止后续再次要求结构或观察规则伪造事件。搜索结果中 `triggered_rules` 保留真实事件，`covered_rules` 记录已覆盖目标，`coverage_modes` 说明依据。动作规则需执行事件；结构约束需在地图中暴露且路径状态具有声明字段、动作接口有效；观察约束需在路径上产生声明可见信息的实际变化。路径覆盖不是对自然语言规则的独立证明。

解证书绑定 `rule_cases.json` 和分类验证器的哈希，回放重新计算证据，不信任搜索结果中自行填写的覆盖列表。修改验证计划后必须重新签发证书，旧证书会失效。
