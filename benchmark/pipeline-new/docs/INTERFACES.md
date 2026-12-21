# 规则驱动游戏与 ARC 接口

实现文件中的代码、注释和字符串使用英文。下述代码接口为固定契约。第一步提取规则，原游戏地图仅作参考；第二步从规则定义自己的逻辑地图协议和示例，实现合理游戏。第三至七步统一使用第二步的协议，不要求兼容原游戏地图或与原脚本完全一致。

## 第二步：独立游戏 GameBase

固定契约位于 `pipeline_new/game_base.py`，仅依赖 Python 标准库。状态必须继承 `StateBase` 并实现 `to_json(self)`；新项目的具体游戏必须继承 `TracedGameBase[State]`。不接受仅具有同名方法的独立对象。

第二步必须产出 `game.py`、`map_protocol.json`、`example_maps.json`、`rule_cases.json`。入口为 `game.py:create_game()`，工厂不得有参数，返回游戏子类实例。新尝试预置对应四份模板。恢复旧任务时，保留原 `domain.py` 供参考，把已有规则迁移到新文件和基类；检查器不回退使用旧接口。

新项目必须实现以下实例方法，参数名称和顺序必须一致。

```python
initial_game(self, level: LevelSpec, seed: int) -> State
get_actions(self, state: State) -> tuple[Action, ...]
search_actions(self, state: State) -> tuple[Action, ...]
resolve_transition(self, state: State, action: Action) -> TransitionOutcome[State]
get_status(self, state: State) -> GameStatus
validate_level(self, level: LevelSpec) -> list[str]
exposed_rules(self, level: LevelSpec) -> tuple[str, ...]
```

`GameStatus` 仅有 `RUNNING`、`WON`、`LOST`。`initial_game` 只构造状态；`resolve_transition` 在同一次执行中计算状态转移与事件。两者均不得修改输入或当前会话，也不得把影响转移的信息隐藏在实例、全局变量或外部随机源中。同一状态与动作必须产生相同结果。

以下方法固定由基类实现，禁止子类覆盖或在实例上替换：

```python
reset(self, level: LevelSpec, seed: int = 0) -> State
get_state(self) -> State
step(self, action: Action) -> State
serialize_state(self, state: State) -> JSONValue
is_terminal(self, state: State) -> bool
is_goal(self, state: State) -> bool
fingerprint(self, state: State) -> str
```

`reset` 验证关卡并保存初始状态；`get_state` 返回防御性副本，初始化前报错；`step` 验证动作、调用一次转移并提交新状态。搜索直接使用纯接口，不改变会话。`serialize_state` 调用 `to_json` 并检查 JSON 类型、字符串键和有限数值；`fingerprint` 使用完整状态的规范 JSON 计算 SHA-256。禁止覆盖 `__init__`，游戏相关初始数据应由关卡构造并纳入状态。

`deterministic` 默认 `True`，必须保持为真；`complete_finite_model` 默认 `False`，只有完整有限性得到论证后才能设为 `True`。二者必须是布尔类属性。基类文件哈希绑定到运行环境清单。

`get_actions(state)` 返回稳定元组，列出实际可用的原生键类型 `1..7`，终局返回 `()`。支持屏幕点击的游戏设定 `coordinate_clicks = True`。此时类型 `6` 表示整张 64×64 屏幕中的任意位置可接收点击。具体动作是 `encode_click(x, y)` 返回的整数，坐标各在 `0..63`，左上角为原点。转移使用 `action_kind(action)` 区分原生键类型，再用 `decode_click(action)` 读取坐标。原生类型 `7` 可供源规则定义，例如撤回。旧游戏若将 `6` 作为离散键，继续使用其既有合同。

新游戏须实现确定性的 `search_actions(state)`。纯键盘游戏返回可用按键，坐标游戏返回可用按键及具体编码后的点击代表。以控制件、格位、碰撞掩码、重叠优先级等实际命中规则计算代表，包含有不同行为的空点。实机可执行任意屏幕坐标，搜索代表集只用于枚举分支。仅当代表集覆盖每个合法动作的后继状态及规则事件时，才可设置 `search_actions_complete = True`。小型新教学地图应对样本状态穷举 4,096 个像素，比较后继状态与事件并保留证据。原图点击若只做有限采样，按不完整搜索处理。路径用 `.bin` 保存，具体编码见 `FORMAT.md`。RESET 不写入路径。

状态必须包含所有影响后续转移的字段，包括计时、资源、实体方向与阶段、标记和随机生成器状态。建议使用内部字段也不可变的冻结数据类。事件历史不应混入因果状态。`validate_level`、`exposed_rules` 必须检查实际地图；`resolve_transition` 必须在实际执行的机制分支内记录事件，不能直接返回地图的 `rule_ids`。

游戏文件只允许从 `pipeline_new.game_base` 导入 `GameBase`、`TracedGameBase`、`TransitionOutcome`、`GameStatus`、`StateBase`、`Action`、`LevelSpec`、`JSONValue`、`encode_click`、`decode_click`、`action_kind`。其他允许模块为纯计算标准库及 NumPy：`__future__`、`abc`、`dataclasses`、`typing`、`enum`、`math`、`copy`、`collections`、`hashlib`、`json`、`itertools`、`random`、`functools`、`operator`、`heapq`、`numpy`。不得导入 ARC、原脚本或其他 Pipeline 模块，禁止文件和网络依赖。

ABC 拦截缺失实现；子类定义时检查方法种类、参数名称和顺序，禁止属性、静态方法、类方法、异步方法和生成器。加载时再次检查真实继承关系和固定方法身份。

## 第二步：自定义逻辑地图协议

`map_protocol.json` 是后续步骤的地图契约，版本为 `pipeline-new/map-protocol/v1`。包含 `game_id`、`description`、`map_schema`、`rule_bindings`、`variant_fields`，以及可选 `unordered_fields`。`map_schema` 使用 Draft 2020-12 JSON Schema，根类型为对象。唯一固定地图字段为非空字符串 `id`；布局、坐标、玩家、目标、资源和实体结构由第二步自行设计，不能依赖原源码、精灵对象或未解码的像素路径。

`rule_bindings` 必须覆盖全部 `scope=logic` 的规范规则 ID。每项包含 `description` 和 `exposure_schema`；后者是判断该规则在地图中是否暴露的独立 JSON Schema 谓词。它必须依据物理字段而非 `rule_ids` 标签。全局规则可使用恒真的 `{}`；实际未暴露条件应匹配为假。框架将这些谓词与 `GameBase.exposed_rules` 对照，阻止第五步通过遗漏报告隐藏未来机制。历史协议中已声明外观规则的绑定会被忽略，未知规则 ID 仍报错。

`variant_fields` 为具有实际游戏意义的字段 JSON Pointer 列表，用于比较 A/B/C。`unordered_fields` 声明顺序不影响语义的数组路径，比较时排序。ID、规则标签、装饰和未选入结构字段的元数据不构成变体差异。字段意义由模型声明，结构检查不证明所有差异一定具有教学价值。

`example_maps.json` 使用 `pipeline-new/example-maps/v1`，包含 `game_id` 和非空 `maps`。每张图须满足协议与游戏语义验证。第三步用这些图检查适配器，第四步按协议描述课程约束，第五步按协议生成 `campaigns.json` 的每个 `map`；第六、七步与试玩继续使用并校验同一协议。修改第二步协议或示例后会重新检查并将后续阶段标记为过期。

通常原 `stage1/maps.json` 仅保留溯源；启用 `reference_preview` 时允许读取它以转换原始地图。新项目还向后续阶段投影 `visual_assets.json`，保留模型总结的原版素材及用途。原始材料和已发布文件的哈希仍用于溯源完整性，游戏实现无需兼容其中的地图内容。

## 第二步：规则用例验收

第一步仅提取自包含规则和地图，不记录源码位置。第二步只读取第一步规则，自行定义逻辑地图。第二至七步均不提供 `source` 材料区，执行与探针上下文也不注入 `SOURCE_ROOT`、`source_root` 或 `source_manifest`，不再读取原脚本进行行号或哈希校验。后续仅保留已计算的来源摘要；通用 ARC 引擎仍作为独立运行依赖使用。不要求生成 `reference.py` 或 `source_cases.json`，不执行原游戏逐状态比较。允许对规则未明确的细节作合理、一致的解释，并记录在 `rule_cases.json.assumptions` 中；不能省略支持的规则或用简单玩具机制替代。

规则用例的新格式为 `pipeline-new/rule-cases/v2`（兼容读取 v1），详见 `FORMAT.md` 和 `schemas/rule-cases.schema.json`。每个用例引用 `example_maps.json` 的地图 ID，或内嵌一张符合第二步逻辑地图协议的最小测试地图。动作文件使用 `FORMAT.md` 中规定的版本化 `.bin` 编码。每个用例提供初始状态和每次动作后的预期状态字段、终局状态和触发规则；状态字段允许递归子集断言，数组和标量精确比较，无需反复复制完整地图静态数据。`State.to_json` 本身仍必须包含全部因果状态。

固定检查验证：基类和签名、所有输入地图合法性、初始化确定性、状态转移纯度和确定性、当前会话隔离、动作合法性、预期状态与状态标志、实际规则触发与覆盖。每条支持且可达的逻辑规则需要触发、不触发和边界用例；多个附加机制需有交互用例。必须展示实际状态变化，且至少一条胜利路径作用于 `example_maps.json` 中的示例地图。

这些用例由实现模型编写，检查通过表示实现符合已声明的规则用例，不等于独立证明所有自然语言规则，也不证明原脚本等价。结果明确记录 `scope: rule_game_consistency` 与 `source_equivalence_checked: false`。第六、七步继续验证生成关卡的解路径与 ARC 适配。

## 第三步：ARC 适配 AdapterBase

固定契约位于 `pipeline_new/adapter_base.py`。`AdapterBase` 继承真实 `ARCBaseGame`，生成类必须继承 `AdapterBase`。新尝试预置 `templates/adapter.py`；旧模块函数实现恢复后须迁移。

唯一工厂入口：

```python
create_adapter(game: GameBase, levels: list[LevelSpec], seed: int = 0) -> AdapterBase
```

新适配器实现 `render_state(self, state, level)`，返回 64×64 整数矩阵，颜色索引为 `0..15`。从 `AdapterBase` 继承 `to_arc_action` 和 `from_arc_action`。基类在编码整数和真实 `ActionInput` 之间转换，原样传递点击的 `x`、`y` 坐标和原生键 `7`。点击判定属于 Domain，绘制与判定使用一致的屏幕坐标和布局。渲染只读取传入状态和关卡，不实现或推进规则。

规则职责由 `scope` 指定，缺省为 `logic`。第二步只实现逻辑规则，状态仍须保留影响匹配与转移的形状、颜色、朝向、可见性等信息。第三步读取 `scope=presentation` 的自包含外观要求，把这些信息映射为一致且可辨识的图案；允许自行设计图案，不要求原始像素还原，也不读取原脚本。外观规则不参与 Domain 暴露、触发用例、课程机制覆盖或 BFS 教学目标。固定帧与状态一致性检查不等于对视觉可辨识性的独立证明。

生成类继承构造器，调用 `Adapter(game, levels, seed)`。基类复制注入的游戏与关卡，为每个 ARC 会话维护独立状态。`get_state()` 返回当前游戏状态；`snapshot()` 返回完整状态 JSON；`get_actions()` 返回下一次普通输入实际作用状态的动作集合。

`__init__`、`get_state`、`snapshot`、`get_actions`、`on_set_level`、`step`、`handle_reset`、内部绘制和终局同步方法均由基类固定实现。禁止覆盖 `perform_action`、`complete_action`、`set_level`、`full_reset`、`win` 或 `lose`，禁止在实例上替换契约方法。引擎动作始终通过真实 `ARCBaseGame.perform_action` 执行。

每个普通动作依次解码、调用一次 `GameBase.step`（恰好一次 `transition`）、绘制最终画面、同步胜负和完成动作。不能插入动画或重复实现规则。通关后保留该关画面；下一次普通动作先切关再执行。最后一关通关设置 WIN，失败设置 GAME_OVER。RESET 重置整条课程，不调用 `transition`。

加载检查强制验证工厂签名、真实基类继承、固定方法身份、注入的游戏类型、关卡和种子、初始状态、动作映射、单次转移计数、状态一致性、画面尺寸和重置行为。

## 子代理工作方式

前五步由 Python `deepseek-harness-sdk` 启动独立 dsh 子进程完成。每步拥有独立工作区、Harness home 和持久会话；恢复时继续其会话和预算。

单次模型输出上限由执行预算 `max_output_tokens` 配置，WebUI 字段为「单次请求最大输出 Token」，默认 65,536，范围为 1 至 1,000,000 的整数。该值写入任务预算，并同步到 dsh 模型配置、启动参数、系统提示词、阶段提示和日志。恢复任务可重新配置，旧任务缺失字段时使用默认值。阶段累计预算 `max_tokens` 默认 1,000,000,000 token，累计统计输入与输出。网关实际出站额度取单次配置、SDK 请求额度和扣除输入估算后的剩余阶段额度中的最小值。dsh 的本地上下文规划为该输出额度预留空间，不代表 API 服务必然支持此额度；服务拒绝时日志保留 HTTP 状态和脱敏后的错误原因，不静默降低上限。API 读取超时使用剩余阶段时间，连接超时最多 30 秒。网关使用真正的 SSE 分块转发，每块数据到达后立即刷新给 dsh；不再等待上游完整响应后统一发送。pi-ai 的 `providers.pipeline.streamIdleTimeoutMs` 与 `timeoutMs` 设为启动或恢复时的剩余阶段毫秒数加一秒，由阶段监视器优先执行总时限，避免默认 300,000 毫秒的空闲超时提前中断。

原先配合较小输出额度设置的 12,000 字符写入限制已移除。可以单次写入完整代码文件；每份产物仍限制为 2,000,000 UTF-8 字节，必要时支持顺序追加。

dsh 通过 MCP 获得 `list_files`、`read_file`、`write_file`、`replace_text`、`write_actions`、`read_actions`、`run_python`、`probe_search`、`check`、`finish`。`replace_text` 用精确匹配修复局部代码，默认要求恰好匹配一次。`write_actions` 的 `actions` 接受整数数组，使用编码后的点击值或原生键；旧的 `1..6` 紧凑字符串仍可写入。`read_actions` 对旧格式返回紧凑字符串，对宽格式返回整数数组，并报告 `action_encoding`。材料区为 `source`，规范区为 `contracts`，固定骨架区为 `templates`，当前阶段为 `work`，上游为 `stage1` 至 `stage5`。只允许写当前工作区。

`probe_search` 仅第五步可用，参数为 `{"scope":"current_stage"}`。它使用固定 BFS 和教学规则覆盖检查，每图最多 5 秒、10,000 次展开，并遵守阶段检查总时限，输出当前工作区的 `search_results.json` 和二进制路径。找到模型目标的状态是 `candidate`；缺失教学机制会被拒绝，并列出 `missing_rules`。探针不发布第六步结果，调用后必须重新 `check` 才能 `finish`。正式第六、七步仍独立执行。

默认关闭 dsh 的直接 shell、通用文件与目录切换工具。代码检查通过受控子进程完成。检查子进程提供资源限制和清理环境变量；它不是用于执行不受信任恶意代码的操作系统安全沙箱。

`run_python` 可执行子代理写在当前工作区的提取、探针或测试脚本，提供 `WORK_ROOT`、`PIPELINE_CONTEXT`；仅第一步提供 `SOURCE_ROOT`。使用同一固定 Python 环境与内存、时间限制，不传入 API 凭据；禁用常见 shell／网络客户端调用。第一步适合从原脚本机械提取大量地图实体，后续仅生成或测试独立游戏材料；不能替代阶段固定检查。

`WORK_ROOT` 是注入的 `pathlib.Path` 全局变量，也以同名环境变量提供。`SOURCE_ROOT` 仅在第一步提供；第二步及之后均不进行源码探测。上游阶段不是当前目录的固定相邻文件夹；用 `Path(PIPELINE_CONTEXT["inputs"]["1"]) / "core_rules.json"` 读取规则；第二步之后用相应输入目录读取 `map_protocol.json` 与 `example_maps.json`。`PIPELINE_CONTEXT` 是字典，键 `inputs` 的阶段编号使用字符串。

探针脚本执行后，如果当前阶段的必要文件均已存在，会附带固定检查的反馈，让子代理及时发现接口或行为错误。这不会代替最后显式调用 `check`，也不会自动发布产物；脚本自身成功与阶段检查成功分别记录。


## 新项目的因果事件接口

新游戏继承 `TracedGameBase[State]`，实现 `resolve_transition(self, state, action)`，返回 `TransitionOutcome(state, events)`。状态和事件来自同一次机制执行；继承 `transition` 和 `triggered_rules`，不得分别实现。旧项目保留兼容。

第五步发布必须通过哈希绑定的解路径证书检查：逐动作验证胜利及教学机制覆盖，绑定规则、游戏、协议、课程、地图和二进制路径。第六、七步仍独立运行。


第二步按 `verification` 为动作事件、结构约束、观察约束分别选择证据，详见 `FORMAT.md`。不再要求所有规则都具备触发、不触发、边界三类事件。合法动作可直接断言，迷雾通过可见信息对照检查；禁止为满足测试标签而改变游戏语义。
