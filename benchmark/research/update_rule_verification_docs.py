from pathlib import Path
p=Path('prompts/stage2.txt');s=p.read_text(encoding='utf-8-sig')
s=s.replace('Write rule_cases.json using pipeline-new/rule-cases/v1.', 'Write rule_cases.json using pipeline-new/rule-cases/v2.')
s=s.replace('kind (trigger/non_trigger/boundary/interaction)', 'kind (trigger/non_trigger/boundary/interaction/invariant/observation)')
s=s.replace('expectation specifies nonempty state assertions, status (running/won/lost), and\ntriggered_rules (empty initially).', 'expectation specifies nonempty state assertions, status (running/won/lost), and\ntriggered_rules (empty initially). It may also assert available_actions as the exact\nset of legal action IDs, including [] for terminal states.')
s=s.replace('do not merely copy model output to hide mismatches. Cover trigger, non-trigger and boundary\nbehavior for each supported reachable rule, interactions when multiple additional rules\nare reachable, at least one actual state change and one winning path.', '''do not merely copy model output to hide mismatches. Do not add actions, change game
semantics, or fabricate events to satisfy a test label. Integer IDs 1..6 are the
framework limit, not a requirement to expose all six. Follow the game's action rules.

Provide a verification object keyed by EVERY supported reachable logic rule ID.
Each entry has mode, rationale, optional state_paths, and optional check_actions.
Choose from the rule's meaning, not from whichever check is easiest to pass:
- transition: a causal state-changing or conditional interaction rule. Supply at
  least one trigger or interaction case that actually emits its event. Use non_trigger
  and boundary cases where the specification has meaningful guards or limits; do not
  invent them for unconditional rules. State/status/event assertions remain mandatory.
- invariant: a structural constraint, such as the legal action vocabulary. Supply
  invariant cases; set check_actions=true to require available_actions at every
  observation, or state_paths to JSON Pointers of the state properties being asserted.
  These tests do not require a corresponding transition event.
- observation: an information/visibility constraint. Set state_paths to JSON Pointers
  of serialized visible information, such as /visible_cells, NOT merely a fog-enabled
  flag. Supply observation cases with explicit assertions at these paths. Across the
  cases, each path must have at least two different checked values (different positions,
  ranges, or enabled/disabled conditions). No synthetic fog event is required. If
  visibility is derived, serialize the derived observation needed to test it.
Document the rationale linking each test strategy to the upstream rule. Never relabel
movement, resource consumption, or victory as invariants merely to avoid testing them.
Invariant and observation cases may have action_count=0, an empty .bin, and one initial
expectation. This allows initial-state and terminal-action checks without illegal moves.
Interaction cases must exercise at least two declared rules; include them for meaningful
causal combinations, not solely because several additional rules exist. The suite must
still show an actual state change and a winning path on a published example map.''')
s=s.replace('Use actual movement evaluation for conveyor events, and test both positive and negative cases.', 'Use actual movement evaluation for conveyor events, and test genuine guards and limits.')
p.write_text(s)
p=Path('pipeline_new/common.py');s=p.read_text();s=s.replace('"validation_contract": "rule-scopes/v1"','"validation_contract": "rule-evidence/v2"');p.write_text(s)
p=Path('docs/FORMAT.md');s=p.read_text();s=s.replace('`rule_cases.json` 使用 `schema_version: pipeline-new/rule-cases/v1`，包含非空 `cases`，可选 `assumptions` 数组记录规则未明确部分的合理解释。文字、标识符和代码使用英文。','''`rule_cases.json` 新生成产物使用 `schema_version: pipeline-new/rule-cases/v2`，包含非空 `cases`、逐规则 `verification` 验证计划，可选 `assumptions` 数组记录规则未明确部分的合理解释。文字、标识符和代码使用英文。旧 v1 仍可读取；未声明验证计划时按动作事件规则检查，但不再强制三类标签配额。''')
s=s.replace('每项包含 `state`（状态字段断言）','每项可增加 `available_actions`（精确的合法动作集合，终局为 `[]`），并包含 `state`（状态字段断言）')
s=s.replace('"schema_version": "pipeline-new/rule-cases/v1",\n  "assumptions":', '''"schema_version": "pipeline-new/rule-cases/v2",
  "verification": {
    "move": {"mode": "transition", "rationale": "Movement changes the player position."},
    "goal": {"mode": "transition", "rationale": "Reaching the target changes terminal status."}
  },
  "assumptions":''')
s=s.replace('`kind` 为 `trigger`、`non_trigger`、`boundary`、`interaction`。每条支持且可达的逻辑规则需覆盖前三类；多个附加机制需提供交互用例。整组用例必须展示实际状态变化和胜利路径。验收作用域为 `rule_game_consistency`，不执行原脚本等价检查。', '''`verification` 必须恰好覆盖全部支持且可达的逻辑规则，每项必须有 `mode` 和说明选择原因的 `rationale`：

| `mode` | 验证证据 |
| --- | --- |
| `transition` | 至少一个 `trigger` 或 `interaction` 用例真实执行该规则，并检查状态、终局和事件。仅在规则有相应条件或边界时编写 `non_trigger`、`boundary`，不再固定要求三类齐全。 |
| `invariant` | 使用 `invariant` 用例；通过 `check_actions: true` 要求每项预期断言 `available_actions`，或通过非空 `state_paths` 指定必须显式断言的状态 JSON Pointer。无需相应触发事件。 |
| `observation` | 使用 `observation` 用例；`state_paths` 指向实际可见信息，例如 `/visible_cells`，不能只断言迷雾开关。每个路径须在已核对的预期中至少出现两种不同值，可跨状态或跨地图比较，无需伪造迷雾事件。 |

同一个用例中的规则须适用其 `kind`，不能用无关的状态字段代替计划声明的检查字段。`invariant` 和 `observation` 可使用 `action_count: 0`、空 `.bin` 和一项初始断言；事件用例仍至少执行一次合法动作。`interaction` 必须实际执行至少两条声明规则，不再仅因存在多个附加规则就强制提供。动作集合、错误事件、错误状态、不可用动作、漏测规则、空洞观察对照仍会被拒绝。不得为了凑测试而新增动作、改变游戏规则或伪造事件。

整组用例仍必须展示实际状态变化和示例地图的胜利路径。验收作用域为 `rule_game_consistency`，结果包含逐规则 `rule_evidence`。模型选择分类并解释依据，固定检查核对可执行证据；分类与自然语言语义的对应关系没有被独立证明，返回 `verification_plan_independently_proven: false`。预期和实现由同一模型编写，不能把通过解释为独立语义证明或原脚本等价检查。''')
p.write_text(s)
p=Path('docs/INTERFACES.md');s=p.read_text();s=s.replace('规则用例格式为 `pipeline-new/rule-cases/v1`','规则用例的新格式为 `pipeline-new/rule-cases/v2`（兼容读取 v1）');s+='\n\n第二步按 `verification` 为动作事件、结构约束、观察约束分别选择证据，详见 `FORMAT.md`。不再要求所有规则都具备触发、不触发、边界三类事件。合法动作可直接断言，迷雾通过可见信息对照检查；禁止为满足测试标签而改变游戏语义。\n';p.write_text(s)
