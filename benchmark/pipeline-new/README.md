# 七步 Agent 关卡生成系统

这是独立于旧 `Pipeline/` 的本地工作台。前五步由 Python `deepseek-harness-sdk` 启动 dsh 子代理执行，多轮读取材料、生成文件、运行检查和修复；第六步使用从根重放的前缀树 BFS；第七步使用真实 ARC 引擎回放。

## 在 WSL 中启动

项目使用 **uv** 管理独立 Linux 虚拟环境，依赖版本由 `uv.lock` 锁定。当前环境位于 `pipeline-new/.venv`，已安装 SDK、对应 Linux dsh 原生运行时、后端依赖和前端构建所需的 Node。

在 WSL 终端运行：

```bash
cd /home/cuibing/projects/ARCAGI3/pipeline-new
uv sync --locked
uv run pipeline-new serve --host 0.0.0.0 --port 8317
```

服务默认监听 `0.0.0.0:8317`，支持通过 WSL 地址或端口转发后的地址访问。浏览器可打开 [本地控制台](http://127.0.0.1:8317)，或使用实际转发地址。`0.0.0.0` 是监听地址；应用会接受转发请求的 Host，并保留变更请求的同源校验。需要仅监听回环地址时使用 `--host 127.0.0.1`。

控制台默认采用暗色主题和中文界面，涵盖导航、步骤说明、任务状态、执行预算、API 配置、产物查看和试玩回放。代码、事件日志和原始机器产物保持原文。界面更新后刷新页面即可加载。

左侧“运行日志”是独立页面，控制台占满右侧可用区域，启动步骤后自动进入。预算超限会记录 `budget_exhausted` 事件，包含预算类型、已用量、上限、剩余量和停止原因；若剩余额度无法容纳下一次请求，还会显示预计输入及最低所需 Token。

阶段累计 Token 预算默认和可配置上限均为 **1,000,000,000（10 亿）**。在 WebUI「执行预算」中，可单独设置「单次请求最大输出 Token」（`max_output_tokens`），默认 **65,536**，允许 **1 至 1,000,000** 的整数。该值同步到 dsh 配置、提示词和真实 API 请求；实际额度还受 SDK 请求值、剩余阶段预算和上游服务限制。已有任务保留创建时的预算；选择任务时会载入其设置，恢复前可修改，已消耗量继续累计。旧任务未保存该字段时使用默认值。

前端已包含构建后的文件，日常启动不需要重新构建。修改 TypeScript 后执行：

```bash
uv run node web/build.mjs
uv run node --check web/app.js
```

## 操作流程

1. 在 **API settings** 添加 Base URL、模型和 API key；可以先测试连接。
2. 点击 **New project**，选择游戏脚本、地图及依赖所在目录。留空使用随项目提供的 LS20 原始脚本与内嵌七张地图。
3. 为第一至第五步选择 API 配置。逐步点击 **Run stage**，完成后查看 **Artifacts**，再继续下一步。
4. 如需自动推进，点击 **Run remaining**。任何阶段失败都会停止，保留失败产物和日志。
5. 第五步生成每个教学阶段的 A/B/C 三个变体，分别组成三条课程。
6. 第六步搜索后仍只产生候选解。第七步在真实 ARC 引擎逐关、连续课程回放全部通过后，才能标记已验证。
7. 在 **Play & replay** 试玩、重置、浏览实际引擎帧；通过 **Export package** 下载当前产物及中文报告。

模型必须支持兼容 Chat Completions 的多轮工具调用。执行仍由 dsh 管理：Python SDK → dsh 的 `sdk-minimal` 配置 → pi-ai 兼容模型路由 → 受控 MCP 工具。工作台不再使用自己编写的模型对话循环。

`deepseek-v4-flash` 使用 `max_completion_tokens` 传递单次输出上限，避免兼容网关忽略旧 `max_tokens` 字段。该模型按 131,072 token 的保守上下文窗口配置；若上游明确返回上下文超限及输入 token 数，预算网关会预留 1,024 token 余量、降低本次输出上限后重试。重试仍计入阶段请求与 token 预算，不会提高用户设置的输出上限。

若输入本身已接近上下文容量，dsh 会在当前阶段最多新建三次会话，保留工作文件、已消耗预算和旧会话记录，通过固定检查继续定位错误。恢复时保留完整阶段要求；工作目录中的 `review_feedback.txt` 可提供独立复核意见，模型须对照当前文件处理，最终仍以固定检查为准。

对已发布结果进行定向修复时，可在创建任务的 API 请求中提供 `review_feedback`。该模式只支持第一至第五步的单阶段任务，会校验并复制该阶段当前产物、写入复核意见，再由模型修改和重新验收；正常新任务不复制已发布结果。真实 Flash 运行及修复证据见 [LS20 第一至第五步记录](docs/LS20_FLASH_2026-11-17.md)。

独立复核意见会直接进入模型的开始与恢复提示。已有固定检查通过，并不意味着复核问题已解决；模型还须处理具体反例。第五步修复任务会收到历史搜索结果及对应二进制动作路径，可用 `read_actions` 查看绕过教学机制的路径。搜索结果区分预算耗尽和队列穷尽，记录 `required_rules`、缺失规则与 `solution_depth`；模型未声明完备时，队列穷尽仍保留 `unknown`，不宣称真实游戏无解。

第五步可使用 `probe_search` 固定诊断工具，调用与第六步相同的 BFS 和规则覆盖检查，每图最多 5 秒、10,000 次展开，并受阶段检查总时限约束。工具将真实结果与二进制路径保存在当前工作目录；调用后须重新执行阶段检查。该探针不发布第六步结果，也不能代替第七步引擎回放。

第二步游戏继承 `GameBase[State]`，状态继承 `StateBase`，产物入口为 `game.py:create_game()`；第三步适配器继承 `AdapterBase`，入口为 `adapter.py:create_adapter(game, levels, seed)`。生成骨架分别为 [game.py](templates/game.py) 和 [adapter.py](templates/adapter.py)，固定基类位于 [game_base.py](pipeline_new/game_base.py) 与 [adapter_base.py](pipeline_new/adapter_base.py)。检查器强制验证继承、抽象方法签名及固定方法身份；第二步只以规则为输入，自主定义逻辑地图格式，产出 `game.py`、`map_protocol.json`、`example_maps.json`、`rule_cases.json`，验收规则用例、纯状态转移和胜利路径，不要求与原脚本完全一致。对规则空白的合理解释记录在用例文件的 `assumptions` 中。第三、五步及搜索、回放统一读取第二步协议和示例，不强制兼容原游戏地图。协议与示例可在产物页修订，保存会重新检查并使后续阶段过期。恢复旧任务时，dsh 按新契约补齐协议和示例，历史文件保留。详见 [接口契约](docs/INTERFACES.md)。

API 基础地址支持 HTTP 和 HTTPS，包含内网 IP、域名和端口转发地址。密钥在独立字段填写；基础地址不接受内嵌用户名、密码、查询参数或 URL 片段。

## 数据与凭据

运行数据默认保存到不入库的 `.local/`，可通过 `--data-dir` 指定其他位置。API key 根据设置保存于 `.local/credentials.json`，为本地明文文件，在 WSL 中限制为当前用户读写；不放入浏览器 localStorage、运行事件或导出包。

真实 API key 只由协调进程使用。本地预算网关为 dsh 注入临时访问令牌，并为每次实际模型请求计费；dsh 和代码检查进程不接收真实远端 API key。关闭 dsh 直接 shell 和通用文件工具，通过 MCP 限制工具可读写的区域。

生成代码检查采用清理环境变量、独立子进程、内存和时间上限。这是本地开发工具的进程隔离，不是恶意代码安全沙箱；只对可信的游戏材料和模型使用。

每次执行或恢复都有新尝试目录。已发布产物通过哈希固定；人工修改规则、地图或课程产生新版本，并将后续阶段标记过期。重试沿用当前任务已消耗的请求与 token 预算，可在前端提高上限后恢复。服务重启后，中断任务必须显式恢复。

原始游戏脚本（包括 `ls20.py`）仅在第一步使用。第一步输出自包含规则和地图，不记录源码路径或行号；历史规则中的 `source_refs` 会被忽略。第二至七步、试玩与导出不再读取或执行原游戏脚本，也不复查其哈希。导出包只包含生成产物、来源摘要和通用 ARC 引擎，不打包原游戏源码。

规则使用 `scope=logic`（默认）或 `presentation`。第二步仅实现逻辑机制；第三步负责形状等外观映射，可自选清晰一致的图案，无需还原原始像素。纯外观要求不进入逻辑暴露、用例覆盖或课程搜索目标；雾区等影响决策信息的约束仍属于逻辑规则。未解决的逻辑规则会在第一步验收和后续任务启动前被拒绝，避免第二步反复修复无法修改的上游材料。

## 格式、验证与边界

- [规则与地图格式](docs/FORMAT.md)：版本化 JSON 与 JSON Schema。
- [Domain 和 ARC 接口](docs/INTERFACES.md)：规则驱动的纯状态转移、规则用例和最终状态渲染。
- [架构说明](docs/ARCHITECTURE.md)：七步边界、任务生命周期和验证范围。
- [验收记录](docs/VALIDATION.md)：区分离线测试与真实 API 验收。

```bash
uv run python -m unittest discover -s . -p 'test_*.py' -v
uv run pipeline-new schemas
```

测试中的小型游戏和假模型服务器只用于程序与 SDK 协议测试，绝不作为 LS20 真实生成验收。LS20 示例仅提供原始材料，不含预先生成的 Domain、课程或答案。真实端到端验收需要配置可用 API 后实际执行七步。

新项目采用 v6 课程合同，沿用 v5 的真实坐标与搜索动作接口。`get_actions(state)` 返回当前可用的 ARC 原生键类型 `1..7`。类型 `6` 在支持坐标点击的游戏中代表整个 64×64 屏幕的点击输入，实际动作使用 `encode_click(x, y)`。BFS 用 `search_actions(state)` 枚举合法键和有代表性的点击落点。只有代表集覆盖全部后继状态及规则事件时，才可宣称对完整模型的搜索最短性或无解性。动作路径保存为 `.bin`，坐标点击和 `7` 使用带标头的小端 uint16 编码，仍可读取普通 `1..6` 的原单字节文件。RESET 由独立控制入口处理。

## 原始地图视觉回归

v6 的常规课程在第三步发布前，使用同一适配器逐像素核对官方首关的重置画面和一次关键原生操作后的画面。两帧的期望值由第一步固定检查器执行官方游戏获得。新地图使用相同的角色绑定与渲染逻辑。详见 [课程视觉验收](docs/ARTWORK.md)。

预览模式沿用 v4 的全地图要求。开启原图预览后，第一步通过通用来源捕获工具保留完整参数和初始化实例，并提供实际源游戏驱动的反事实样例；第二步必须显式绑定逻辑地图与初始状态中的对应值；第三步固定检查全部原图初始帧和指定动态区域。缺失参数、默认值替代、调色板或坐标变化、冻结画面都不能仅凭接口检查通过。

协议、文件格式和适用范围见 [原图预览验收协议](docs/REFERENCE_CONTRACT.md)。该机制不含特定游戏的字段、素材或规则分支。原版行为等价和全部关卡可通关仍属于不同验证范围。

## 来源

`vendor/arcengine/` 保留所复制引擎的 MIT 许可证，内容哈希记录在 `vendor/PROVENANCE.json`。LS20 源脚本及其许可证位于 `examples/ls20/`。新系统运行时不导入旧 Pipeline。

SDK 集成参考 [官方 Python SDK 文档](https://github.com/deepseek-ai/deepseek-harness/blob/master/python/sdk/README.md)、[MCP 接口](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/mcp/mcp-client/README.md) 和 [pi-ai 路由](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/llm/llm-pi-ai/README.md)，实际依赖固定为 `deepseek-harness-sdk==0.2.2rc2`。
