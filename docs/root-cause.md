# 根因定位与根因分析

本仓库在上游 [m1-local-lab](https://github.com/ezan002/m1-local-lab)（本地智能体调试工作台：看轨迹、重放、分支对比）
的基础上加了几件事，都挂在同一条链路上，**定位定 step，分析讲原因，修复讲改哪里**：

| | 做什么 | 依赖 | 落点 |
|---|---|---|---|
| 根因定位 | 从整条轨迹里选出"引入缺陷的那一步" | LongTraj | `⚑ root cause step`（step_marks） |
| 根因分析 | 解释这一步为什么错、系统层面缺了什么 | HarnessFix（只取确定性部分） | `⚑ root cause analysis` + 分析记录 |
| 修复提案 | 查算子卡给方向；绑定代码目录后才写出一处改动 | HarnessFix 的 operator_registry | `Fix proposal` 面板 + 提案记录 |
| HTIR 视图 | 把编译出的中间表示画成图，可点可筛 | 上一节同一份 `htir.json` | `#/harness/<run_id>` 页面 |
| mini-swe-agent | 被分析的对象本身，原版挂进 Studio 跑 | mini-swe-agent 原始 checkout | 一次可回放/分支的运行 |

## 1. 根因定位

`src/m1_local/studio/localizer.py`。把运行的消息级步骤交给 LongTraj 的 `AttributionEngine`，
按轨迹自身结构选路由：含精确的 `DiagnostAgent (-> ActionAgent)` 交接时走 LongRCA 的 episode 路线，
否则走主 pipeline。结果写成一步的标记，note 只有一句 `Root cause step 38`——不再带模型的
自报置信度、模型名与 token 数，那几个量对读者没有用（见 §3 的说明）。

界面上：运行详情 → **Steps** → `[Locate root cause step]`。同一运行重复运行会覆盖本方法自己的标记。

## 2. 根因分析

`src/m1_local/studio/analyzer.py`。把同一次运行重新拼成 mini-swe-agent 轨迹，编译 HarnessFix 的 HTIR，
一次模型调用产出三样东西——一句话结论、一段解释、一条证据链：

- `headline`：一句话（≤25 词），点名承载缺陷的组件/字段/代码路径。它必须能被下面的解释和链**当场反驳**，
  所以禁 `The agent failed to` 这类不点名的开头，也禁 `may` / `might` / `possibly`；
- `explanation`：一段（以 50–65 词、3 个短句为目标，必要时补足关键因果细节），顺序固定——这步收到什么、决定了什么、错在哪 → 系统缺了哪个检查
  或序列化才让这个错成为自然选择（点名载体）→ 为什么必然失败 → 系统本该具备的一个性质。不给文件、不给补丁，
  那是修复提案的活；
- `affected_component`：唯一还展示的标签；
- `defect_class` / `mode`：留在记录里给修复算子用，不展示；
- `root_cause_chain`：2–4 步的因果链，每步用约 5–8 词概括关键动作或结果，读者可点回原轨迹核对。

原来这里是两段散文（`step_failure` 讲这一步、`root_cause` 讲系统）。合并的理由是实测中第二段反复退化成
第一段的改写，而读者本来就要自己把两段拼成一个论证；现在顺序写进 prompt，模型只负责论证一次。历史行由
`analyzer.derived()` 在读取时拼回一段、并从旧 `root_cause` 的首句取摘要，所以 37 条老记录仍然能正常显示。

`severity` 和 `confidence` 已从 prompt 里删掉。两个都是模型自己的一句话，没有可核对的判据；
置信度更是实测过没信号——188 条历史预测里它挤在 0.85/0.90/0.95 三档，最自信的那批准确率
50%，最不自信那批 42%。一个无法被否证的数不是证据，所以干脆不问。

HarnessFix 原本把同一件事拆成四段（manifestation / reason / design），那是给修复算子逐条消费的；
这里的读者是人，所以中间层合并、症状行删掉。**注意：生成这段文字的提示词在本仓库**（`SYSTEM` +
`build_prompt`），不在 HarnessFix——那边只提供 `compile_swe_htir` 和算子表。

**定位是前提，不是假设**：有标记时 prompt 写明"不要重新定位"，`normalize()` 把答案钉在锚点上，
模型提到的其它步只进因果链。没有标记时退化为自由分析，由模型自己命名 step。

界面上：`[Analyze step N]`（无标记时是 `[Analyze root cause]`）。两面旗并存但语义不同，标签分别是
`root cause step`（在哪）和 `root cause analysis`（为什么）。

**三样东西怎么排**。分析卡里 `headline` 单独一行并带橙色左规（`--mark`），下面是两列：左列是
`explanation`（列宽钉在 72ch，13px/1.75，再宽就只是把 85 个字塞进一行），右列是 `root_cause_chain`
（淡橙底的卡片，每步一个可点的 `step N` 编号）。左右并排便于对照，正文的长度目标让两栏在常见宽度下视觉上更均衡。
链上的编号可以点，点了就在左侧列表里选中那一步；锚点那一枚是实心（其余是描边的浅橙），因为在
"33 → 34 → 35"里只有一个是原因，另外两个是后果。没有链的旧记录退回单列，但正文仍钉在 72ch。

步骤详情里那块标记（原来只是灰底文字）现在也按同一套语义分色：`root cause analysis` 是橙框橙底的卡片，
带 `headline` 和同一条可点的链；`root cause step` 是瘦成一行的高亮条，整条红（规则、⚑、字、6% 底）——
它只说了"在这里"，所以用位置色而不是分析色，也不该和分析一样重。**顺序是先"在哪里"再"为什么"**：
分析是就那一步下的结论，让读者先看见"在这里"，后面那段才不会读成凭空冒出来的判断。链来自 `/api/runs/{id}/analyze` 的最后一条记录（标记的 note 只存 headline），所以没有记录的
旧 run 仍只显示 note 里的那一句，不会空卡。

**两套色，一处红**。`--mark`（橙，亮 `#f08c00` / 暗 `#f5a04a`）是"分析"的颜色：分析卡的左规、暖底、
链上的编号 chip、`ROOT-CAUSE CHAIN` 小标题，HTIR 的焦点卡也是它。`--root`（红 `#e5484d`）只有一个
职责——说"这一步就是根因"：左侧步骤列表给 flagged 行的内阴影、`⚑ Root cause step N` 那一整条
（左规 + 字 + 底），以及步骤标题后面那几枚 `⚑` 标签，用的是同一个变量，所以位置在三处必然同色。
**橙标推理，红标位置**。标签按来源分色（`markTone`）：只有 `diagnosed`（`⚑ root cause analysis`）
留在橙色，`located`、`prediction` 和其它外部方法都是红的——它们报的都是"在这一步"，不是"为什么"。
标签文字另走 `--root-ink`（亮 `#c62828` / 暗 `#ff8b90`）：11px 的字压在淡红底上，规则那个红偏亮，
直接当字色会发虚。
小字（chip 文字、卡片标题、`⚑`）走 `--mark-ink`（`#d97200`）：和 `--mark` 只差明度，色相不动，因为再往下压
就变成土褐色了——这正是它被否掉一次的原因。代价是 11.5px 文字压在奶油底上只有约 3:1，低于 AA：
这里优先选了"读起来是橙"，而不是"刚好过关"。暗色不需要这层，`#f5a04a` 本身就是 6.7:1，两组取同值。

证据快照写在 `data/diagnose/<run_id>/{trajectory,htir}.json`，可用 HarnessFix 自己的命令行工具复核同一份证据。

## 3. 修复提案

`src/m1_local/studio/fixer.py`。上半张卡是**确定性**的，下半段才花一次模型调用。

**先确定改哪份代码，再谈改什么。** 修复提案要动的是某个 agent 的源码，而一条轨迹不一定由本机哪个
checkout 产生：导入的 longrca-bench 记录没有进程、没有 connector；Connected agents 的 `describe()`
只报图结构，不报源码位置。所以目录不靠猜，靠**记录**：`GET/PUT /api/runs/{id}/harness` 把
`{mode, root}` 写进 `harness_bindings` 表，`resolve()` 只认这一行。

没绑定（或绑定的目录已不存在）时，卡片**只给方向**：算子族、目标缺陷类、目标指标、静态检查、
回滚条件、验收阈值——这些是注册表对该缺陷类的判断，与代码无关；而**白名单路径一律不显示**，
`direction_only=true`，`POST .../fix` 直接 409 并说明原因（"这段轨迹没有对应的 agent 进程，
请先绑定代码目录"）。原版 UI 曾经默认指向 `HarnessFix/task_agent/mini-swe-agent` 并且照常给文件，
那对任何不是它产生的轨迹都是自信的假话。

**算子卡**从 `failure_analysis/operator_registry.py` 查出上述字段，绑定后才补上白名单。
查法有个坑：`recommend_operator_family()` 是关键词打分，`memory`、`gate`、`limit` 这类词会把推荐
劫持到不相干的族，所以只喂 `defect_class + affected_component`，并且答案必须落在该缺陷类的反查
候选集里；`other` 或落空时不硬推，退回候选集第一个并标 `basis=heuristic`。`confidence` 也一并给。
白名单相对**绑定的那个目录**，卡里连 `path_root` 一起显示。

**一次模型调用**产出 8 个字段：`target_file` / `target_symbol` / `change` / `behavior_delta` /
`verification` / `risk_level` / `risk_note` / `insufficient_evidence`。硬约束与根因分析同源——
一个改动、不许 `or` 对冲、证据不足就说不知道。白名单文件的正文会读进 prompt（截断 8 KB，
第一版 6 KB 正好把 `swebench.yaml` 里第 156 行的 `format_error_template` 截掉，模型于是合理地说"看不到"),
因为一半算子只允许改 YAML，光给路径不给内容等于让它猜键名。

提案里若 `target_file` 落在白名单外，不做改写，原样返回并置 `outside_allowlist`——读者需要看到模型越界，
这正是 HarnessFix 流水线里 audit 阶段会拒绝的东西。

它不写 step_marks，也不改代码。界面：分析面板下方 `[Propose one change]`，提案存 `fixes` 表（重启可复原）。

## 4. HTIR 流向图

运行页的 `HTIR` 链接打开关系图。TraceStep 对应原始运行记录，以 span ID 标识，图上显示原始步骤编号和动作名。
TraceLink 连接两个步骤，携带关系类型、原因、证据等级和原始片段。

- **控制流**用靛紫色实线表示。委派、路由、继续执行、重试、解析后执行和提交按各自的触发证据连边，可以连接相邻步骤。
- **数据流**用青绿色虚线表示，例如工具结果进入模型请求，或后续动作复用工具返回的路径。
- 边的详情区分直接记录和基于原始片段的推断。仅有时间先后关系的步骤不会自动连边。实现位置来自运行记录里的代码元数据。
- **Focus** 默认从标记的根因步骤展开两层关系。可搜索步骤、扩大范围或按关系筛选。点线查看证据，点节点查看请求和响应摘要。
- **Overview** 把所有原始步骤排成多个编号范围。同段关系显示弧线，跨段关系在两端标出对方的步号。可调整间距、筛选、点线核对证据，或点步骤进入 Focus。
- **Recorded** 关系来自可核对的调用 ID、委派记录、模型轮次或工作流分支。普通工具调用与返回的配对对应 HarnessFix 的 `tool-invocation`，在 Studio 用于数据流取证。模型输入里的工具消息首次进入上下文时可生成数据流边。
- **Inferred** 关系来自终端协议、请求中的输出片段、搜索命中的路径、文件编辑中复用的原代码，或工具返回与后续调用参数中相同的 ID、路径等具体值。匹配出多个可能来源时不生成相应的数据流边。
- LongRCA 中，如果编辑回执确认同一文件并读回对应的 `NEW` 代码，图会添加执行控制流。后续的带行号读取取回同一文件、同一行号的新代码时，图会连接编辑回执和读取结果。委派接手者的编辑与计划中同一文件的唯一代码片段匹配时，图会添加计划到编辑的数据流。
- LongRCA 的终端回执明确指出刚才尝试的路径、命令或 Python 模块时，图会连接命令与失败回执。接下来的同一智能体重新查找同名文件、修改参数重试同一命令，或尝试安装错误中点名的模块时，图会连接失败回执与纠正动作。
- 参考 HarnessFix 的 `failure_analysis/htir.py`，从已导出的模型请求回溯任务上下文、智能体回复和工具结果。同一对步骤的同类关系共享一条箭头，详情保留各自的证据和置信度。
- 导入原生 mini-SWE 轨迹时保留解析动作、模型请求和退出状态。解析动作由完整的结果批次确认时，可标出执行控制流。拒绝反馈传入下一轮模型请求时可标出重试，明确记录的 `Submitted` 可确认提交。
- 提取在读取轨迹时执行纯规则，不调用模型。轨迹缺少输入、参数或分支证据时，图只展示能追溯到的关系。

`GET /api/runs/{id}/htir` 直接从运行的 spans 投影 `steps`、`links`、`focus` 和可独立叠加的 `evidence_links`，可用于已有轨迹。
根因分析与修复提案仍通过内部编译产物获取自己的证据。[HarnessFix 论文 v2](https://arxiv.org/abs/2606.06324v2)

### 模型推断

HTIR 默认打开 **Rule-based**。切换到 **Model-inferred** 并点击 **Run inference** 后，Studio 使用根因分析的模型配置扫描整条轨迹，每窗覆盖 20 步，最多并行 3 窗。程序按目标步骤选择上游片段，优先保留同文件的代码匹配和相关委派，再把片段编号交给模型。模型返回编号，Studio 核对起止步骤并从原始记录回填证据。

模型图展示有具体证据的边，例如编辑沿用的旧代码、工具命令与对应回执、失败后明确重试。独立的同文件读取与通用回执会被剔除。两种图都可在 **Focus**、**Overview** 和边详情中查看。刷新后会按当前规则重新校验保存的结果。缺少模型请求时，证据来自可见轨迹。

**Trace evidence** 在模型图中默认开启，叠加轨迹确认的委派、编辑回执、写后读和错误纠正关系。模型边和轨迹边的起点、终点与类型相同时，共享一根箭头，详情可核对两种来源。

模型图每个目标步骤通常只保留一条数据边和一条控制边。第二条同类边需要不同来源、不同目标片段和独立证据。同一文件的多次读取若都完整匹配一次编辑的 `OLD` 块，优先保留编辑者自己的读取，同一优先级选最近的一次。

`POST /api/runs/{id}/htir/inference` 启动任务。同路径的 `GET` 读取进度和当前轨迹的最近可用结果。模型图使用 `result.links`，证据不足的候选仍可通过 API 的 `result.candidate_links` 复核。推断结果保存在当前 Studio 数据目录的 `htir-experiments/`，包含窗口范围、用量和被拒绝的引用计数。页面会标出失败窗口。全部失败时仍可查看前一次的可用结果。

### LongTraj 原生关系

**LongTraj** 使用 LongTraj 的 `build_forward()` 直接生成数据流和控制流。**Run LongTraj** 使用共享模型配置，每窗 20 步，最多并行 4 窗。也可用 **Import LongTraj result** 从对应轨迹的报告读取现成的 `flow.edges`。详情展示 LongTraj 给出的理由和两端原始记录的预览。

**Focus** 初始展示与选中步骤直接相连的边。**Overview** 初始展示该步骤两层上游，**Show all links** 可查看整条轨迹的 LongTraj 边。导入的报告带有锚点时，可用于选择初始步骤。

`GET /api/runs/{id}/htir/longtraj` 读取最近结果和进度。同路径的 `POST` 启动提取，`POST /api/runs/{id}/htir/longtraj/import` 导入对应轨迹的报告。结果与缓存保存在当前 Studio 数据目录的 `htir-longtraj/`。

## 5. mini-swe-agent 挂载

`examples/third_party/mini_swe_agent_studio.py` 挂的是**改进前的** mini-swe-agent：`DefaultAgent`、
`swebench.yaml` 的 prompt 与限额、bash 工具协议、提交协议（`COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` 出现在命令输出首行）
全部原样 import。一个 LangGraph 节点 = 一次 agent 步，所以每一步都有自己的 checkpoint，可暂停、fork、回放。

唯一的替换是模型传输：原版走 litellm，这里换成 `OpenAIToolCallModel`（同一个 `bash` 工具、同一套 action 解析、
同样的 observation 渲染），走 `openai` SDK 读 `config.json`。

## 运行

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e .
python -m m1_local.cli studio --port 8100 --demo      # --demo 打开自带演示数据
```

定位与分析需要两个外部依赖，都按目录约定放在本仓库的兄弟位置：

```bash
# LongTraj（定位）：提供 longtraj 包，含 AttributionEngine 与 longtraj.llm
pip install -e ../LongTraj-Attribution
# HarnessFix（分析）：只用 failure_analysis 下的纯 stdlib 模块，按路径 import
#   默认 ../HarnessFix，可用 HARNESSFIX_HOME 指定
```

缺任何一个，Studio 照常启动，对应的按钮只报告"不可用"及原因。

改过前端才需要构建：

```bash
cd frontend && npm run build          # 产物落 web/studio/，硬刷新页面
```

## 接入 mini-swe-agent

需要 `jinja2 platformdirs rich aiosqlite`（Studio 的 venv 已装），以及 mini-swe-agent 的原始 checkout
（默认 `../HarnessFix/task_agent/mini-swe-agent`，用 `--agent-home` 可换）。

```bash
# 在本地仓库上跑
.venv/bin/python examples/third_party/mini_swe_agent_studio.py --port 8032 --cwd /path/to/repo
# 在 benchmark 容器里跑
.venv/bin/python examples/third_party/mini_swe_agent_studio.py --port 8032 \
    --env docker --image <swe-bench image>
```

启动后会打印 URL 和 token。然后在 Studio：

1. 左侧 **Connected agents** → **Connect executor**；
2. 类型选 **Any LangGraph agent**，`URL` 填 `http://127.0.0.1:8032`（**不要**加 `/studio/v1`，通用连接器会自己补），
   贴上打印的 token；
3. 连接成功后发起一次运行；跑完进 **Steps**，先 `[Locate root cause step]`，再 `[Analyze step N]`。
   修复提案要先 `[Bind a code directory]`——填 `--agent-home` 指向的那个目录（不是 Studio 的仓库），
   绑定前面板只给方向；标题旁的 `HTIR` 直接看这次运行的表示。

`--step-limit 32` 可压住步数（qwen 这类模型容易绕圈）；`--agent-home` 指向 `task_agent/final/swe` 就是修复后的快照——
分析一份轨迹时要用**产生它的那个版本**，换版本会误判。

## 模型配置

定位、分析、挂载的 agent 都读仓库根目录的 `config.json`（已在 `.gitignore`，不进版本库）：

```json
{
  "base_url": "https://<host>/compatible-mode/v1",
  "api_key": "sk-...",
  "model_name": "qwen3.7-max",
  "temperature": 0.0,
  "max_tokens": 4096,
  "enable_thinking": false
}
```

**它与 Settings 里的 "LLM provider (OpenAI-compatible)" 无关**：那一项只作用于 Studio 自己工作流里的模型节点。
上面三个组件跑在各自的进程/客户端里，凭据和模型必须由配置文件给出，所以换模型只改这一处，界面不做选择器——
好处是同一条轨迹每次分析都在同一套设置下，两次结果才可比。

可选覆盖（一般不用动）：`LONGTRAJ_CONFIG`（配置文件路径）、`LONGTRAJ_PROFILE`（`profile`）、
`HARNESSFIX_HOME`、`ANALYZE_ARTIFACTS` / `ANALYZE_CACHE`（证据与缓存目录）、`ANALYZE_SOURCE` / `LONGTRAJ_SOURCE`（标记名）。

## 没动的地方

运行详情、回放与分支、Connected agents、OTLP 导入、数据集汇总表等既有功能保持上游行为：
本改动是新增模块（`localizer.py`、`analyzer.py`、`fixer.py`、`trace_links.py`、`tasks.py`、挂载脚本）
加两个面板和一个页面，`app.py` / `store.py` 只加端点与三张表（`diagnoses`、`fixes`、`harness_bindings`，
前者沿用历史拼写以免迁移旧库）。

修复到"给出改动"为止：不生成 patch、不落盘改源码、不跑 HarnessFix 的 audit / gate 阶段。
算子表也不加模板——真去改代码是 HarnessFix 后面几个阶段的事，这里复刻一遍只会得到一份两处都不认的补丁。
也不做 harness 指纹识别：提交哨兵、工具名这些特征能看出"像不像 mini-swe-agent"，却分不出原始版和修复版，
所以目录一律由人记录。
