# 源生-溯因使用说明

[English](README.md)

源生-溯因是一款本地运行的智能体轨迹分析工具。导入一次失败的运行记录，定位最早引入错误的步骤，沿着消息和工具调用核对原因，再查看修复建议。接入支持检查点的智能体后，还可以修改某一步，重放并对比两次运行。

## 1. 部署

### 1.1 先看一个完整示例

安装 [uv](https://docs.astral.sh/uv/) 和 Git 后运行以下命令。首次启动会准备 Python 3.11 和依赖。查看演示无需模型密钥。

```bash
git clone https://github.com/Renzhia/TraceSpider.git
cd TraceSpider
uv run --locked tracespider studio --demo
```

打开 [External traces](http://127.0.0.1:8100/#/traces)，选择运费示例，进入 **Steps**。第 2 步的规则包含 50 美元，第 3 步却用了严格大于。第 5 步的错误答复来自这一处判断。

首次使用 `--demo` 时，应用将合成示例导入 `data/studio-demo/`。以后启动时保留更改。去掉 `--demo` 即可使用独立的 `data/studio/`。模型定位与分析的配置见[根因指南](docs/root-cause.md)。

#### 开启自动定位

定位引擎 LongTraj 和分析模块 HarnessFix 已内置。按 Ctrl+C 停止演示，在仓库目录执行以下命令。

```bash
uv run tracespider configure
uv run tracespider studio --demo
```

按提示输入模型服务地址、模型名和密钥。已存在的 `config.json` 会保留。打开示例的 **Steps**，点击 **Locate root cause step**。定位完成后，左侧列表会自动选中预测步骤。查看分析时可以沿证据链逐步核对。绑定对应的智能体源码目录后，可以获得文件级修复建议。

服务只监听本机，轨迹保存在本地。模型功能会向所选服务发送轨迹内容，生成修复建议时也可能发送源码片段。请先检查并脱敏。

#### 使用已有的 Python 3.11 环境

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
tracespider studio --demo
```

Windows 下用 `py -3.11 -m venv .venv` 和 `.\.venv\Scripts\Activate.ps1`。激活虚拟环境后，以上命令中的 `uv run` 可省略。

### 1.2 按需安装

默认安装支持 JSON、JSONL、Codex 会话和 OpenTelemetry 轨迹，包含根因定位、分析和修复建议。接入已启动的外部智能体也可以使用默认安装。只有需要在本机启动智能体、读 Parquet 文件或使用其他扩展时才需要加装组件。

| 功能 | 启动命令 |
| --- | --- |
| 本地运行智能体、工作流、检查点重放与分支 | `uv run --extra agents tracespider studio` |
| 浏览器自动化，包含智能体运行环境 | `uv run --extra browser tracespider studio` |
| 连接独立的 Phoenix 服务查看历史轨迹 | `uv run --extra phoenix tracespider observe` |
| 导入 Parquet 文件 | `uv run --extra datasets tracespider studio` |
| 全部扩展 | `uv run --extra all tracespider studio` |

浏览器任务首次使用前执行 `uv run --extra browser playwright install chromium`。多个扩展可以重复写 `--extra`，使用 pip 时可执行 `python -m pip install -e ".[agents,datasets]"`。继续使用演示数据时，在 `studio` 后添加 `--demo`。

#### Windows 启动脚本

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\install.ps1   # 只需一次
.\scripts\start-studio.ps1                                                      # 自己的数据：data/studio/
.\scripts\start-studio.ps1 -Demo                                                # 演示数据
```

`install.ps1` 默认只安装轨迹分析所需的依赖。可按需加上 `-Agents`、`-Browser`、`-Phoenix`、`-Datasets`，或用 `-Full` 安装全部组件。Windows 脚本的浏览器选项会自动安装 Chromium，Phoenix 选项会额外创建独立的服务端环境。

### 1.3 为本地智能体配置模型（可选）

轨迹定位和分析的模型使用第 1.1 节中的 `tracespider configure` 配置。以下设置用于执行智能体。

- **OpenAI**：启动前设置 `OPENAI_API_KEY`（可选 `STUDIO_DEFAULT_MODEL`，默认 `gpt-4.1-mini`）。
- **本地 Ollama（免费，数据不出本机）**：安装 [Ollama](https://ollama.com) 并 `ollama pull qwen3:8b`，然后在启动智能体的
  终端里设置：

  ```powershell
  $env:OPENAI_BASE_URL = "http://localhost:11434/v1"
  $env:OPENAI_API_KEY  = "ollama"          # 占位值，Ollama 不校验
  $env:ORCHESTRATOR_MODEL = "qwen3:8b"
  $env:MODEL_TIMEOUT_SECONDS = "600"
  $env:RUN_TIMEOUT_SECONDS = "1800"
  ```

不设置 key 时，所有组件都可以用 **deterministic（确定性）** 模式运行：回答由脚本生成，界面上会标明，不算模型结果。

### 1.4 修改前端后重新打包

运行不需要 Node.js，打包好的界面已提交在 `web/studio/`。改了 `frontend/` 才需要：

```powershell
cd frontend; npm install; npm run build
```

---

## 2. 界面总览

左侧有三个入口：

| 页面 | 用途 |
|---|---|
| **Connected agents** | 接入并控制正在运行的智能体，查看它们的运行 |
| **External traces** | 导入或接收别处产生的运行记录（只读） |
| **Settings** | Studio 自带工作流使用的模型地址和默认模型（不影响接入的智能体） |

Workflows、Runs、Integrations 三个页面暂时隐藏（代码保留）。在浏览器控制台执行
`localStorage.setItem("studio.showHidden", "1")` 后刷新即可显示。

---

## 3. 接入智能体（Connected agents）

智能体在**自己的进程**里运行，并开一个本机 HTTP 端口；Studio 通过这个端口让它运行、读取检查点、fork 和 replay。
智能体的代码和数据库都留在它自己那边。

点 **Connect executor**，有两种方式：

- **The Studio starts it（launch）**：由 Studio 启动 M1。选端口和模型（Deterministic 离线可用），点 **Start executor**。
- **I start it myself（attach）**：自己先启动智能体，再填它的地址和启动时打印的 token。

常用的几个智能体：

| 智能体 | 启动命令 | Studio 里选择 |
|---|---|---|
| M1（离线） | Studio 直接启动 | M1 executor，模型 Deterministic |
| M1（真实模型） | 先按 1.3 设好环境变量，再运行 `python -m m1_local.studio.connectors.m1_legacy_host --port 8011 --data-dir data\studio\m1-qwen --model openai --otlp-endpoint http://127.0.0.1:8100/v1/traces --studio-url http://127.0.0.1:8100` | M1 executor，attach，`http://127.0.0.1:8011` |
| 示例客服智能体 | `python examples/langgraph_agent/support_agent.py --port 8020` | Any LangGraph agent，`http://127.0.0.1:8020` + 打印的 token |
| local-deep-researcher（第三方） | 用它自己的虚拟环境运行 `examples/third_party/local_deep_researcher_studio.py --repo <它的目录> --port 8030` | Any LangGraph agent，`http://127.0.0.1:8030` + token |

**接入你自己的 LangGraph 智能体**：图编译时带上 checkpointer，再用 `studio_executor` SDK 包一层，声明输入字段和
fork 时允许修改的字段。对方代码不用改。详见 [studio-executor-sdk.md](docs/studio-executor-sdk.md)，例子见
`examples/langgraph_agent/support_agent.py`。

**卡片显示 offline**：智能体没在运行，或重启时换了 token。用原来的 `STUDIO_EXECUTOR_TOKEN` 重启，或删掉卡片重新添加。

卡片上填写任务，点 **Run on executor** 开始一次运行；下方列出这个智能体的历史运行。

---

## 4. 查看一次运行

点进任一运行，顶部显示状态、模型类型（real model / deterministic）和分支（branches）。下面是几个标签页：

| 标签页 | 显示什么 | 怎么用 |
|---|---|---|
| **Graph** | 智能体的结构图。绿色是这次走过的节点，变淡的是没走到的，虚线是条件边 | 点节点看它的 span |
| **Timeline** | 每一步的开始时间和耗时 | 找最慢的一步 |
| **Spans** | 所有 span 的树（运行 → 节点 → 模型 / 工具调用） | 按名称、类型、状态筛选；右侧看输入、输出、属性 |
| **Steps** | 运行拆成消息级步骤（规则见下） | 顶部是统计和标注 / 标记的步骤；点一步看消息内容、推理（&lt;think&gt;），可跳回对应 span；可把某一步标记为定位结果 |
| **Checkpoints & fork** | 每一步结束时的完整状态 | 重放或分支，见第 5 节 |
| **Compare** | 两个相关运行逐节点对比 | 见第 5 节 |
| **Run input/output** | 整次运行的输入和最终输出 | |

**step 的定义（与 LongRCA / Who&When 的标注口径一致）**：一条消息是一步。智能体的一条消息（`<think>` 推理和它采取的动作合在一起）是一步，工具或环境返回的结果（例如 `Computer_terminal` 的输出）是下一步。路由判断、条件节点这类控制决策不是消息，不编号（在 span 对照表里标为 control）。

- **导入的数据集轨迹**（External traces 上传 LongRCA 的 `.json` / `.jsonl` / `.parquet`）：`history` 里每一条消息就是一步，编号直接用消息自己的 `step` 字段（step 0 是任务说明），所以定位方法输出的“step 25”与数据集、Studio 指向同一条消息。数据集自带的标注（`mistake_step`、`mistake_agent`、`mistake_reason`）显示为红色旗标。读取 `.parquet` 需要 `pip install pyarrow`（或 `pip install -e ".[datasets]"`）。
- **标记定位结果**：在 Steps 页选中一步，填写来源（如 `localization` 或方法名）和备注，点 **Mark step N**，显示为橙色旗标。批量导入时，在 External traces 页展开 **Import step marks**，上传 `[{"question_ID": "swe_bench_pro__012", "step": 21}, ...]` 形式的 JSON，填写标记名后点 **Import marks**（对应接口 `POST /api/marks/import`）。
- **查看定位结果**：点击 **Locate root cause step**。任务成功后，左侧列表自动滚动并选中根因步，页面停留在当前滚动位置，右侧显示该步的详情。
- **一次导入整个 benchmark 和定位结果**（命令行，Studio 需在运行）：先下载数据（需要 `pip install huggingface_hub`）：
  `python -c "from huggingface_hub import snapshot_download; snapshot_download('CLoud5-real/longrca-bench', repo_type='dataset', allow_patterns='data/full/*swe_bench_pro__*', local_dir='data/longrca')"`，
  再运行 `python scripts/import_trajectories.py data/longrca --marks 定位结果.json --source localization`。
- **Studio 自己记录的运行**：每次模型调用（智能体的一条消息）是一步，每次工具调用的结果是一步。一个节点 span 可以包含多步，例如 Researcher 节点：模型决定调用工具 → 工具返回结果 → 模型写结论，共 3 步；节点 span、chain 序列、同一调用的重复记录都不是步骤，Steps 页的 “How N spans became M steps” 对照表逐个说明。

结构图从哪来：接入的智能体，结构来自它运行时的 LangGraph 图对象，所以没走到的节点也会画出来；外部轨迹没有图对象，
结构由 span 的父子关系拼成，只包含实际执行过的部分。

---

## 5. 重放、分支与对比

在 **Checkpoints & fork** 里选一个检查点，例如 “#3 after Orchestrator”（Orchestrator 执行完之后的存档）：

- **Replay from here**：不改任何东西，从下一个节点继续跑。用来判断结果的变化是不是模型本身的随机性。
- **Fork with edits**：先改这一步产生的结果，再继续跑。

规则：在 “after X” 的检查点，**只能改 X 这一步写出的字段**。想改更早的节点，就去那个节点的检查点 fork。检查点之前的
节点不重跑，直接继承（Compare 里标为 inherited）。replay 和 fork 都生成一条新运行，原运行不变。

M1 在 after Orchestrator 可以改 `worker_instruction`（给下一个工作者的指令）和 `next_agent`（下一步交给谁），在
after Planner 可以改 `plan`。

**Compare** 的标记：

| 标记 | 含义 |
|---|---|
| inherited | 在分叉点之前，没有重跑 |
| same | 重跑了，结果相同 |
| differs | 重跑了，结果不同 |

建议同一个检查点同时做一次 fork 和一次 replay：只在 fork 里变、在 replay 里没变的部分，才更可能是修改带来的。

---

## 6. 导入外部运行记录（External traces）

页面上方是导入区，下方是已导入的列表。外部记录只能查看，不能 fork。

- **上传文件**：OTLP JSON 格式的 trace 文件（单个对象、数组，或一行一个）。
- **重新演示**：在轨迹对应行点击 **Delete** 并确认，删除这条记录及其保存的标记和分析。之后可以重新上传同一个文件。
- **Codex 会话**：直接上传 Codex 的会话文件，Studio 会自动识别并转换（会话 → 每一轮 → 模型调用 / 工具调用 / 文件修改）。
  系统提示词和账号信息不会导入。会话文件位置：
  - Windows：`%USERPROFILE%\.codex\sessions\<年>\<月>\<日>\rollout-*.jsonl`
  - macOS / Linux：`~/.codex/sessions/<年>/<月>/<日>/rollout-*.jsonl`
- **实时接收**：任何用 OpenTelemetry 埋点的程序，把 OTLP/HTTP 发到 `http://127.0.0.1:8100/v1/traces` 即可。例子：
  `python examples/external_agent/research_agent.py --topic "tool failures" --mode deterministic`
  （加 `--fail-tool` 可以看到报错的显示方式）。

某一步报错但整体跑完的运行，会显示灰色提示“运行完成，但有 N 步报错”，而不是失败。

---

## 7. 常见问题

| 问题 | 处理 |
|---|---|
| 启动时提示端口被占用 | 已有一个 Studio 在运行，或换端口：`--port 8101` |
| 页面没有样式 / 是旧界面 | `web/studio/` 里的文件不是同一次打包的：在 `frontend/` 下重新 `npm run build`，浏览器按 Ctrl+F5 |
| 接入的智能体卡片 offline | 智能体没启动或 token 变了，见第 3 节 |
| 新增的 fork 字段没出现 | 重启智能体后，Studio 也要重启一次（或刷新运行页） |
| 本地模型很慢 | qwen3:8b 跑一次 M1 约 6 分钟；把超时调大（1.3 的两个环境变量） |

更多技术说明：[connected-executors.md](docs/connected-executors.md)（接入原理与 fork 规则）、
[studio-executor-sdk.md](docs/studio-executor-sdk.md)（SDK）。
