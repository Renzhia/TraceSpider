# 源生-溯因使用指南

[English](README.md) · [失败归因](docs/root-cause.md) · [接入智能体](docs/connected-executors.md) · [开发者 SDK](docs/studio-executor-sdk.md)

源生-溯因（TraceSpider）是以**智能体轨迹分析与失败归因**为核心的调试工作台。你可以导入一条失败记录，找出哪个智能体在哪一步引入了错误，再沿消息和工具调用核对证据。有可运行的智能体时，还可以修改检查点状态，比较不同决策的结果。

## 第一次使用

安装 Git 和 [uv](https://docs.astral.sh/uv/)，在终端执行以下命令。首次启动会准备 Python 3.11 和依赖。前端已经打包，无需安装 Node.js。

```bash
git clone https://github.com/Renzhia/TraceSpider.git
cd TraceSpider
uv run --locked tracespider studio --demo
```

打开 [Trace Analysis](http://127.0.0.1:8100/#/traces)，选择 **swe_bench_pro__016 → Steps**。这条 Ansible 轨迹有 250 步。最后一步说测试全部通过，为什么补丁仍有问题？无需配置模型，就可以沿着消息和依赖图倒查。

1. 先看第 **249** 步的成功报告和第 **231** 步的评审。评审确认代码在循环前处理了委派，但这个执行位置是否合适？
2. 对照第 **110** 步的代码和第 **49** 步的交接。执行智能体按计划在 `TaskExecutor.run()` 里处理委派，这让只调用 `run()` 的路径也会执行这段逻辑。
3. 打开 **View Trace Flow**，从 **Overview** 切换到 **Focus**，在 **Step or action** 中输入 `49` 并回车。在 **Relationships** 中依次查看两条 **S49 → S50** 关系（按 Esc 返回列表），查看传递的方案（**Data flow**）和触发执行的交接（**Control flow**）。演示已载入 LongTraj 的 288 条关系。展开 **Step excerpts** 可核对原始消息。

![Trace Flow 展示第 49 步到第 50 步的方案传递与执行触发，右侧显示交接依据](docs/images/trace-handoff.png)

图中的根因标记来自一次已保存的定位结果。首次启动演示时可直接查看流图，配置模型并运行定位后才会显示自己的预测。

按 Ctrl+C 停止服务。保留 `--demo` 会继续使用 `data/studio-demo/`。启动时去掉它即可切换到独立的 `data/studio/`。若端口占用，可加 `--port 8101`，并把浏览器地址里的端口一并改为 8101。

## 导入自己的轨迹

1. 打开 **Trace Analysis → Import traces**，选择文件并点击 **Import file**。支持 OpenTelemetry 导出、Codex 会话、LongRCA 等消息轨迹。可以用[示例文件](demo-data/ansible-016.json)了解 JSON 结构。
2. 用任务内容或名称搜索记录，点击进入详情。**Graph** 查看执行结构，**Timeline** 查看时间线。缺少真实执行时间的记录显示导入时间（**Imported**），**Steps** 查看消息与工具结果，**Run input/output** 查看完整输入输出。
3. 需要实时接收时，展开 **Set up live traces**，将发送端的 OTLP/HTTP traces 地址设为 `http://127.0.0.1:8100/v1/traces`。也可以在 **Settings → Trace collection** 复制当前地址。

外部轨迹保留原始执行内容，可以标记和分析。只有连接支持检查点的执行器后，才能从检查点重放或分支。默认侧栏展示 **Trace Analysis**、**Agent Studio** 和 **Settings**。工作流编辑、运行列表、集成启动器和独立的 Spans 标签默认隐藏，日常分析无需开启。

## 定位、分析和修复建议

打开 **Settings → Analysis model**，LongTraj 定位与建图、根因分析和修复建议默认共用这一份配置。

1. 填写 **API base URL**、**Model** 和 **API key**。支持兼容 OpenAI 的服务，也可以直接粘贴以 `/chat/completions` 结尾的完整地址。
2. 点击 **Save model**，下次分析立即生效，无需重启。只换模型时可留空密钥框，沿用原密钥。更换服务地址时需重新输入密钥。
3. 可选的 **Test connection** 会发送一次简短的聊天请求，不包含轨迹，服务商可能收费。仅保存配置不会调用模型。

![Settings 中的分析模型配置，包括服务地址、模型名、密钥输入框和连接测试按钮](docs/images/settings.png)

密钥以明文保存在 Git 忽略的本地 `config.json` 中，界面只显示是否已保存。启动前若设置了 `LONGTRAJ_CONFIG`，界面会直接读写该文件，请妥善保管。首次配置也可使用 `uv run tracespider configure`，此命令会保留已有文件。

通常只需设置 **Analysis model**。如果希望 LongTraj 定位和建图使用其他模型，展开 **Optional settings → Localization model**，选择后点击 **Save localization**。

| 选项 | 定位和建图使用的配置 |
| --- | --- |
| **Same as analysis**（默认） | 沿用分析模型。更换分析模型后，定位也会随之更新 |
| **Another model from the same provider** | 单独填写模型名，沿用分析服务的地址和密钥 |
| **Use workflow model** | 使用工作流模型的地址、模型名和服务端的 `OPENAI_API_KEY` |

侧栏显示当前定位模型及其来源。根因分析、修复建议和 **Test connection** 始终使用 **Analysis model**。展开 **Workflow model** 可单独配置工作流和由工作台启动的 OpenAI 执行器。**Trace collection** 提供接收外部轨迹的 OTLP 地址。

在 **Steps** 点击 **Locate root cause step**，再点击 **Analyze step N**。没有定位结果时可以直接点击 **Analyze root cause**。定位完成后点击结果旁的 **View Trace Flow** 查看根因步附近的关系。缺少完整流图时，定位过程可能发起额外的建图请求。跟随分析中的步骤链接核对证据，在 **Fix proposal** 查看修复方向。详见[失败归因与根因分析](docs/root-cause.md)。

服务监听本机地址，轨迹保存在本地。调用模型时，消息、工具输出和相关源码片段可能发送到配置的服务。导入或绑定前请检查敏感内容，不要提交配置文件、运行数据库或私人轨迹。

## 管理标记与导入记录

- **单步标记**　在 **Steps** 选中一步，填写标记来源和可选备注，点击 **Mark step N**。使用相同来源选中该步，点击 **Remove mark** 即可移除。建议用独立的来源名区分人工判断和模型结果。
- **批量导入**　先导入对应的 LongRCA 轨迹，再展开 **Import step marks**。选择 JSON 数组文件，设置 **Mark as**，点击 **Import marks**。例如 `[{"question_ID":"case-01","step":15,"note":"检查工具返回值"}]`。编号必须与原记录一致。
- **删除与重导**　在 **Trace Analysis** 找到记录，点击 **Delete → Delete trace**。删除会清除当前工作区中这条轨迹及关联标记、分析和修复记录，保留原始输入文件。分析任务运行时需等它结束。删除后重启不会自动恢复。用 **Import file** 重新导入[轨迹](demo-data/ansible-016.json)后，点击 **Locate root cause step** 重新定位并建图。若只想离线演示，停止服务后运行 `uv run --locked tracespider studio --demo --data-dir data/demo-replay`，选用全新的目录即可加载示例及配套流图。

## 按需安装

默认版本包含 LongTraj 和 HarnessFix。下列组件只在对应场景需要。

| 场景 | 命令 |
| --- | --- |
| 本机运行智能体、重放和分支 | `uv run --extra agents tracespider studio` |
| 浏览器自动化，包含智能体运行环境 | `uv run --extra browser tracespider studio` |
| 连接独立的 Phoenix 服务查看历史轨迹 | `uv run --extra phoenix tracespider observe` |
| 读取 Parquet 文件 | `uv run --extra datasets tracespider studio` |
| 全部扩展 | `uv run --extra all tracespider studio` |

浏览器任务首次使用前运行 `uv run --extra browser playwright install chromium`。可以重复指定 `--extra` 组合功能。接入已经运行的执行器可使用默认安装，详见[接入智能体](docs/connected-executors.md)。

已有 Python 3.11 时也可使用 [pip 安装步骤](README.md#quick-start)。Windows PowerShell 可从仓库根目录执行 `.\scripts\install.ps1` 和 `.\scripts\start-studio.ps1 -Demo`。安装脚本支持 `-Agents`、`-Browser`、`-Phoenix`、`-Datasets` 和 `-Full`。其中浏览器选项会安装 Chromium，Phoenix 选项会额外准备独立服务端环境。
