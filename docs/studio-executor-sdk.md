# 用 TraceSpider SDK 接入 LangGraph 智能体

[接入与调试](connected-executors.md) · [完整客服示例](../examples/langgraph_agent/support_agent.py)

`studio_executor` 将已经编译的 LangGraph 图包装成本机 HTTP 执行器。智能体保留自己的进程、模型配置和检查点存储。TraceSpider 通过接口获取运行状态、提交输入并控制分支。

## 包装现有的图

在智能体使用的 Python 3.11 环境中，从 TraceSpider 仓库根目录运行 `python -m pip install -e ".[agents]"`。使用 uv 运行仓库示例的方式见[连接独立运行的智能体](connected-executors.md#连接独立运行的智能体)。

以下函数接收一个已经编译的客服图。图使用支持异步操作的检查点存储，输入状态包含 `question` 和 `trail`，分类节点写入 `category`，答复节点写入 `draft`。

```python
from pathlib import Path
from studio_executor import ForkField, StudioExecutor, serve_async


async def serve_support(graph):
    Path("data/support").mkdir(parents=True, exist_ok=True)
    executor = StudioExecutor(
        graph,
        name="Support answer agent",
        input_fields=[{"name": "question", "label": "Customer question", "default": ""}],
        make_input=lambda inputs: {"question": inputs["question"], "trail": []},
        fork_fields=[
            ForkField("category", "string", "Edit after classify"),
            ForkField("draft", "string", "Edit after draft"),
        ],
        node_types={"classify": "agent", "lookup": "tool"},
        registry_path=Path("data/support/runs.sqlite"),
    )
    await serve_async(executor, port=8020)
```

在检查点存储的生命周期内调用 `await serve_support(graph)`。同步入口可用 `serve(executor, port=8020)`。在 **Connected agents → Connect executor** 中选择通用 SDK 选项，填入服务地址和令牌。

## 状态与检查点

- `input_fields` 定义表单，`make_input` 将表单值转换为图的初始状态。可传入 `output` 函数选择最终返回的字段。
- `fork_fields` 只声明允许覆盖的顶层字段。可用类型为 `string`、`string_list`、`number`、`boolean` 和 `json`。累加列表或合并消息的 reducer 不具备替换语义，不能作为可编辑字段。
- 每个新运行使用独立的线程。分支与源运行共享线程，各自跟踪检查点。默认最多同时执行一个运行。
- 暂停发生在检查点提交之后。图内 `interrupt()` 也会暂停运行，可在恢复请求中传入 `value`。失败后可从最后提交的检查点重试。
- `registry_path` 保存运行登记信息。要在重启后继续执行，还需使用持久化的检查点存储，并保留原来的数据库路径。

## 本地控制协议

协议版本为 `studio-executor/1`，下表中的路径都以 `/studio/v1` 开头。服务仅监听 `127.0.0.1`。请求必须携带 `x-studio-executor-token`，服务会拒绝带浏览器 `Origin` 头的请求。未显式传入令牌时，服务读取 `STUDIO_EXECUTOR_TOKEN` 或生成临时令牌。自定义令牌至少需要 16 个字符。

| 方法与路径 | 用途 |
| --- | --- |
| `GET /health`、`GET /describe` | 检查连接，获取图结构、输入项和可编辑字段 |
| `GET /runs`、`GET /runs/{id}` | 列出运行或读取单次运行状态 |
| `POST /runs` | 提交 `{"inputs":{"question":"Can I get a refund?"}}`，获取 `run_id` |
| `GET /runs/{id}/history` | 按时间倒序读取检查点，`writes` 记录每个节点写入的字段 |
| `POST /runs/{id}/pause`、`POST /runs/{id}/resume` | 暂停或继续运行 |
| `POST /runs/{id}/fork` | 提交 `checkpoint_id` 和 `changes`，创建暂停的分支 |
| `POST /runs/{id}/replay` | 提交 `checkpoint_id`，不修改状态并启动分支 |

SDK 基于检查点提供执行记录。若需要模型调用层面的细节，可以另外向工作台的 `/v1/traces` 发送 OpenTelemetry 轨迹。
