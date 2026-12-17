# 在 TraceSpider 中接入和调试智能体

[使用指南](../USER_GUIDE.md) · [执行器 SDK](studio-executor-sdk.md)

如果只有一次失败的日志，直接使用 **External traces**。如果要验证“修改某一步后，后面的结果会不会变”，就需要一个能够继续执行、保存检查点的智能体。打开 **Connected agents**，选择适合自己的方式。

## 在本机运行内置智能体

在仓库目录启动带有智能体运行环境的工作台。

```bash
uv run --extra agents tracespider studio
```

1. 打开 [Connected agents](http://127.0.0.1:8100/#/connected)，点击 **Connect executor**。
2. 选择 **Built-in LangGraph Agent**，选择由 TraceSpider 启动，使用空闲端口，例如 8010。
3. 初次体验选择 **Deterministic**，无需模型密钥。点击 **Add connector**，然后在卡片上点击 **Start executor**。
4. 状态变为 **connected** 后填写任务，例如“编写一个检查 UUID 格式的函数”，点击 **Run on executor**。

选择 **Real model** 时，需在工作台进程的环境中设置 `OPENAI_API_KEY`。要指定服务地址和模型名，展开 **Settings → Optional settings → Workflow model**，点击 **Save workflow**，然后启动执行器。自行启动的执行器沿用自身配置。浏览器任务还需安装 Chromium，并使用 `--extra browser` 启动工作台，详见[按需安装](../USER_GUIDE.md#按需安装)。要停止由工作台启动的进程，点击 **Stop executor**。

## 连接独立运行的智能体

工作台的默认安装可以通过 HTTP 连接正在运行的执行器。智能体进程需要自己的依赖。以下命令在第二个终端从仓库根目录启动[客服示例](../examples/langgraph_agent/support_agent.py)，默认离线运行。

```bash
uv run --extra agents python examples/langgraph_agent/support_agent.py --port 8020
```

1. 在 **Connect executor** 中选择 **Any LangGraph agent wrapped with the studio-executor SDK**。
2. 复制终端显示的地址和令牌。**Agent URL** 填 `http://127.0.0.1:8020`，无需追加协议路径。若事先设置了 `STUDIO_EXECUTOR_TOKEN`，请填写该值。
3. 点击 **Add connector**，保留智能体进程。使用默认退款问题运行一次，或用 **Browse executor runs** 导入已有运行。

如果单独使用 `uv run --extra agents tracespider serve` 启动了内置执行器，应选择 **Built-in LangGraph Agent** 和自行启动选项，填入实际服务地址，默认是 `http://127.0.0.1:8000`。

## 用分支验证一个判断

打开客服示例的运行详情，进入 **Checkpoints & fork**，选择分类节点 `classify` 之后的检查点。

- **Replay from here** 从保存的状态继续运行，适合观察相同输入下的结果是否稳定。
- **Fork with edits** 可以把 `category` 从 `billing` 改成 `technical`。继续执行后，在 **Compare** 中查看检索到的知识和最终答复发生了什么变化。
- 只有当前步骤写入且执行器允许编辑的字段可以修改。若目标字段不可编辑，请选择产生它的检查点。终止检查点没有后续步骤可运行。

对比页中的 `inherited` 表示沿用原分支的状态，`same` 和 `differs` 表示对应节点输出相同或不同。重放会重新执行后续工具调用，涉及写文件、发送请求等操作时，应使用隔离的测试环境。

## 连接与数据

执行器离线时，先检查端口、进程和令牌。工作台可查看已保存的运行，读取实时检查点、暂停和继续等操作需要执行器在线。移除连接器会保留已经同步的运行记录。工作台令牌和运行内容保存在本地数据库中，请勿共享该数据库。
