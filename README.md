<p align="center"><img src="frontend/public/favicon.svg" width="68" alt=""></p>
<h1 align="center">TraceSpider · 源生·溯因</h1>
<p align="center">Find the step that first sent an AI agent off course.</p>
<p align="center"><a href="#quick-start">Quick start</a> · <a href="USER_GUIDE.md">中文指南</a> · <a href="docs/root-cause.md">根因分析</a> · <a href="#related-research">Related research</a></p>

TraceSpider is a local workbench for investigating failures in single-agent and multi-agent systems. Follow messages and tool calls across agents, inspect the evidence behind a diagnosis, and compare alternative executions on supported runtimes.

源生·溯因帮助你从一次错误答复回到最早引入问题的步骤。可以导入已有轨迹，沿依赖关系核对证据，也可以接入支持检查点的智能体，修改某一步后重放并比较结果。

## Quick start

Use **Python 3.11** and Git. The web UI is prebuilt. The demo runs without a model key or Node.js.

```bash
git clone https://github.com/Renzhia/TraceSpider.git
cd TraceSpider
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
tracespider studio --demo
```

On Windows, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell. See the [Chinese installation guide](USER_GUIDE.md).

Open [External traces](http://127.0.0.1:8100/#/traces), select **shipping-threshold**, then open **Steps**. The [synthetic example](demo-data/shipping.json) asks whether a $50 order qualifies for free shipping.

| Step | Evidence | What to check |
| --- | --- | --- |
| 2 · Policy | Free shipping on orders of $50 or more | The threshold is inclusive. |
| 3 · Calculator | `50 > 50` | The first mistake is the comparison. It should be `50 >= 50`. |
| 5 · Support | “This order does not qualify for free shipping.” | The final answer repeats the earlier error. |

The example includes a reference annotation. Model predictions are optional. Start without `--demo` for a separate workspace.

## Investigate your own runs

- **Import** OpenTelemetry JSON, Codex sessions, or message histories such as LongRCA. Install `python -m pip install -e ".[datasets]"` for Parquet files.
- **Inspect** numbered steps, tool results, and dependencies. After localization, the trace list scrolls to the predicted step while the page stays in place.
- **Diagnose** with optional model integrations. Follow the proposed cause through linked steps and review the evidence before acting on a repair suggestion.
- **Replay and compare** checkpoints with a [connected executor](docs/connected-executors.md). Imported traces support inspection only. See the [LangGraph SDK guide](docs/studio-executor-sdk.md) to connect your own agent.

### Optional model setup

From the repository root, install [LongTraj](https://github.com/Jenna-Ma/LongTraj-Attribution) for localization. For diagnosis and repair proposals, also place [HarnessFix](https://github.com/HarnessFix/HarnessFix) alongside TraceSpider.

```bash
git clone https://github.com/Jenna-Ma/LongTraj-Attribution.git ../LongTraj-Attribution
python -m pip install -e ../LongTraj-Attribution
git clone https://github.com/HarnessFix/HarnessFix.git ../HarnessFix
cp -n config.example.json config.json
```

Set `base_url`, `api_key`, and `model_name` in your local `config.json`. Use an OpenAI-compatible API base ending in `/v1`. Restart TraceSpider after installing dependencies. See [configuration and analysis details](docs/root-cause.md).

**Privacy.** The server listens on loopback and stores runs under `data/`. Model features can send trace contents and relevant source excerpts to the configured provider. Review and redact sensitive inputs first. Keep credentials, databases, and private runs out of commits and issue reports.

## Related research

The following work covers trajectory analysis, failure attribution, evaluation, skill evolution, and repair. These references provide research context. Feature availability is described above.

| | Paper | Publication / manuscript |
| --- | --- | --- |
| [1] | [A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement](https://arxiv.org/abs/2612.05702) | TSE 2026 |
| [2] | From Flat Logs to Dependency Graphs: Hierarchical Failure Attribution for LLM Multi-Agent Systems | [Related preprint · From Flat Logs to Causal Graphs](https://arxiv.org/abs/2602.23701) |
| [3] | [Seeing the Whole Elephant: A Benchmark for Failure Attribution in LLM-based Multi-Agent Systems](https://aclanthology.org/2026.acl-long.912/) | ACL 2026 · Main Conference |
| [4] | [VCE-Skill: Enhancing Skill Self-Evolution with Version-Change Experience](https://arxiv.org/abs/2608.16544) | AAAI 2027 |
| [5] | From Failed Agent Traces to Reliable Harnesses: Diagnosing and Fortifying Runtime Infrastructure Defects | [arXiv · From Failed Trajectories to Reliable LLM Agents](https://arxiv.org/abs/2606.06324) |
| [6] | [Diagnosis-Driven Automatic Repair for Agentic Workflow via Symbolic Inference](https://arxiv.org/abs/2607.02882) | arXiv |

## Development

The Python backend lives in `src/m1_local/studio/`, the executor SDK in `src/studio_executor/`, and the React UI in `frontend/`. Run these commands from the repository root with the virtual environment active.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
cd frontend
npm ci
npm run build
```

Commit the rebuilt `web/studio/` files with frontend changes so users can run the UI directly.

## Acknowledgments

TraceSpider builds on [ezan002/m1-local-lab](https://github.com/ezan002/m1-local-lab). We thank the upstream contributors for the execution, tracing, and replay infrastructure. LongTraj and HarnessFix are separate projects with their own terms.
