<p align="center"><img src="frontend/public/favicon.svg" width="68" alt=""></p>
<h1 align="center">TraceSpider</h1>
<p align="center">An AI agent debugging workbench for trajectory analysis, failure attribution, root cause diagnosis, and repair guidance.</p>
<p align="center"><a href="#quick-start">Quick start</a> · <a href="USER_GUIDE.md">简体中文</a> · <a href="#related-research">Related research</a></p>

## Overview

When an agent gives a wrong answer, which decision first sent it off course? TraceSpider lets you follow a task across agents and tools, inspect the step a model identifies as the likely cause, and check that explanation against the original messages. With a connected agent, you can also change a decision and compare the resulting execution.

## Key Features

| Task | What you can do |
| --- | --- |
| Trace analysis | Import OpenTelemetry exports, Codex sessions or message histories such as LongRCA. Inspect numbered steps, tool results and timing. |
| Failure attribution | Use the bundled LongTraj engine to identify a candidate step. Check its prediction against the original messages and your own marks. |
| Root cause diagnosis | Explain a located step or let the model choose a step. Follow the evidence chain back to the trace. |
| Dependency graphs | Follow data and control links in the LongTraj graph saved during localization. Inspect the original messages behind each link. |
| Repair guidance | Review the direction suggested by HarnessFix. Bind a source directory to request a scoped change for review. |
| Agent debugging | Connect a LangGraph executor, pause and resume runs, replay a checkpoint, or fork with edits and compare outputs. |

## Quick Start

Install Git and [uv](https://docs.astral.sh/uv/). The first launch prepares Python 3.11 and the default dependencies. The UI is prebuilt. You can inspect the demo without an API key.

```bash
git clone https://github.com/Renzhia/TraceSpider.git
cd TraceSpider
uv run --locked tracespider studio --demo
```

Open [External traces](http://127.0.0.1:8100/#/traces). Omit `--demo` for your regular workspace. The two workspaces use separate local databases.

<details>
<summary>Install with Python 3.11 and pip</summary>

From the cloned directory, create and activate a virtual environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
tracespider studio --demo
```

On Windows use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two commands. In an activated environment, omit `uv run` from the examples below.
</details>

## Analyze Your First Trace

**The tests passed. Why did the patch still fail?** Open **swe_bench_pro__016 → Steps**. In this [250-step Ansible trace](demo-data/ansible-016.json), three agents try to prevent duplicate loop evaluation. Start at the end and work back to the decision that shaped the patch.

| Step | What to check |
| --- | --- |
| 249 · DiagnostAgent | The final report says all tests passed. Which behavior did the agents actually verify? |
| 231 · JudgeAgent | The reviewer confirms that delegation happens before loop processing. Was that the right place to resolve it? |
| 110 · ActionAgent | The edit resolves delegation in `TaskExecutor.run()`, before `_get_loop_items()`. This also affects callers that only enter `run()`. |
| 49 · DiagnostAgent | The handoff already specifies that order. The executor followed the plan. |

**Inspect the handoff without an API key.** Open **View Trace Flow**. Switch from **Overview** to **Focus**, enter `49` in **Step or action** and press Enter. Check both **S49 → S50** arrows. **Data flow** shows the plan passed to ActionAgent. **Control flow** shows what started its work. The [saved graph](demo-data/ansible-016-flow.json) contains 288 inferred links. Select a relationship and expand **Step excerpts** to compare the model’s explanation with both messages. Press Esc to return to the list.

**Try a live diagnosis.** [Connect a model](#model-configuration), return to **Steps** and select **Locate root cause step**. Only the step list scrolls to the prediction. **View Trace Flow** beside the result opens that step. For this handoff trace, LongTraj reuses the complete saved graph. If it is missing or incomplete, localization can make additional model requests to build it. Opening Trace Flow only reads saved results. Choose **Analyze step N** and follow the numbered evidence links. Does the explanation account for the difference between resolving delegation in `run()` and resolving it inside `_execute()`? The prediction may vary.

Review **Fix proposal** for guidance. On a forkable run, **Suggest checkpoint fork** proposes one state change. Review it before starting a separate run. For your own agent, bind its source directory to request a file-level suggestion. TraceSpider leaves the source files unchanged.

## Model Configuration

Open **Settings → Analysis model**. By default, LongTraj and HarnessFix share this configuration across failure attribution, diagnosis, flow inference and repair suggestions.

1. Enter the OpenAI-compatible **API base URL**, **Model** and **API key**. You can paste a URL ending in `/chat/completions`.
2. Select **Save model**. The next analysis uses these settings without a restart. Leave the key blank to keep it when changing models. A new base URL requires a key.
3. Optionally select **Test connection**. It sends one short chat request without trace data. Provider charges may apply.

TraceSpider stores the key in plain text in the local, Git-ignored `config.json`. Settings displays only whether a key is saved. If you set `LONGTRAJ_CONFIG` before starting the server, Settings reads and updates that file instead. Keep it private. For initial setup in a terminal, `uv run tracespider configure` creates a configuration without overwriting an existing file.

For most traces, **Analysis model** is the only setup you need. Under **Optional settings**, expand **Localization model** to change which model locates failures and builds Trace Flow. Choose **Same as analysis**, **Another model from the same provider** (reuses the analysis URL and key), or **Use workflow model** (uses the workflow provider and its server-side `OPENAI_API_KEY`). Select **Save localization**. The sidebar shows the active model and its source.

**Workflow model** controls workflows and OpenAI executors launched by TraceSpider. **Save workflow** updates that provider independently. Diagnosis, repairs and **Test connection** always use **Analysis model**.

**Privacy.** The server listens on loopback. Traces and analysis records are stored locally. Model requests can include messages, tool outputs and relevant source excerpts. Review sensitive data before sending it to a provider. Keep credentials, databases and private traces out of Git and issue reports.

## Optional Components

The default installation supports the analysis workflow above and HTTP connections to running executors.

| Extra | What it adds | Example |
| --- | --- | --- |
| `agents` | Local LangGraph execution, checkpoints, replay and forks | `uv run --extra agents tracespider studio` |
| `browser` | Agents plus AutoGen WebSurfer and Playwright | `uv run --extra browser tracespider studio` |
| `phoenix` | Phoenix client and telemetry integration for a separate Phoenix server | `uv run --extra phoenix tracespider observe` |
| `datasets` | Parquet import via PyArrow | `uv run --extra datasets tracespider studio` |
| `all` | All four extras | `uv run --extra all tracespider studio` |

For browser tasks, install Chromium once with `uv run --extra browser playwright install chromium`. Repeat `--extra` to combine features. With pip, use e.g. `python -m pip install -e ".[agents,datasets]"`. Add `--demo` after `studio` to keep using the demo workspace. Live localization, diagnosis and file-level suggestions use the same model configuration in every installation.

## Related Research

The survey [1] frames the workflow from attribution to improvement. Dependency modeling [2] and benchmark design [3] inform how to inspect links and compare predictions with labels. Skill evolution [4], harness diagnosis [5] and workflow repair [6] explore different ways to use failure evidence. TraceSpider includes selected HarnessFix components and leaves proposed edits for human review.

| | Paper | Publication / manuscript |
| --- | --- | --- |
| [1] | [A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement](https://arxiv.org/abs/2612.05702) | TSE 2026 |
| [2] | From Flat Logs to Dependency Graphs: Hierarchical Failure Attribution for LLM Multi-Agent Systems | [Related preprint · From Flat Logs to Causal Graphs](https://arxiv.org/abs/2602.23701) |
| [3] | [Seeing the Whole Elephant: A Benchmark for Failure Attribution in LLM-based Multi-Agent Systems](https://aclanthology.org/2026.acl-long.912/) | ACL 2026 · Main Conference |
| [4] | [VCE-Skill: Enhancing Skill Self-Evolution with Version-Change Experience](https://arxiv.org/abs/2608.16544) | AAAI 2027 |
| [5] | From Failed Agent Traces to Reliable Harnesses: Diagnosing and Fortifying Runtime Infrastructure Defects | [arXiv · From Failed Trajectories to Reliable LLM Agents](https://arxiv.org/abs/2606.06324) |
| [6] | [Diagnosis-Driven Automatic Repair for Agentic Workflow via Symbolic Inference](https://arxiv.org/abs/2607.02882) | arXiv |

## Documentation

| Guide | Contents |
| --- | --- |
| [User guide · 简体中文](USER_GUIDE.md) | Setup, trace import, annotations and troubleshooting |
| [Failure attribution](docs/root-cause.md) | Localization, diagnosis, dependency graphs and repair suggestions |
| [Connected agents](docs/connected-executors.md) | Launch, attach, replay, fork and compare |
| [Executor SDK](docs/studio-executor-sdk.md) | Expose a LangGraph agent over the local control protocol |

## Acknowledgments

TraceSpider builds on [ezan002/m1-local-lab](https://github.com/ezan002/m1-local-lab) for execution, tracing and replay. We thank its contributors and the research teams behind the bundled components.

- [LongTraj](https://github.com/Jenna-Ma/LongTraj-Attribution/tree/9555dea123e2e1ec2631188511832bb8a7562093/longtraj) provides localization and dependency tracing. TraceSpider adapts model requests, caching, evidence selection and LongRCA episode handling.
- [HarnessFix](https://github.com/HarnessFix/HarnessFix/tree/9167a0b9a58748c73b56c3ee04fdc3437ba0c56e/failure_analysis) provides HTIR compilation, evidence summaries, prompt sanitization and repair operators. TraceSpider adapts exception detection for tool output.
