<p align="center"><img src="frontend/public/favicon.svg" width="68" alt=""></p>
<h1 align="center">TraceSpider</h1>
<p align="center">An AI agent debugging workbench for trajectory analysis, failure attribution, root cause diagnosis, and repair guidance.</p>
<p align="center"><a href="#quick-start">Quick start</a> · <a href="#analyze-your-first-trace">Guided example</a> · <a href="#our-research">Our Research</a> · <a href="USER_GUIDE.md">简体中文</a></p>

## Overview

**Which decision sent an agent off course?** TraceSpider helps you trace a failure across agents and tools, inspect the original messages, and test a proposed fix.

![Trace Flow showing the plan and control passed from DiagnostAgent to ActionAgent at step 49](docs/images/trace-handoff.png)

## Key Features

| Feature | What you can do |
| --- | --- |
| Trace Analysis | Search steps, messages, and tool results in OpenTelemetry exports, Codex sessions, or agent histories. |
| Failure attribution | Locate a likely root cause with LongTraj and check its data and control dependencies in **Trace Flow**. |
| Repair guidance | Review the diagnosis and request a file-level proposal with HarnessFix when source code is available. |
| Agent Studio | Connect an executor, replay checkpoints, and compare runs after editing agent state. |

## Quick Start

With [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/) installed, run the demo **without an API key**.

```bash
git clone https://github.com/Renzhia/TraceSpider.git
cd TraceSpider
uv run --locked tracespider studio --demo
```

Open [Trace Analysis](http://127.0.0.1:8100/#/traces) and select **swe_bench_pro__016**. The first launch sets up Python 3.11 and dependencies. The UI, LongTraj, and HarnessFix are bundled.

For your own traces, omit `--demo` to open a separate workspace and choose **Import traces**.

<details>
<summary>Install with pip instead</summary>

In a Python 3.11 virtual environment, run these commands from the cloned repository.

```bash
python -m pip install -e .
tracespider studio --demo
```

</details>

## Analyze Your First Trace

**The tests passed. Why did the patch fail?** In this [250-step Ansible trace](demo-data/ansible-016.json), the reviewer verified that the code followed the plan. Check whether the plan itself was sound.

1. Open **View Trace Flow → Focus**, enter `49` in **Step or action**, and press Enter.
2. Inspect both **S49 → S50** links. One passes the plan to ActionAgent. The other triggers execution. Expand **Step excerpts** to read the handoff.
3. Return to **Steps**. Compare the plan at **49** with the edit at **110** and the review at **231**. Should delegation run for every caller of `run()` or only inside `_execute()`?

The demo includes a [saved graph](demo-data/ansible-016-flow.json). To generate your own prediction, [connect a model](#model-configuration), select **Locate root cause step**, then **Analyze step N**.

![Trace Analysis showing step 49 selected after localization, with the original handoff on the right](docs/images/root-cause-step.png)

*One localization run selected step 49. Your result may vary.*

## Model Configuration

In **Settings → Analysis model**, enter an OpenAI-compatible API base URL, model name, and API key. Select **Save model**, then optionally **Test connection**. Changes apply immediately.

The key is stored locally in plain text in the Git-ignored `config.json`, or in the file specified by `LONGTRAJ_CONFIG`. Live requests may send trace content and source excerpts to your provider and incur charges. Viewing a saved graph makes no model requests.

## Optional Components

The default install supports trace analysis and remote executors. Add extras as needed.

| Extra | Adds |
| --- | --- |
| `agents` | Local LangGraph execution, replay, and forks |
| `browser` | Browser automation with WebSurfer and Playwright |
| `phoenix` | Integration with a separate Phoenix server |
| `datasets` | Parquet import |
| `all` | All four extras |

For example, run `uv run --extra agents tracespider studio`. Browser tasks also require `uv run --extra browser playwright install chromium`.

## Our Research

TraceSpider grew out of our team’s research on agent trajectories [1] and failure attribution [2, 3]. In our work on agent skills [4], runtime infrastructure [5], and workflows [6], we explore how to turn a diagnosis into a repair.

| | Paper | Publication / manuscript |
| --- | --- | --- |
| [1] | [A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement](https://arxiv.org/abs/2612.05702) | TSE 2026 |
| [2] | [From Flat Logs to Dependency Graphs: Hierarchical Failure Attribution for LLM Multi-Agent Systems](https://arxiv.org/abs/2602.23701) | TSE 2026 |
| [3] | [Seeing the Whole Elephant: A Benchmark for Failure Attribution in LLM-based Multi-Agent Systems](https://aclanthology.org/2026.acl-long.912/) | ACL 2026 · Main Conference |
| [4] | [VCE-Skill: Enhancing Skill Self-Evolution with Version-Change Experience](https://arxiv.org/abs/2608.16544) | AAAI 2027 |
| [5] | [From Failed Agent Traces to Reliable Harnesses: Diagnosing and Fortifying Runtime Infrastructure Defects](https://arxiv.org/abs/2606.06324) | arXiv |
| [6] | [Diagnosis-Driven Automatic Repair for Agentic Workflow via Symbolic Inference](https://arxiv.org/abs/2607.02882) | arXiv |

## Documentation

| Guide | Contents |
| --- | --- |
| [User guide · 简体中文](USER_GUIDE.md) | Setup, trace import, annotations and troubleshooting |
| [Failure attribution](docs/root-cause.md) | Localization, diagnosis, dependency graphs and repair suggestions |
| [Agent Studio](docs/connected-executors.md) | Launch, attach, replay, fork and compare |
| [Executor SDK](docs/studio-executor-sdk.md) | Expose a LangGraph agent over the local control protocol |

## Acknowledgments

TraceSpider uses [LongTraj](https://github.com/Jenna-Ma/LongTraj-Attribution/tree/9555dea123e2e1ec2631188511832bb8a7562093/longtraj) for failure localization and dependency tracing, and [HarnessFix](https://github.com/HarnessFix/HarnessFix/tree/9167a0b9a58748c73b56c3ee04fdc3437ba0c56e/failure_analysis) for diagnosis and repair guidance.
