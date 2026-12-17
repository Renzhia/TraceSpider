<p align="center"><img src="frontend/public/favicon.svg" width="68" alt=""></p>
<h1 align="center">TraceSpider</h1>
<p align="center">An AI agent debugging workbench for trajectory analysis, failure attribution, root cause diagnosis, and repair guidance.</p>
<p align="center"><a href="#quick-start">Quick start</a> · <a href="#analyze-your-first-trace">Guided example</a> · <a href="#related-research">Research</a> · <a href="USER_GUIDE.md">简体中文</a></p>

## Overview

**Which decision sent an agent off course?** TraceSpider helps you work backward from a failed outcome to the plan, tool call, or handoff that shaped it. Follow the links between steps, read the original messages, and check the model’s explanation against what actually happened.

![Trace Flow focused on step 49 with separate data and control links to step 50 and the delegation plan selected](docs/images/trace-handoff.png)

*One handoff, two links. At step 49, DiagnostAgent passes a plan to ActionAgent and triggers its next action. The inspector explains the selected link.*

## Key Features

| Task | How TraceSpider helps |
| --- | --- |
| Inspect a trace | Open **Trace Analysis** to import OpenTelemetry exports, Codex sessions, or message histories. Search steps and inspect tool results alongside agent messages. |
| Locate a failure | LongTraj identifies a candidate root cause and selects the step in the trace. Add your own marks to compare hypotheses. |
| Check the evidence | **Trace Flow** shows how data and control move between steps. Follow the numbered links in a diagnosis back to the original messages. |
| Review a repair | Read the suggested change in **Fix proposal**. Bind your agent’s source directory for a file-level proposal when a HarnessFix rule applies. |
| Test a hypothesis | In **Agent Studio**, connect a compatible executor, replay a checkpoint, or edit state in a new branch and compare outcomes. |

## Quick Start

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/). The demo includes a 250-step trace and a saved LongTraj graph. **No API key is needed to explore them.**

```bash
git clone https://github.com/Renzhia/TraceSpider.git
cd TraceSpider
uv run --locked tracespider studio --demo
```

Open [Trace Analysis](http://127.0.0.1:8100/#/traces) and select **swe_bench_pro__016**. The first launch sets up Python 3.11 and the default dependencies. TraceSpider includes the prebuilt UI, LongTraj, and HarnessFix.

**Bring your own trace.** Omit `--demo` to use a separate workspace. Under **Import traces**, choose a file and select **Import file**. The [example JSON](demo-data/ansible-016.json) shows the message history format.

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

### Follow the handoff without an API key

The agents were asked to prevent Ansible from evaluating a loop twice. The final report says the tests passed, yet the patch failed its evaluation. **Where did the agents decide when to resolve delegation?**

1. Open **View Trace Flow**. **Overview** shows the [saved graph](demo-data/ansible-016-flow.json) with 98 control links and 190 data links.
2. Switch to **Focus**, enter `49` in **Step or action**, and press Enter.
3. In **Relationships**, inspect both **S49 → S50** links. **Data flow** shows what the executor received. **Control flow** shows what started its work. Expand **Step excerpts** to read both messages. Press Esc to return to the list.

Choose **Back to run → Steps** and compare the plan with the edit and the review.

| Step | Evidence in the trace |
| --- | --- |
| **49** · DiagnostAgent | The plan specifies resolving delegation in `TaskExecutor.run()` before `_get_loop_items()`. |
| **110** · ActionAgent | The code implements that order. Even callers that only enter `run()` can now trigger delegation logic. |
| **231** · JudgeAgent | The reviewer verifies that delegation happens before loop processing. |
| **249** · DiagnostAgent | The final message reports that all tests passed. |

The review confirmed that the code followed the plan. The remaining question is whether delegation should run for every caller of `run()` or only inside `_execute()`. That question takes the investigation back to the handoff at step 49.

### Run a live diagnosis

After [connecting a model](#model-configuration), select **Locate root cause step** in **Steps**. The step list scrolls to the prediction while the page stays in place. Select **Analyze step N**, then follow the **Root-cause chain** to check which messages support the explanation.

![Trace Analysis with step 49 selected in the list and the DiagnostAgent handoff open in the detail pane](docs/images/root-cause-step.png)

*Step 49 is a saved prediction from one run. The fresh demo includes the graph but starts without a prediction. Your model may select a different step.*

Review **Fix proposal** for a repair direction. Source files stay unchanged. On runs with editable checkpoints, **Suggest checkpoint fork** lets you review a proposed state change before starting a separate run.

## Model Configuration

Open **Settings → Analysis model**. One configuration covers localization, Trace Flow, diagnosis, and repair guidance by default.

1. Enter the OpenAI-compatible **API base URL**, **Model**, and **API key**. A URL ending in `/chat/completions` also works.
2. Select **Save model**. Changes apply to the next request. Leave the key blank to keep it when changing models. A new base URL requires a key.
3. Optionally select **Test connection**. It sends one short message without trace data. Provider charges may apply.

**Privacy and cost.** The server listens on loopback. Viewing a saved graph makes no model requests. Live analysis may send messages, tool output, or source excerpts to your provider. If a handoff trace lacks a complete graph, localization may make extra requests to build one.

<details>
<summary>Credential storage, CLI setup, and model overrides</summary>

TraceSpider stores the key in plain text in the local, Git-ignored `config.json`. Settings shows only whether a key is saved. To use a different file, set `LONGTRAJ_CONFIG` before starting the server. Keep that file private. For first-time setup in a terminal, `uv run tracespider configure` preserves an existing configuration.

Under **Optional settings**, expand **Localization model** to choose which model locates failures and builds Trace Flow. Use the analysis model, another model from the same provider, or the workflow model. Select **Save localization**. The sidebar shows the active choice.

**Workflow model** uses the server’s `OPENAI_API_KEY` for workflows and OpenAI executors launched by TraceSpider. **Save workflow** updates that provider independently. Diagnosis, repairs, and **Test connection** always use **Analysis model**.

</details>

## Optional Components

The default installation supports the analysis workflow above and HTTP connections to running executors.

| Extra | What it adds | Example |
| --- | --- | --- |
| `agents` | Local LangGraph execution, checkpoints, replay and forks | `uv run --extra agents tracespider studio` |
| `browser` | Agents plus AutoGen WebSurfer and Playwright | `uv run --extra browser tracespider studio` |
| `phoenix` | Phoenix client and telemetry integration for a separate Phoenix server | `uv run --extra phoenix tracespider observe` |
| `datasets` | Parquet import via PyArrow | `uv run --extra datasets tracespider studio` |
| `all` | All four extras | `uv run --extra all tracespider studio` |

For browser tasks, install Chromium once with `uv run --extra browser playwright install chromium`. Repeat `--extra` to combine features. With pip, use e.g. `python -m pip install -e ".[agents,datasets]"`. Add `--demo` after `studio` to keep using the demo workspace.

## Related Research

TraceSpider connects the two stages covered in the survey [1]. Dependency analysis [2] and attribution benchmarks [3] inform how we trace a failure to earlier decisions. Research on skill evolution [4], harness reliability [5], and workflow repair [6] explores what to change once a cause has been identified.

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
| [Agent Studio](docs/connected-executors.md) | Launch, attach, replay, fork and compare |
| [Executor SDK](docs/studio-executor-sdk.md) | Expose a LangGraph agent over the local control protocol |

## Acknowledgments

TraceSpider builds on [ezan002/m1-local-lab](https://github.com/ezan002/m1-local-lab) for execution, tracing and replay. We thank its contributors and the research teams behind the bundled components.

- [LongTraj](https://github.com/Jenna-Ma/LongTraj-Attribution/tree/9555dea123e2e1ec2631188511832bb8a7562093/longtraj) provides localization and dependency tracing. TraceSpider adapts model requests, caching, evidence selection and LongRCA episode handling.
- [HarnessFix](https://github.com/HarnessFix/HarnessFix/tree/9167a0b9a58748c73b56c3ee04fdc3437ba0c56e/failure_analysis) provides HTIR compilation, evidence summaries, prompt sanitization and repair operators. TraceSpider adapts exception detection for tool output.
