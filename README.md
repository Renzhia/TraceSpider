<p align="center"><img src="frontend/public/favicon.svg" width="68" alt=""></p>
<h1 align="center">TraceSpider</h1>
<p align="center">Find the step that first sent an AI agent off course.</p>
<p align="center"><a href="#quick-start">Quick start</a> · <a href="USER_GUIDE.md">简体中文</a> · <a href="docs/root-cause.md">Diagnosis guide</a> · <a href="#related-research">Related research</a></p>

TraceSpider is a local workbench for investigating failures in single-agent and multi-agent systems. Follow messages and tool calls across agents, inspect the evidence behind a diagnosis, and compare alternative executions on supported runtimes.

## Quick start

The default install includes trace inspection, LongTraj localization, HarnessFix analysis and repair suggestions. The demo runs without an API key or Node.js. With [uv](https://docs.astral.sh/uv/), run the following commands. The first launch prepares Python 3.11 and installs the locked dependencies.

```bash
git clone https://github.com/Renzhia/TraceSpider.git
cd TraceSpider
uv run --locked tracespider studio --demo
```

<details>
<summary>Alternative installation with Python 3.11 and pip</summary>

From the cloned directory, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
tracespider studio --demo
```

On Windows, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell. See the [installation guide (Chinese)](USER_GUIDE.md).

</details>

Open [External traces](http://127.0.0.1:8100/#/traces), select **shipping-threshold**, then open **Steps**. The [synthetic example](demo-data/shipping.json) asks whether a $50 order qualifies for free shipping.

| Step | Evidence | What to check |
| --- | --- | --- |
| 2 · Policy | Free shipping on orders of $50 or more | The threshold is inclusive. |
| 3 · Calculator | `50 > 50` | The first mistake is the comparison. It should be `50 >= 50`. |
| 5 · Support | “This order does not qualify for free shipping.” | The final answer repeats the earlier error. |

The example includes a reference annotation. Model predictions are optional. Start without `--demo` for a separate workspace.

## Investigate your own runs

- **Import** OpenTelemetry JSON, Codex sessions, or message histories such as LongRCA. For Parquet files, start with `uv run --extra datasets tracespider studio`.
- **Inspect** numbered steps, tool results, and dependencies. After localization, the trace list scrolls to the predicted step while the page stays in place.
- **Diagnose** with optional model integrations. Follow the proposed cause through linked steps and review the evidence before acting on a repair suggestion.
- **Replay and compare** checkpoints with a [connected executor](docs/connected-executors.md). Imported traces support inspection only. See the [LangGraph SDK guide](docs/studio-executor-sdk.md) to connect your own agent.

### Connect a model

LongTraj and HarnessFix are [built in](docs/components.md). To run live localization, analysis, and repair suggestions, stop the demo with Ctrl+C and run

```bash
uv run tracespider configure
uv run tracespider studio --demo
```

Enter your OpenAI-compatible endpoint, model name, and API key. The key is hidden during entry. The command preserves any existing `config.json`. With pip, omit `uv run`.

Open **External traces → shipping-threshold → Steps**. Select **Locate root cause step** and inspect the highlighted step. Run the analysis to follow its evidence chain. To propose a file-level change, bind the corresponding agent source directory. TraceSpider leaves the files unchanged.

**Privacy.** The server listens on loopback and stores runs under `data/`. Model features can send trace contents and relevant source excerpts to the configured provider. Review and redact sensitive inputs first. Keep credentials, databases, and private runs out of commits and issue reports.

## Optional components

Use the default install to analyze imported traces. Attach an already running executor over HTTP without installing its runtime locally. For local execution or additional formats, select the extras you need.

| Extra | What it adds | Example |
| --- | --- | --- |
| `agents` | Local LangGraph execution, checkpoints, replay and forks | `uv run --extra agents tracespider studio` |
| `browser` | Agents plus AutoGen WebSurfer and Playwright | `uv run --extra browser tracespider studio` |
| `phoenix` | Phoenix client and telemetry integration for a separate Phoenix server | `uv run --extra phoenix tracespider observe` |
| `datasets` | Parquet import via PyArrow | `uv run --extra datasets tracespider studio` |
| `all` | All four extras | `uv run --extra all tracespider studio` |

For browser tasks, install Chromium once with `uv run --extra browser playwright install chromium`. Repeat `--extra` to combine features. With pip, use e.g. `python -m pip install -e ".[agents,datasets]"`. Add `--demo` after `studio` to keep using the demo workspace. Live localization, diagnosis and file-level suggestions use the same model configuration in every installation.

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

Run the lightweight regression checks with `uv run --extra test pytest -q tests/studio/test_demo.py tests/studio/test_lightweight.py`.

The Python backend lives in `src/m1_local/studio/`, the executor SDK in `src/studio_executor/`, and the React UI in `frontend/`. Run these commands from the repository root with the virtual environment active.

```bash
python -m pip install -e ".[all,test]"
python -m pytest -q
cd frontend
npm ci
npm run build
```

Commit the rebuilt `web/studio/` files with frontend changes so users can run the UI directly.

## Acknowledgments

TraceSpider builds on [ezan002/m1-local-lab](https://github.com/ezan002/m1-local-lab). We thank the upstream contributors for the execution, tracing, and replay infrastructure. See [bundled research components](docs/components.md) for LongTraj and HarnessFix provenance.
