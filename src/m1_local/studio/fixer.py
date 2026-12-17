"""Repair proposals for one analysed step (HarnessFix operator-registry bridge).

The analysis says *why* a step is wrong; this says *what would change it*. HarnessFix divides that
labour: the operator registry is a deterministic table (18 operator families, each with the defect
classes it answers, the metric it moves, the paths it may touch, static checks, rollback conditions
and an acceptance threshold), and only the writing of the concrete change needs a model. The panel
opens with the recommendation from the analysis. The registry constrains proposal generation.

Deliberately stops at prose: no patch, no diff, no plan/spec with several fixes. A proposal is one
change in one file at one symbol, the same way the analysis is one root cause at one step. Whether
the change works is HarnessFix's next stage (modify agent, diff audit, validation gate), which needs
a source checkout and a benchmark run; this bridge only carries the decision up to the reader.
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from . import analyzer, localizer
from .tasks import Registry

MODES = ("swe", "gaia", "appworld")   # the registry's path tables; which one applies comes from the run's binding
SOURCE = analyzer.SOURCE              # a proposal hangs off the analysis, not off a new localisation

_TASKS = Registry("fix_", "a fix proposal")
task_registry = _TASKS
TASKS = _TASKS.tasks
view = _TASKS.view
recent = _TASKS.recent

# Prompt budgets. The analysis needs the whole trajectory; a proposal needs the anchor neighbourhood
# and the operator's constraints, so the ceiling is roughly half.
MAX_ANALYSIS_CHARS = 6_000
MAX_OPERATOR_CHARS = 5_000
MAX_TARGETS_CHARS = 1_500
MAX_FILE_CHARS = 8_000           # the SWE harness config is ~7 KB; clipping it mid-file hides the key
MAX_FILES = 2
MAX_FOCUS_CHARS = analyzer.MAX_FOCUS_CHARS
MAX_STEPS_CHARS = 4_000
MAX_SUMMARY_CHARS = 8_000
MAX_HTIR_CHARS = 6_000
MAX_PROMPT_CHARS = 60_000
FIX_HTIR_STEP_LIMIT = 3           # the anchor neighbourhood only: the analysis already read the rest
MAX_PATHS = 8


# --------------------------------------------------------------------------- availability

def suggested_root() -> Path:
    """Where a mini-swe-agent checkout usually sits — offered to the reader to confirm, never assumed.

    An imported trace has no agent process behind it, so this path may have nothing to do with the run
    it is shown next to. It only becomes real once someone records it as the run's binding.
    """
    return Path(os.environ.get("HARNESSFIX_SWE_ROOT")
                or (analyzer.harnessfix_home() / "task_agent" / "mini-swe-agent"))


def _registry():
    """HarnessFix's operator table. Pure stdlib, so the card works without a model config."""
    return analyzer.harnessfix_import("operator_registry")


def operators_available() -> tuple[bool, str]:
    module, reason = _registry()
    return (module is not None), reason


def available() -> tuple[bool, str]:
    """Can a proposal be written here: the operator table, an LLM client and a model config."""
    ok, reason = operators_available()
    if not ok:
        return False, reason
    try:
        from ..longtraj.llm import LLM  # noqa: F401
    except Exception as exc:
        return False, f"longtraj.llm is not importable: {type(exc).__name__}: {exc}"
    path = localizer.config_path()
    if not path.is_file():
        return False, "Connect an analysis model in Settings."
    return True, ""


def _provenance(run: dict[str, Any]) -> str:
    """One sentence saying where this trace came from — the reason a binding is needed at all."""
    origin, integration = run.get("origin"), run.get("integration")
    if origin == "external":
        return f"imported trace (integration {integration or 'unknown'}): no agent process behind it"
    if origin == "connected":
        return "connected agent: Studio knows its graph, not where its code lives"
    return "executed by Studio itself: its workflow code is not a harness checkout"


def resolve(store: Any, run: dict[str, Any]) -> dict[str, Any]:
    """Which code directory a proposal for this run may edit — recorded, not inferred.

    Returns ``bound=False`` whenever nothing was recorded, the recorded path is gone, or the recorded
    mode is unknown. In that state the panel is allowed to say *which kind* of change answers this
    defect, and nothing else: the registry's whitelist is written against mini-swe-agent's tree, so
    naming files from it for some other agent would be a confident lie.
    """
    binding = store.harness(run["id"])
    state: dict[str, Any] = {"origin": run.get("origin"), "integration": run.get("integration"),
                             "modes": list(MODES), "suggested_root": str(suggested_root()) if suggested_root().is_dir() else "",
                             "mode": None, "root": None, "note": "", "bound": False}
    if not binding:
        return {**state, "because": f"{_provenance(run)} — bind a code directory to allow a concrete edit"}
    root = Path(str(binding.get("root") or ""))
    detail = {"mode": binding.get("mode"), "root": str(root), "note": binding.get("note") or ""}
    if binding.get("mode") not in MODES:
        return {**state, **detail, "because": f"bound mode {binding.get('mode')!r} is not one of {', '.join(MODES)}"}
    if not root.is_dir():
        return {**state, **detail, "because": f"the bound directory does not exist: {root}"}
    return {**state, **detail, "bound": True, "because": f"bound by hand to {root} ({binding.get('mode')})"}


def describe() -> dict[str, Any]:
    ok, reason = available()
    table_ok, table_reason = operators_available()
    module, _ = _registry()
    return {"available": ok, "operators_available": table_ok,
            "reason": reason or table_reason,
            "model": localizer._config_value("model_name") or localizer._config_value("model"),
            "max_tokens": localizer._config_value("max_tokens"),
            "modes": list(MODES), "suggested_root": str(suggested_root()) if suggested_root().is_dir() else "",
            "families": len(module.OPERATOR_FAMILIES) if module else 0,
            "defect_classes": len(module.DEFECT_CLASSES) if module else 0,
            "default_source": SOURCE}


# --------------------------------------------------------------------------- operator card

def operator_card(analysis: dict[str, Any], *, run_status: str = "failed",
                  harness: dict[str, Any] | None = None) -> dict[str, Any]:
    """The deterministic half: the operator family this defect belongs to and its constraints.

    Two clamps matter. The class is HarnessFix's vocabulary, not the analysis's (which says "other"
    when it is unsure), so an unknown class is inferred from the two prose blocks. The family is
    then recommended from ``defect_class`` + ``affected_component`` **only** — HarnessFix's own
    ``recommend_operator_family`` scores keyword hits over the whole record, where a stray "memory",
    "gate" or "limit" in the prose hijacks the answer — and the result has to be one of the families
    that actually target that class.

    Paths are only filled in when a harness is bound to the run (``resolve``). Without one the card
    still says which *kind* of change answers the defect; that part is registry knowledge, not a
    claim about files.
    """
    module, reason = _registry()
    if module is None:
        raise RuntimeError(reason)
    harness = harness or {"bound": False, "because": "no code directory is bound to this run"}
    headline = str(analysis.get("headline") or "")
    explanation = _explanation_of(analysis)
    record = {
        "defect_class": analysis.get("defect_class"),
        "affected_component": analysis.get("affected_component"),
        "failure_category": "unresolved" if run_status in {"failed", "completed"} else run_status,
        # HarnessFix's text helpers read these three keys, not the analysis's own ones. The
        # manifestation slot takes the headline: it is the sentence the class inference should
        # weight most, and inside a paragraph it would be buried mid-text.
        "failure_manifestation": headline[:1200],
        "failure_reason": (headline + "\n\n" + explanation).strip()[:1600],
        "agent_design_issue": explanation[:1600],
    }
    declared = module.normalize_defect_class(record["defect_class"])
    defect_class = declared or module.infer_defect_class(record)
    candidates = [family for family in module.OPERATOR_FAMILIES
                  if defect_class in module.OPERATOR_REGISTRY[family].target_defect_classes]
    recommended = module.recommend_operator_family({"defect_class": defect_class,
                                                    "affected_component": record["affected_component"]})
    family = recommended if recommended in candidates else (candidates[0] if candidates else None)
    card: dict[str, Any] = {
        "family": family,
        "confidence": "exact" if (family and recommended in candidates and declared) else ("inferred" if family else "none"),
        "defect_class": defect_class,
        "class_source": "analysis" if declared else "inferred",
        "analysis_defect_class": analysis.get("defect_class"),
        "affected_component": analysis.get("affected_component"),
        "candidates": candidates,
        "basis": _basis(declared, defect_class, family, recommended in candidates),
        "harness": harness,
        "mode": harness.get("mode"),
        "direction_only": not harness.get("bound"),
        "path_root": harness.get("root") or "",
        "allowed_paths": [],
    }
    if family is None:
        card["reason"] = f"no operator targets defect class {defect_class!r}"
        return card
    definition = module.OPERATOR_REGISTRY[family]
    card.update({
        "summary": definition.summary,
        "target_metrics": list(definition.target_metrics),
        "static_checks": list(definition.static_checks),
        "rollback_conditions": list(definition.rollback_conditions),
        "regression_risks": list(definition.regression_risks),
        "validation_thresholds": dict(definition.validation_thresholds),
    })
    if harness.get("bound"):
        card["allowed_paths"] = module.operator_allowed_paths(harness["mode"], family)
    else:
        card["path_note"] = ("no file is named: the operator's file list belongs to mini-swe-agent's "
                             "own directory, and this run has no code directory bound to it")
    return card


def _basis(declared: str | None, defect_class: str, family: str | None, exact: bool) -> str:
    """One line the reader can check: where the class came from and how the family was chosen."""
    source = f"analysis said {defect_class}" if declared else "text infers the class"
    if family is None:
        return f"{source}; no operator targets it"
    return f"{source} -> {family}" + ("" if exact else " (first operator for this class)")


def _explanation_of(analysis: dict[str, Any]) -> str:
    """The analysis paragraph, whatever shape the stored record has.

    Records written before ``step_failure``/``root_cause`` were merged into one block still carry the
    two, and the oldest carry HarnessFix's own names. The repair prompt should read one argument, so
    the fallbacks live here rather than in every caller.
    """
    text = str(analysis.get("explanation") or "").strip()
    if text:
        return text
    halves = [str(analysis.get(key) or "").strip() for key in ("step_failure", "root_cause")]
    if not any(halves):
        halves = [str(analysis.get(key) or "").strip()
                  for key in ("failure_reason", "agent_design_issue")]
    return "\n\n".join(half for half in halves if half)


def repair_direction(analysis: dict[str, Any]) -> str:
    """Read the suggested change in the analysis, including older saved formats."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+(?=[A-Z])|(?<=[。！？])",
                                                    _explanation_of(analysis)) if part.strip()]
    # Current analysis prompts reserve the final sentence for a suggested change.
    if analysis.get("explanation") and len(sentences) >= 3:
        return sentences[-1]
    for sentence in reversed(sentences):
        if re.search(r"\b(?:should|must|needs? to)\b|应当|应该|必须|需要", sentence, re.IGNORECASE):
            return sentence
    return ""


# --------------------------------------------------------------------------- targets

_PATH_RE = re.compile(r"[\w./-]+\.(?:py|yaml|yml|json|j2|toml|md)")


def path_candidates(steps: list[dict[str, Any]], anchor: int, card: dict[str, Any]) -> list[str]:
    """Allowed paths that the anchor neighbourhood actually mentions, most specific first.

    The operator's whitelist is what may be edited; this is where the evidence points inside it. With
    no hit the whole whitelist is returned — better than handing the model nothing to choose from.
    """
    allowed = [str(p) for p in (card.get("allowed_paths") or [])]
    if not allowed:
        return []
    seen: list[str] = []
    for step in steps:
        if abs(int(step.get("step") or 0) - anchor) > 2:
            continue
        for match in _PATH_RE.findall(analyzer._full_text(step)):
            tail = match.lstrip("./")
            hit = next((p for p in allowed if p == tail or p.endswith(tail) or tail.endswith(p)), None)
            if hit and hit not in seen:
                seen.append(hit)
    return (seen or allowed)[:MAX_PATHS]


def file_excerpts(card: dict[str, Any]) -> list[tuple[str, str]]:
    """The whitelisted files themselves, so the proposal can name a real key or symbol.

    Without this the model is asked to point at a symbol in a file it has never seen and can only
    answer "insufficient evidence" — which is what it did, correctly, on a config-only whitelist.
    Read-only, and only from inside the operator's own whitelist.
    """
    root = Path(card.get("path_root") or "")
    found: list[tuple[str, str]] = []
    for pattern in card.get("allowed_paths") or []:
        for relative in _expand(pattern):
            if "..." in relative or relative.startswith("/"):
                continue
            path = root / relative
            try:
                if not path.is_file():
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            found.append((relative, text[:MAX_FILE_CHARS]))
            if len(found) >= MAX_FILES:
                return found
    return found


def _expand(pattern: Any) -> list[str]:
    """``environments/{local,docker}.py`` is two files, not one."""
    text = str(pattern)
    if "{" not in text or "}" not in text:
        return [text]
    head, rest = text.split("{", 1)
    options, tail = rest.split("}", 1)
    return [head + option + tail for option in options.split(",")]


# --------------------------------------------------------------------------- prompt

SYSTEM = """You are a harness repair engineer. You get ONE root-cause analysis of one step of an
LLM-agent run, the HarnessFix repair operator that answers this kind of defect, and the whitelist of
paths that operator may touch. Propose the single change that would prevent this failure.

Hard rules:
- Exactly one change. If your sentence puts two designs on either side of an "or", you have not
  decided: pick the one the harness can enforce and drop the other.
- `target_file` must be copied verbatim from ALLOWED PATHS. Nothing outside that list exists for you.
- `target_symbol` must be a real symbol in that file. In code that is a function, a class or a
  module-level constant. In a YAML/JSON config it is the key path that holds the text (for example
  `instance_template`), because half the operators are allowed to edit nothing but config.
- The whitelisted files are quoted under ALLOWED FILE CONTENT when they could be read. Use what is
  actually in them: name a key that exists, quote the text you are changing.
- Prefer a change the harness enforces (a guard, a validator, a parser fix, a bounded loop) over one
  that relies on the model remembering an instruction.
- `behavior_delta` must be observable from outside the agent: what a reader of the trace sees before
  and after. `verification` must be one command or check that fails before the change and passes after.
- No patches, no diffs, no multi-file plans, no refactors, no new tests beyond that verification.
- If the evidence at this step does not show the mechanism the analysis claims, do not invent a fix:
  return {"insufficient_evidence": true, "why": "<what is missing>"}."""


def build_prompt(steps: list[dict[str, Any]], task_description: str, analysis: dict[str, Any],
                 card: dict[str, Any], summary: str, htir_text: str, anchor: int) -> str:
    """Evidence assembled in the order a repair decision is made: what was asked, what went wrong,
    which operator answers it, where inside the whitelist the evidence points, then the raw step."""
    def clip(text: str, limit: int) -> str:
        text = (text or "").strip()
        return text if len(text) <= limit else text[:limit - 40] + "\n... [truncated]"

    if not card.get("allowed_paths"):
        raise RuntimeError("no code directory is bound to this run: a proposal would have no file to name")

    parts: list[str] = []
    parts.append("## Task\n" + clip(task_description, MAX_ANALYSIS_CHARS))
    parts.append(clip(f"""## Root cause analysis — step {anchor} (settled; this is the premise)

decided by another method, not up for re-litigation. Do not propose a fix for a different step.

Conclusion (one sentence, already established):
{analysis.get('headline') or ''}

Explanation:
{_explanation_of(analysis)}

Classification: component {analysis.get('affected_component')} · defect {analysis.get('defect_class')}""", MAX_ANALYSIS_CHARS))

    allowed = "\n".join(f"  {card.get('path_root')}/{p}" for p in (card.get("allowed_paths") or [])) or "  (none)"
    operator = f"""## Repair operator — {card.get('family') or 'none'}

{card.get('summary') or card.get('reason') or ''}

Target defect class: {card.get('defect_class')}
Target metrics: {', '.join(card.get('target_metrics') or []) or '—'}
ALLOWED PATHS (verbatim, relative to the checkout root):
{allowed}
Static checks: {', '.join(card.get('static_checks') or []) or '—'}
Rollback if: {'; '.join(card.get('rollback_conditions') or []) or '—'}
Regression risks: {'; '.join(card.get('regression_risks') or []) or '—'}
Acceptance: {_thresholds_text(card)}"""
    parts.append(clip(operator, MAX_OPERATOR_CHARS))

    targets = path_candidates(steps, anchor, card)
    parts.append(clip("## Target candidates\nPaths from the whitelist that the evidence mentions "
                      "(choose one of these):\n" + ("\n".join(f"  {p}" for p in targets) or "  (none)"),
                      MAX_TARGETS_CHARS))

    excerpts = file_excerpts(card)
    if excerpts:
        body = "\n\n".join(f"### {relative}\n{text}" for relative, text in excerpts)
        parts.append(clip("## Allowed file content\n" + body, MAX_FILE_CHARS * MAX_FILES))
    parts.append(clip(f"## Evidence at step {anchor}\n" + analyzer._focus_block(steps, anchor), MAX_FOCUS_CHARS))
    parts.append(clip("## Steps\n" + analyzer._steps_excerpt(steps), MAX_STEPS_CHARS))
    if summary:
        parts.append(clip("## Trajectory summary\n" + summary, MAX_SUMMARY_CHARS))
    if htir_text:
        parts.append(clip(f"## HTIR around step {anchor}\n" + htir_text, MAX_HTIR_CHARS))
    parts.append("""## Your proposal

Return ONLY a JSON object:

{
  "target_file": "<verbatim from ALLOWED PATHS>",
  "target_symbol": "<function, class or module-level constant in that file; the key path in a config>",
  "change": "<≤60 words, imperative, one change, no 'or' between designs>",
  "behavior_delta": "<≤50 words: what an observer of the trace sees before vs after>",
  "verification": "<≤40 words: one command or check, fails before / passes after>",
  "risk_level": "<low | medium | high>",
  "risk_note": "<≤30 words: what else this could regress, or omit>"
}

If the evidence does not show the mechanism, return {"insufficient_evidence": true, "why": "<≤40 words>"}.""")
    return clip("\n\n".join(parts), MAX_PROMPT_CHARS)


def _thresholds_text(card: dict[str, Any]) -> str:
    thresholds = card.get("validation_thresholds") or {}
    if not thresholds:
        return "—"
    return (f"delta >= {thresholds.get('delta_min')} · "
            f"regressions <= {thresholds.get('max_regressions')} · "
            f"cost <= {thresholds.get('max_cost_ratio')}x")


# --------------------------------------------------------------------------- result

def normalize(result: dict[str, Any], analysis: dict[str, Any], card: dict[str, Any],
              analysis_task_id: str = "") -> dict[str, Any]:
    """Clamp the model's answer and keep the operator card next to it, so an old proposal still says
    which registry row it came from after the registry moves on."""
    anchor = analysis.get("responsible_step")
    head = {"anchor_step": int(anchor) if anchor is not None else None,
            "analysis_task_id": analysis_task_id, "mode": card.get("mode"), "operator": card}
    if result.get("insufficient_evidence"):
        return {**head, "status": "unknown", "why": str(result.get("why") or "")[:400]}
    target = _relative(result.get("target_file"), card)
    allowed = [str(p) for p in (card.get("allowed_paths") or [])]
    return {
        **head,
        "status": "ok",
        "target_file": target,
        "target_symbol": str(result.get("target_symbol") or "")[:200],
        "change": str(result.get("change") or "")[:600],
        "behavior_delta": str(result.get("behavior_delta") or "")[:400],
        "verification": str(result.get("verification") or "")[:400],
        "risk_level": _level(result.get("risk_level")),
        "risk_note": str(result.get("risk_note") or "")[:300],
        # Keep an out-of-whitelist path visible instead of rewriting it: a reader needs to see the
        # model leave the budget, which is exactly what the audit stage would reject.
        "outside_allowlist": bool(target) and target not in allowed,
    }


def _relative(value: Any, card: dict[str, Any]) -> str:
    text = str(value or "").strip().strip("`").strip()
    for prefix in (str(card.get("path_root") or ""), "./"):
        if prefix and text.startswith(prefix):
            text = text[len(prefix):]
    text = text.lstrip("/")
    # The model may quote a path with some directory in front of it; any whitelisted path that the
    # quote ends with is the same file, and saying so keeps a correct answer from looking out of bounds.
    for allowed in card.get("allowed_paths") or []:
        if text == allowed or text.endswith("/" + str(allowed)):
            return str(allowed)
    return text


def _level(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in {"low", "medium", "high"} else "medium"


# --------------------------------------------------------------------------- task

def start(store: Any, run_id: str, steps: list[dict[str, Any]], task_text: str,
          run_status: str = "failed", *, analysis_task_id: str = "", step: int | None = None,
          dry_run: bool = False, harness: dict[str, Any] | None = None) -> dict[str, Any]:
    """Start one proposal for the analysed step. It cannot move off that step: the fix follows the
    analysis the same way the analysis follows the localisation.

    Refuses when no code directory is bound: without one there is no file to name, nothing to read
    for symbols, and nothing to verify against — the card's direction is the whole answer."""
    ok, reason = available()
    if not ok:
        raise RuntimeError(reason)
    harness = harness or resolve(store, store.get_run(run_id) or {"id": run_id})
    if not harness.get("bound"):
        raise RuntimeError(f"{harness.get('because') or 'no code directory is bound to this run'} "
                           "— only the direction can be shown")
    records = store.analyses(run_id)
    if not records:
        raise RuntimeError("this run has no root-cause analysis yet — run the analysis first")
    record = next((r for r in reversed(records) if r["task_id"] == analysis_task_id), records[-1])
    analysis = record["result"]
    anchor = analysis.get("responsible_step")
    if anchor is None:
        raise RuntimeError("the stored analysis names no step")
    if step is not None and int(step) != int(anchor):
        raise RuntimeError(f"a fix stays on the analysed step ({anchor}); it does not re-locate")
    card = operator_card(analysis, run_status=run_status, harness=harness)
    task = _TASKS.start(run_id, model=localizer._config_value("model_name") or localizer._config_value("model"),
                        source=SOURCE, step=int(anchor), anchor_step=int(anchor), operator=card,
                        analysis_task_id=record["task_id"], proposal=None, dry_run=dry_run,
                        artifacts=None, usage={}, step_count=len(steps))
    args = (task, store, run_id, steps, task_text, run_status, dry_run, card, analysis, record["task_id"])
    threading.Thread(target=_run_task, args=args, name=f"fix-{task['id']}", daemon=True).start()
    return view(task["id"])


def _run_task(task: dict[str, Any], store: Any, run_id: str, steps: list[dict[str, Any]],
              task_text: str, run_status: str, dry_run: bool, card: dict[str, Any],
              analysis: dict[str, Any], analysis_task_id: str) -> None:
    try:
        from ..longtraj.llm import LLM
        started = time.time()
        artifacts = analyzer.export_artifacts(run_id, steps, task_text, run_status)
        anchor = int(analysis["responsible_step"])
        prompt = build_prompt(steps, task_text, analysis, card,
                              analyzer._trajectory_summary(Path(artifacts["traj_path"])),
                              analyzer._htir_projection(Path(artifacts["htir_path"]), step_limit=FIX_HTIR_STEP_LIMIT),
                              anchor)
        if dry_run:
            result = normalize({"target_file": (card.get("allowed_paths") or [""])[0],
                                "target_symbol": "dry_run", "change": "dry run",
                                "behavior_delta": "dry run", "verification": "dry run",
                                "risk_level": "low"}, analysis, card, analysis_task_id)
            usage: dict[str, Any] = {"dry_run": True}
        else:
            llm = LLM(config=str(localizer.config_path()), cache_dir=str(analyzer.CACHE_DIR))
            raw = llm.generate_obj(prompt, max_tokens=int(localizer._config_value("max_tokens") or 2048),
                                   system=SYSTEM)
            if not isinstance(raw, dict):
                raise ValueError("the model returned no usable proposal JSON")
            result = normalize(raw, analysis, card, analysis_task_id)
            usage = dict(getattr(llm, "usage", {}) or {})
        store.save_fix(run_id, task["id"], result)
        _TASKS.update(task, status="done", proposal=result, artifacts=artifacts, usage=usage,
                      duration_s=round(time.time() - started, 1), finished=time.time())
    except Exception as exc:
        _TASKS.update(task, status="failed", error=f"{type(exc).__name__}: {exc}"[:1000],
                      finished=time.time())
