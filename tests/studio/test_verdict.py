"""The verdict endpoint: which step, and why, in one payload for the platform that sent the trace."""
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from m1_local.studio.app import create_app

BASE = "http://127.0.0.1:8100"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path, port=8100), base_url=BASE) as c:
        c.headers["x-studio-csrf"] = c.get("/api/meta").json()["csrf_token"]
        yield c


def run_row(client, run_id="ext_verdict"):
    stamp = datetime.now(timezone.utc).isoformat()
    client.app.state.store.create_run(
        id=run_id, origin="external", status="completed", capabilities="{}",
        created_at=stamp, updated_at=stamp,
    )
    return run_id


def analysis(step=12, **overrides):
    result = {
        "responsible_step": step, "anchor_step": step, "mode": "anchored",
        "headline": "The prompt never bound the section names the deliverable must use.",
        "explanation": "Step 12 wrote the changelog without the required quote. "
                       "The prompt never defined the scope of the added section.",
        "affected_component": "system_prompt", "defect_class": "other",
        "evidence": [{"step": step, "what": "wrote the changelog"},
                     {"step": 11, "what": "read the upstream delivery"}],
    }
    result.update(overrides)
    return result


# The whole contract. Seven keys, and no confidence / severity / mode / defect_class: those were the
# model's own word with no criterion behind them, so they are kept in the record but never handed out.
# ``step_failure`` / ``root_cause`` are frozen names: the consumer predates the merge, and what they
# carry now is the headline and the explanation.
CONTRACT = {"run", "step", "component", "step_failure", "root_cause", "chain", "url"}


def test_a_located_step_is_reported_before_any_analysis(client):
    run = run_row(client)
    client.app.state.store.set_step_mark(run, 7, "located", "Root cause step 7")
    verdict = client.get(f"/api/runs/{run}/verdict").json()
    assert set(verdict) == CONTRACT
    # A step with no prose IS "located but not analysed"; no boolean has to say so.
    assert verdict["step"] == 7
    assert verdict["component"] is None
    assert verdict["step_failure"] == "" and verdict["root_cause"] == ""
    assert verdict["url"] == f"/#/runs/{run}"


def test_the_analysis_supplies_the_prose_and_the_step_behind_the_headline(client):
    run = run_row(client)
    client.app.state.store.set_step_mark(run, 7, "located", "Root cause step 7")
    client.app.state.store.save_analysis(run, "task-1", analysis())
    verdict = client.get(f"/api/runs/{run}/verdict").json()
    assert set(verdict) == CONTRACT
    # The analysis re-locates the step; its number wins over the earlier mark.
    assert verdict["step"] == 12
    assert verdict["component"] == "system_prompt"
    assert verdict["step_failure"].startswith("The prompt never bound the section names")
    assert verdict["root_cause"].startswith("Step 12 wrote the changelog")
    assert [item["step"] for item in verdict["chain"]] == [12, 11]


def test_an_old_two_block_row_still_fills_both_fields(client):
    """Rows written before the merge have ``step_failure`` + ``root_cause`` and no headline; the
    endpoint derives one instead of serving an empty first line."""
    run = run_row(client)
    client.app.state.store.save_analysis(run, "task-old", {
        "responsible_step": 4, "affected_component": "main_loop",
        "step_failure": "Step 4 retried the same command.",
        "root_cause": "The loop detector only counts identical commands. Retries with one changed "
                      "arg reset the counter.",
    })
    verdict = client.get(f"/api/runs/{run}/verdict").json()
    assert verdict["step"] == 4
    assert verdict["step_failure"] == "The loop detector only counts identical commands."
    assert verdict["root_cause"].startswith("Step 4 retried the same command.")


def test_fields_the_record_still_carries_are_not_served(client):
    # An old row (or a hand-written one) may contain everything the pre-cleanup payload returned.
    # The endpoint projects, it does not echo: a field nobody can check must not reach a reader.
    run = run_row(client)
    client.app.state.store.save_analysis(run, "task-3", analysis(
        confidence="high", severity="medium"))
    verdict = client.get(f"/api/runs/{run}/verdict").json()
    assert set(verdict) == CONTRACT
    assert "severity" not in verdict and "confidence" not in verdict


def test_the_chain_is_capped_so_the_panel_stays_a_panel(client):
    run = run_row(client)
    store = client.app.state.store
    store.save_analysis(run, "task-2", analysis(evidence=[{"step": n, "what": f"c{n}"} for n in range(1, 9)]))
    assert len(client.get(f"/api/runs/{run}/verdict").json()["chain"]) == 4


def test_an_unknown_run_is_a_404(client):
    assert client.get("/api/runs/ext_missing/verdict").status_code == 404
