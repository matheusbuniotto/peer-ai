"""Schema v2: tokens stay null on a replay, and the error counts add up."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from peer_agent.evals import _summarize, load_suite, run_suite

REPLAY = "fixtures/recorded.jsonl"


def test_a_replay_validates_and_does_not_invent_a_cost(tmp_path):
    suite = [case for case in load_suite() if case.id == "srm-01"]
    run_suite(suite, replay=REPLAY, out=tmp_path)
    payload = json.loads((tmp_path / "results.json").read_text())
    schema = json.loads(Path("evals/results.schema.json").read_text())
    jsonschema.validate(payload, schema)

    assert payload["mode"] == "replay"
    assert payload["schema_version"] == 2
    for case in payload["cases"]:
        assert case["input_tokens"] is None
        assert case["output_tokens"] is None
        assert case["cost_usd"] is None
        assert case["latency_s"] >= 0
    for variant in payload["variants"]:
        if variant.get("pending"):
            assert variant["accuracy"] is None
            continue
        assert variant["tokens"]["input"] is None
        assert variant["tokens"]["missing_rows"] == len(
            [row for row in payload["cases"] if row["variant"] == variant["label"]]
        )
        assert variant["cost_usd"]["total"] is None
        label = variant["label"]
        rows = [row for row in payload["cases"] if row["variant"] == label]
        misses = sum(not row["correct"] for row in rows)
        assert sum(variant["errors"].values()) == misses


def _row(
    case_id: str,
    *,
    cost_usd: float | None,
    input_tokens: int | None,
    output_tokens: int | None,
    correct: bool = True,
    error: str | None = None,
) -> dict:
    return {
        "id": case_id,
        "flaw": "srm",
        "truth": "INVALID",
        "variant": "m (tools)",
        "model": "m",
        "trial": 0,
        "verdict": "INVALID" if correct else None,
        "correct": correct,
        "error": error,
        "srm_checked_before_lift": True,
        "latency_s": 1.0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
    }


def test_cost_per_case_mean_ignores_null_cost_failed_rows():
    rows = [
        _row("c1", cost_usd=0.02, input_tokens=100, output_tokens=50),
        _row("c2", cost_usd=0.04, input_tokens=200, output_tokens=100),
        _row(
            "c3",
            cost_usd=None,
            input_tokens=None,
            output_tokens=None,
            correct=False,
            error="crashed",
        ),
    ]
    summary = _summarize(rows, ["c1", "c2", "c3"], 1, "m (tools)", "m", True)
    assert summary["cost_usd"]["total"] == 0.06
    assert summary["cost_usd"]["per_case_mean"] == 0.03
    assert summary["cost_usd"]["missing_rows"] == 1


def test_cost_per_case_mean_is_none_when_no_rows_have_cost():
    rows = [
        _row("c1", cost_usd=None, input_tokens=None, output_tokens=None),
        _row("c2", cost_usd=None, input_tokens=None, output_tokens=None),
    ]
    summary = _summarize(rows, ["c1", "c2"], 1, "m (tools)", "m", True)
    assert summary["cost_usd"]["total"] is None
    assert summary["cost_usd"]["per_case_mean"] is None
    assert summary["cost_usd"]["missing_rows"] == 2
