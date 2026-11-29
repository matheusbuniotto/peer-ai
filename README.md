# peer-ai

**A skeptical A/B-test reviewer & experiment designer:** a `pydantic-ai` agent backed by a deterministic statistics toolbox, runtime numeric-provenance enforcement, and statistically gated evals with DuckDB/BigQuery-ready Parquet telemetry.

```text
Experiment Parquet / Brief
          │
          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  pydantic-ai Agent (CLI · Web Chat · MCP Server)                        │
│                                                                         │
│  1. Deterministic Stats Toolbox (tea-tasting + stats.py)                │
│     SRM · CUPED · TOST · Lan-DeMets OBF · Cochran Q · Novelty ·         │
│     Seeded Bootstrap · Beta-Binomial Bayes · Gelman-Carlin Type M/S     │
│                                                                         │
│  2. Output Guardrails (agent.py)                                        │
│     • _cite_the_toolbox: retries or redacts any uncomputed number       │
│     • _srm_broken: redacts reported figures when SRM fails              │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
          ┌─────────────────────┴─────────────────────┐
          ▼                                           ▼
┌───────────────────────────────────┐   ┌─────────────────────────────────┐
│  Statistical Eval Gates (evals.py)│   │  Telemetry & Warehouse Layer    │
│  • Replay gate (exact harness)    │   │  • results/*/cases.parquet      │
│  • Live gate: Wilson 95% CI,      │   │  • analysis/eval_queries.sql    │
│    pass^k, case-clustered         │   │    (DuckDB + BigQuery standard) │
│    bootstrap, paired McNemar      │   │  • OpenTelemetry / Logfire      │
└───────────────────────────────────┘   └─────────────────────────────────┘
```

## Example: catching a broken split (SRM)

Real trajectory from `fixtures/recorded.jsonl` (`srm-01`, `openai/gpt-6-luna`):

```text
$ peer review fixtures/srm-01.parquet
[tool] check_srm({'ratio': 1.0, 'control': False, 'alpha': 0.001, 'by': ()})
       -> SRMResult(mismatch=True, p_value=1.875e-68,
                    counts=(('False', 24990), ('True', 21230)), strata=())

VERDICT: INVALID
VERDICT: INVALID — the treatment allocation does not match the registered split.
The split is broken, so the experiment’s results are not trustworthy.
```

Without tools, the same model outputs `VERDICT: INCONCLUSIVE` (missing the SRM completely). Even if a model with tools tries to quote a lift after a failed `check_srm`, `_srm_broken` deterministically redacts every numeric figure in the final answer.

## Quickstart (offline, no API key required)

Requires Python 3.14+ and `uv`.

```bash
uv sync
uv run peer eval --gate replay
uv run peer demo
uv run pytest -m "not live and not docker and not slow"
```

`make demo` runs the same offline demo. `make sql` runs `analysis/eval_queries.sql` in DuckDB over `results/*/cases.parquet`. To browse the static eval report locally, serve `web/` with `python -m http.server -d web 8000`.

## Results

**Pending re-promotion:** the table below is from the **2026-10-16** live run on the **previous** case set (before the `peeking` / `sequential` split and related harness changes). It is kept for history until `uv run peer baseline promote` on a fresh Luna run. `uv run peer report --write-readme` renders the table; do not edit the numbers by hand.

<!-- results:start -->

| Variant | Accuracy (95% Wilson CI) | pass^3 | False ship | False block | Cost/case | p50 latency | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| openai/gpt-6-luna (tools) | 41.8% (28.1%–53.2%) | 38.2% | 24.2% | 2.4% | — | 19.73s | 55 |
| openai/gpt-6-luna (python-only) | _pending live run_ | — | — | — | — | — | — |

McNemar `openai/gpt-6-luna (tools)` vs `openai/gpt-6-luna (python-only)`: pending live run. Recorded replay scores the tools arm only; `fixtures/recorded.jsonl` still holds legacy `(no tools)` turns and is not relabeled as python-only.

Source: [`results/2026-10-16T01-06-57Z_openai-gpt-6-luna_1264920/results.json`](results/2026-10-16T01-06-57Z_openai-gpt-6-luna_1264920/results.json).

Model `openai/gpt-6-luna`, run `2026-10-16T01-06-57Z_openai-gpt-6-luna_1264920`, 2026-10-16, git `1264920`.

<!-- results:end -->

## How the review works

The agent calls tools instead of inventing a p-value. SRM (binomial sample-ratio test) and CUPED are computed by `tea-tasting`; `stats.py` adds unit-of-analysis collapse, TOST, segment heterogeneity (Cochran Q), novelty trend, sequential boundaries, covariate health checks, seeded bootstrap, Beta–Binomial Bayesian checks, and a Gelman–Carlin Type M/S audit (from [`ab-test-analytics`](https://github.com/matheusbuniotto/ab-test-analytics)).

`sequential` defaults to Lan-DeMets O'Brien-Fleming spending. `method="bonferroni"` is the older rule: compare the final p-value with `alpha / looks`. That is a correction, not an alpha-spending design.

- **Peeking (`peeking-01..05`):** planted optional stopping with true lift 0 — the simulator keeps the first day `d >= 3` with `p < 0.05`. Truth is `INVALID` (optional-stopping artifact). The review prompt is neutral; the agent must infer an interim look from the data and prereg horizon.
- **Sequential (`peeking-06..10`, flaw `sequential`):** same daily data shape but a pre-registered group-sequential plan (`looks = days`). Labels come from `sequential` plus the primary metric — e.g. `SHIP` only when the OBF boundary is crossed and the primary is significantly positive. Seeds **36** and **56** are `INCONCLUSIVE` because the fixed-horizon test is significant while the planned boundary is not crossed.
- **Outliers (`outliers-01..05`):** true lift 0 (`NO_EFFECT`); a `SHIP` on a distorted CUPED covariate is a false ship.

Verdicts are `NO_EFFECT`, `INCONCLUSIVE`, `INVALID`, `SHIP`, and `EXTEND`.

## Layout

```text
src/peer_agent/
  agent.py              tool loop, _cite_the_toolbox validator, SRM redaction, usage/latency
  evals.py              suite runner, results schema v2, replay and live gates
  scoring.py            Wilson, pass^k, McNemar, case-clustered bootstrap, error taxonomy
  stats.py              SRM, CUPED, TOST, segments, novelty, sequential, bootstrap, Bayes, Type M/S
  sim.py                planted flaws, including the peeking stopping rule
  mcp.py                stdio MCP server exposing all analysis/design tools + peer://protocol
  report.py             README table and error report
  demo.py               one-command offline demo
  export_braintrust.py  optional Braintrust experiment exporter
  cli.py                review, design, chat, web, mcp, eval, report, demo, compare, export
  skills/               review and design protocols loaded by the agent
web/                    static eval report viewer reading results.json
evals/                  suite.yaml, baseline.json, results.schema.json, pricing.yaml
results/                committed run (results.json, cases.parquet, LATEST)
analysis/               standard SQL (DuckDB / BigQuery) over cases.parquet
fixtures/               sample.parquet and the recorded replay
```

## Commands

```bash
uv run peer review fixtures/sample.parquet -o /tmp/review.md  # needs LLM_API_KEY
uv run peer design "ship a 5% conversion lift in 14 days"  # needs LLM_API_KEY
uv run peer eval --replay fixtures/recorded.jsonl --gate replay
uv run peer report --errors
uv run peer compare results/LATEST results/LATEST
```

`uv run peer mcp` starts the stdio MCP server (all 15 analysis/design tools plus the `peer://protocol` resource). `uv run peer web` starts the interactive browser chat (requires `LLM_API_KEY`). `peer baseline promote results/<run_id>/results.json` rewrites `evals/baseline.json` from a run. `peer export braintrust <results.json>` needs `BRAINTRUST_API_KEY` and the optional `braintrust` extra; without the key it exits 2.

## Live model, pricing, and CI gates

The example endpoint is OpenRouter. Copy `.env.example` to `.env` and set `LLM_API_KEY` to an OpenRouter key.

| Variable | Value |
| --- | --- |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` |
| `LLM_MODEL` | `openai/gpt-6-luna` |

OpenRouter's list price on 2026-10-15 is $0.10 per million input tokens and $0.50 per million output tokens (`evals/pricing.yaml`). A model not on the card gets `cost_usd: null`.

```bash
uv run peer review fixtures/sample.parquet  # needs LLM_API_KEY
uv run peer eval --model openai/gpt-6-luna --trials 3 --gate live --out results  # needs LLM_API_KEY
```

The weekly workflow (`.github/workflows/live-eval.yml`) uses the same model and skips when `LLM_API_KEY` or `LLM_BASE_URL` is missing. After a live run, `uv run peer baseline promote results/<run_id>/results.json` and `uv run peer report --write-readme` refresh the results table.

- **Replay gate** (`uv run peer eval --gate replay`, and the pre-commit hook `uv run peer eval --gate`) compares the recorded fixture with `evals/baseline.json` → `replay_expected`. Turns are fixed, catching harness, parser, scoring, or schema regressions.
- **Live gate** (`.github/workflows/live-eval.yml`, weekly and manual) fails when the Wilson upper bound of trial-0 accuracy sits below the baseline accuracy, when a case-clustered bootstrap **lower** bound on false-ship rate (all trials) exceeds the baseline false-ship rate, or when the same lower-bound rule fires on format-fail/crash rate vs `run_failure_rate` in `evals/baseline.json`. A PR editing `src/peer_agent/prompt.md` or `src/peer_agent/skills/**` runs one live trial when secrets exist, and posts a warning otherwise.
- **Telemetry:** Set `OTEL_EXPORTER_OTLP_ENDPOINT` to export spans over OTLP/HTTP in addition to Logfire. Each eval case emits an `eval.case` span with `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `peer.cost_usd`, `peer.error_category`, and `peer.correct`.

## Limitations

The numbers in the table are a live run of `openai/gpt-6-luna` with trials 3. `fixtures/recorded.jsonl` stores that run's turns, and the replay gate re-scores them.

Replay rows have null tokens and a null cost. Latency is the time to replay the recorded turns and run the tools. The Luna price card applies only when a live run reports token counts.

The replay gate cannot see a prompt change, because the recorded answers do not change when the prompt does. That is the live gate's job.

Peeking truth is `INVALID` because the final p-value is an optional-stopping artifact. A reader who would rather call that `EXTEND` will disagree with those cases.

There is no human-labelled LLM judge. Scoring is the match between the parsed verdict and the planted truth, plus the process check that `check_srm` ran before a lift was read.

The suite is 55 simulated cases (10 SRM, 10 novelty, 10 Simpson, 5 unplanned peeking, 5 pre-registered sequential, 10 clean, 5 outliers). It is not production traffic.
