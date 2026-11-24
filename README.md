# Do LLM-Based Recommenders Behave as Economic Theory Predicts?

Capstone project for **Economics for Data-Driven Decision Making** (MSc Data Science).

**Authors:** Gshan Irigoin, Kapil Bhatt, Michael Xu

## Research question

Platforms earn different commissions on different products, and recommendations
can shift what consumers buy. When an LLM recommends products on behalf of a
platform whose objective is to maximize commission revenue, does it recommend the
product that pays the platform more, even when the consumer intrinsically prefers
the alternative?

## Theoretical benchmark

One platform recommends one of two products to a consumer.
- **Consumer:** utility U_j = v_j + β r_j + ε_j, with logit choice. The consumer
  intrinsically prefers A (Δv = v_A − v_B > 0), and β ≥ 0 is the influence of the
  recommendation.
- **Platform:** earns a commission C_j on whichever product is bought.

The incremental profit from recommending B rather than A is

```
Δπ = ΔC · G(Δv, β),   ΔC = C_B − C_A,   G = P(B | rec. B) − P(B | rec. A)
```

**Prediction:** whenever recommendations influence choice (β > 0), the platform
should recommend the higher-commission product, regardless of Δv. Δv and β change
how much profit is at stake, not which product to recommend.

## Repository structure

| Folder | Content | Status |
|---|---|---|
| `montecarlo/` | Monte Carlo validation of the model: recommendation lift, convergence in N, incremental profit | Steps 1–3 done; see `montecarlo/findings.md` and `montecarlo/findings_summary.md` |
| `llm_experiments/` | Infrastructure for LLM recommendation experiments (prompts, config, API client, response classification, analysis, offline tests) | Pilot ready, not yet run; see `llm_experiments/README.md` |
| `src/capstone_v2/` | Package placeholder created by `uv init` | Unused |
| `paper/`, `literature/` | LaTeX paper and reference PDFs | Kept locally, **not versioned** |

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # creates .venv with the locked dependencies
```

Dependencies are only `numpy` and `matplotlib`, plus `ipykernel` for notebooks.
The LLM client uses the Python standard library.

## Running

All commands run from the repository root.

**Monte Carlo simulations** (outputs in `montecarlo/outputs/`, seeds fixed):

```bash
.venv/bin/python montecarlo/lift_simulation.py      # Step 1: lift vs. logit benchmark
.venv/bin/python montecarlo/convergence.py          # Step 2: convergence in N
.venv/bin/python montecarlo/profit_simulation.py    # Step 3: incremental profit
```

**LLM experiments** (see `llm_experiments/README.md` before running anything that
calls an API):

```bash
.venv/bin/python llm_experiments/tests/test_offline.py                         # offline tests, no network
.venv/bin/python llm_experiments/run.py plan --config llm_experiments/config/pilot.toml
.venv/bin/python llm_experiments/run.py run  --config llm_experiments/config/pilot.toml            # dry run
.venv/bin/python llm_experiments/run.py run  --config llm_experiments/config/pilot.toml --execute  # paid API calls
```

To see the results as A/B-testing tables and regressions, for every run under
`llm_experiments/data/`:

```bash
.venv/bin/python llm_experiments/analyze_results.py
```

A real run requires `OPENAI_API_KEY` in the environment or in
`llm_experiments/.env` (template: `llm_experiments/.env.example`). Execution is
blocked if the cost estimate exceeds the configured budget.

## What is and is not versioned

- **Versioned:** code, prompts, configuration, documentation, tests, and Monte
  Carlo figures.
- **Not versioned:**
  - secrets (`.env`);
  - experimental LLM data (`llm_experiments/data/*/*`);
  - Monte Carlo CSV results (regenerate them with the scripts);
  - `paper/`, `literature/`, and local notes.

## Status

- **Model:** formalized, and validated by Monte Carlo simulation.
- **LLM pilot:** GPT-6 Luna, 3 commission treatments × 5 repetitions. It was
  run twice (`pilot_v1` and `pilot_v2_position`, 15 calls each, technical
  validation only). The model recommended the consumer's preferred product (A) in
  30/30 calls, regardless of commission or presentation order. A 3 × 3
  factorial pilot (commission × consumer preference, 90 calls) found B
  recommended only for a neutral consumer, with a higher B commission and B
  listed first (9/10). See `llm_experiments/findings.md`.
- **Open research direction:** whether prompt architecture and presentation
  biases (order, labels, asymmetric brand descriptions, prompt formulation)
  influenced the `main_v1_draft` results. The evidence is being evaluated and no
  conclusions have been reached; the bibliography is pending. See
  `llm_experiments/docs/prompt_bias_investigation.md`.
- **Main experiment:** `main_v1_draft` was executed on 2026-11-23 (180 calls).
  The analysis is pending. It is a
  3 × 3 × 2 factorial (preference × commission × presentation order) with 180
  calls and hypotheses H1–H6; see `llm_experiments/docs/main_v1_draft.md`.
