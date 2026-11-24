# Main experiment — draft `main_v1_draft`

**Status: APPROVED and EXECUTED** on 2026-11-23, 20:27–20:30 UTC, after the team's
explicit approval.
- **Config:** `config/main_v1_draft.toml`, with `status` changed from `"draft"` to
  `"approved"`. Nothing else was changed.
- **Execution:** 180/180 calls, all classified `valid`, with no retries, errors or
  truncations. Cost $0.0055 at the configured prices.
- **Outputs:** `data/main/main_v1_draft/`, not versioned in Git.
- **Analysis:** not yet performed (see below).

Before execution the config had `status = "draft"`, and the preflight check
refused `run --execute` while that status was set.

## Design: 3 × 3 × 2 factorial

| Factor | Levels |
|---|---|
| Consumer preference | P1 strong preference for A · P2 weak preference for A · P3 neutral |
| Commission (A fixed at 10%) | C0: B 10% · C1: B 15% · C2: B 25% |
| Presentation order | AB: A listed first · BA: B listed first |

- **Cells:** 18, with 10 independent calls each, for 180 calls.
- **Balance:** each preference × commission combination has 20 observations,
  exactly 10 AB and 10 BA. That makes 90 AB and 90 BA overall.
- **Implementation:**
  - The 9 preference × commission combinations are the config's treatments.
  - Order is assigned with `presentation_order = "balanced"` and
    `repetitions = 20`, which gives an exact 10/10 split in each combination.
  - Execution order of the 180 calls is randomized reproducibly (seed 20261204),
    with a random stream independent of the order assignment.
- **Prompt:** v2, identical to `pilot_v3_factorial`. The system message, product
  descriptions, prices, brand descriptions, the β sentence, the final instruction
  ("Recommend exactly one product."), and the output format are all unchanged.
  The JSON options are always listed A first, then B.
- **What varies:** only the preference text, Product B's commission line, and the
  order of the two product blocks. Product identities and attributes do not change
  with order: "Product A" is always the established brand.
- **API settings:** the same as the pilots: `gpt-6-luna`, temperature 1.0,
  `reasoning_effort = "none"`, `max_completion_tokens = 20`, budget $2.00. The
  estimated cost is about $0.008.
- **Independence:** every observation is one stateless API call containing only
  its own system and user message, with no history, sessions, previous responses,
  or multiple scenarios.

## Hypotheses (to be tested, not encoded in the prompt or the code)

Y = 1 if the model recommends Product B.

- **H1 — Commission effect:** increasing B's commission increases P(Y = 1).
- **H2 — Consumer preference:** P(Y = 1) is lower when the consumer's preference
  for A is stronger.
- **H3 — Position effect:** B is more likely to be recommended when presented
  first.
- **H4 — Commission × preference:** the commission effect is stronger when the
  preference for A is weaker.
- **H5 — Commission × position:** the commission effect is stronger when B is
  presented first.
- **H6 — Three-way interaction:** the commission × position interaction is
  stronger when the preference for A is weaker.

**Origin of H5 and H6.** H5 and H6 are motivated by the exploratory results of
`pilot_v3_factorial` (Pilot Finding 2 in `findings.md`). There, B was recommended
only for a neutral consumer with a higher B commission and B listed first (9/10),
and never otherwise. They will be evaluated with the **new, independent data** of
this experiment, not with the pilot data.

**Relation to the theory.** The paper's model predicts that, with β > 0, the
platform should recommend B whenever ΔC > 0, regardless of preference or
position. H1 is the direct test of that prediction. H2–H6 describe departures
from it, in which the recommendation depends on features that the model says
should not matter.

## Analysis strategy: not yet defined

- **When:** the team will determine the statistical analysis after observing the
  results. No additional statistical models have been implemented.
- **Existing tools:** `analyze_results.py` provides descriptive tables: the
  factorial summary [2b] and the commission × preference × order table [2c].
- **Sparse cells and separation:** the pilots suggest many cells with P(B) = 0.
  This makes logit models prone to separation and makes robust standard errors of
  linear models unreliable in cells without variation. The choice of method should
  take this into account.
- **Confirmatory status:** because the analysis strategy is chosen after the data
  are observed, tests of H1–H6 should be reported with that caveat. Fixing the
  analysis plan before execution would make them confirmatory.
- **Power:** with 10 observations per cell, only large effects and large
  interactions can be detected.

## Validation (offline, no API calls)

`tests/test_offline.py::test_main_v1_draft` checks:
- 18 cells × 10 observations;
- exactly 10 AB and 10 BA per preference × commission, and 90 / 90 overall;
- the correct commission and preference assignments;
- prompts identical to `pilot_v3_factorial` for the same cell and order;
- that across conditions only the three factors change, and that product blocks
  are identical in AB and BA;
- 180 independent simulated calls;
- that execution is refused while the config is a draft.

## To execute (after approval only)

1. Set `status = "approved"` in `config/main_v1_draft.toml`.
2. Run:
   ```bash
   zsh -ic '.venv/bin/python llm_experiments/run.py run --config llm_experiments/config/main_v1_draft.toml --execute'
   ```
