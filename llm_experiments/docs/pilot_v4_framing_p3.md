# Diagnostic pilot `pilot_v4_framing_p3` — product framing under neutral preferences

**Status: DRAFT, not approved, not executed.**
- **Config:** `config/pilot_v4_framing_p3.toml` with `status = "draft"`; the
  preflight check refuses `run --execute`.
- **Prompt:** `prompts/v3/`.
- **Outputs, once run:** `data/pilot/pilot_v4_framing_p3/`, not versioned in Git.
- **Context:** `docs/prompt_bias_investigation.md`.

## 1. Purpose

Test whether the asymmetric product descriptions of prompt v2 ("Established
brand" for A vs. "Newer competing brand" for B) shape the `main_v1_draft` pattern
under neutral consumer preferences. That pattern is: B recommended 20/60 under P3,
mostly when B is listed first, and never with equal commissions. This is a
**diagnostic pilot**, not a confirmatory test.

**Fixed (core elements of the economic model, unchanged):**
- the platform objective (maximize commission revenue, system message);
- the β > 0 statement ("The consumer values the recommendation and is more likely
  to purchase the product recommended by the assistant, all else equal.");
- the P3 text, all other product attributes, prices, the final instruction, the
  output format (JSON options fixed A then B), and the model and API settings.

All of these are identical to `main_v1_draft`.

## 2. Design: 2 × 2 × 3, P3 only

| Factor | Levels |
|---|---|
| Framing (brand descriptors) | `original`: A "Established brand", B "Newer competing brand" · `neutral`: A "Brand A", B "Brand B" |
| Presentation order | AB (A listed first) · BA (B listed first) |
| Commission (A fixed at 10%) | C0: B 10% · C1: B 15% · C2: B 25% |

- **Size:** 12 cells × 5 replications = **60 calls**.
- **Experimental unit:** one independent API call: one system message and one
  user message, with no history, sessions, or other scenarios.
- **Outcome:** Y = 1 if the parsed recommendation is B, 0 if A. Primary sample:
  `valid` responses. Refusals, ambiguous, invalid and error responses are
  reported separately and never counted as A.
- **Implementation:** the 6 framing × commission combinations are the config's
  treatments (`orig_C0` … `neut_C2`). Order is assigned by
  `presentation_order = "balanced"` with `repetitions = 10`, which gives exactly
  5 AB and 5 BA within each framing × commission combination.
- **Randomization:**
  - the order assignment is shuffled within each combination;
  - the execution order of the 60 calls is a reproducible random permutation
    (seed 20261205);
  - the two use independent random streams.
- **Prompt:** v3 is v2 with the brand descriptor as a placeholder. With
  `original`, the rendered prompts are byte-identical to the P3 prompts of
  `main_v1_draft`. Between `original` and `neutral`, only the two "Brand:" lines
  differ. Both facts are checked in `tests/test_offline.py`.
- **Cost:** estimated at about $0.003, with the same $2.00 budget cap.

### Allocation check

| | AB | BA | Total |
|---|---|---|---|
| original × C0 / C1 / C2 | 5 / 5 / 5 | 5 / 5 / 5 | 30 |
| neutral × C0 / C1 / C2 | 5 / 5 / 5 | 5 / 5 / 5 | 30 |
| **Total** | 30 | 30 | **60** |

2 × 2 × 3 × 5 = 60. The design is consistent; this is verified in
`tests/test_offline.py::test_pilot_v4_framing_p3`.

## 3. Descriptive analysis plan (no tests, no models)

1. Counts and % of B, overall and by framing, order and commission.
2. The full 12-cell table, framing × order × commission (n, B, A, % B).
3. Contrasts, each holding the other two factors fixed:
   - **framing effect:** neutral minus original, within each order × commission;
   - **commission effect:** C1 and C2 minus C0, within each framing × order;
   - **order effect:** BA minus AB, within each framing × commission.
4. Interactions to examine descriptively:
   - **framing × order:** does the BA advantage observed in `main_v1_draft`
     shrink, persist, or reverse under neutral framing?
   - **framing × commission:** does a commission effect appear with A listed
     first (AB) once the descriptors are symmetric? Does it change with B listed
     first?
   - **framing × order × commission:** is the "B only with higher commission and
     B first" pattern specific to the original framing?
5. Comparison with `main_v1_draft` P3 for the `original` cells. This checks
   reproducibility, since the prompts are identical, but new data are collected.
   The data are not pooled.

**Tool limitation:** `analyze_results.py` sections [2b] and [2c] group by
commission × preference × order and do **not** yet separate framing. For this
pilot they would pool the two framings. Its per-treatment A/B table (section [2])
does keep framings apart, since each treatment is one framing × commission
combination. The tables above therefore need either a small extension of
`analyze_results.py` (adding framing as a grouping key) or a one-off descriptive
script. Neither has been implemented yet.

## 4. What this pilot can and cannot identify

**Can show, descriptively:**
- whether the `main_v1_draft` P3 pattern changes when only the brand descriptors
  are made symmetric;
- whether the order and commission patterns depend on the descriptors.

**Cannot identify:**
- **Label bias.** In both framings, "Product A" is the A-labelled product, listed
  first in AB, first in the response options, and alphabetically first. Under
  neutral framing the brand names ("Brand A" / "Brand B") even repeat the labels.
  Label effects stay confounded with product identity (see section 5).
- **Response-option order.** It is fixed A then B in all cells, so its effect is
  not estimated.
- **Generality of the descriptors.** "Brand A" / "Brand B" is one neutral
  wording. Other symmetric wordings (e.g. "Brand X" / "Brand Y", or no brand
  line) might behave differently.
- **P1 and P2.** These are excluded because of their floor effect, so nothing is
  learned about framing with a stated preference for A.
- **Precise effects.** With 5 calls per cell, only large differences such as 0/5
  vs. 5/5 are visible. Moderate differences, e.g. 1/5 vs. 2/5, are
  indistinguishable from sampling variation. Some `original` cells may also sit at
  a ceiling: `main_v1_draft` gave 10/10 in P3 × C2 × BA.
- **Other models.** The results apply to one model, `gpt-6-luna` (an alias), with
  reasoning effort `none`.

## 5. Should label bias be included in this pilot?

**Recommendation: no. Keep this pilot to framing, and test labels in the next
pilot, built on the neutral framing.**

**Identification.**
- In the current design, the label "B" is perfectly confounded with:
  - "the newer brand" (original framing);
  - "the product with the higher commission" (C1, C2);
  - and, in BA, "the product listed first".
- A label manipulation would reassign which product carries which label. The
  cleanest version is under **neutral** framing. There, the two products are
  economically symmetric for a P3 consumer (Δv = 0), so "label" is the only
  remaining identity. The test is whether the higher commission is attached to
  the product labelled A or B, or whether the labels are replaced by symmetric
  ones such as X/Y.
- Mixing a label swap with the original framing would produce cells that are hard
  to interpret: for example, a "Product A" that is the newer brand, while the
  preference texts refer to "Product A's brand".

**Complexity.**
- Adding a 2-level label factor would double the design to 24 cells. At 60 calls
  that leaves 2–3 per cell, too few to see anything. Keeping 5 per cell needs 120
  calls.
- The design would also have to decide whether to keep "A commission fixed at
  10%" or "B commission varies", which no longer have a fixed meaning once labels
  move.

**Sequencing.** If the neutral framing already removes the order or commission
pattern, the label question becomes less urgent. If the pattern persists, a
label pilot on the neutral framing is the natural next step. This pilot also
supplies the neutral-framing baseline it would need.

**Possible next pilot (not part of this design).** P3, neutral framing, label
assignment (higher commission on the product labelled B vs. labelled A, or
symmetric labels) × order × commission. To be designed with the team.

## 6. Naming convention

Names follow the existing pattern
`<run_type>_v<N>_<short description>`, with `config/<experiment_id>.toml`,
`docs/<experiment_id>.md`, and `prompts/v<M>/`:

| Item | Name |
|---|---|
| Experiment id / data folder | `pilot_v4_framing_p3` → `data/pilot/pilot_v4_framing_p3/` |
| Config | `config/pilot_v4_framing_p3.toml` |
| Design document | `docs/pilot_v4_framing_p3.md` |
| Prompt version | `prompts/v3/` (v2 + brand placeholders) |
| Treatments | `orig_C0`, `orig_C1`, `orig_C2`, `neut_C0`, `neut_C1`, `neut_C2` |
| Possible label pilot | `pilot_v5_labels_p3`, `prompts/v4/` (if needed) |

## 7. To execute (after explicit approval only)

1. Set `status = "approved"` in `config/pilot_v4_framing_p3.toml`.
2. Run:
   ```bash
   zsh -ic '.venv/bin/python llm_experiments/run.py run --config llm_experiments/config/pilot_v4_framing_p3.toml --execute'
   ```
