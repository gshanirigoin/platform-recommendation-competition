# Research direction: prompt architecture and presentation biases

**Status: OPEN, evaluating the evidence. No conclusions have been reached.**

Opened 2026-11-23, after the descriptive analysis of `main_v1_draft`. Nothing in
this document states that prompt biases explain the results, or how much they
explain. The bibliography will be supplied by the team; no references have been
added here.

## 1. Question

Could features of the prompt itself, and not only the experimental factors
(commission, consumer preference, presentation order), have shaped the
recommendations in `main_v1_draft`? The features under consideration are:
- the presentation order of the products;
- the product labels ("Product A" / "Product B");
- the asymmetric product descriptions;
- the order of the response options;
- the overall formulation of the prompt (system objective vs. user content).

If so, part of what the factorial attributes to commission, preference or
position may reflect how the scenario is written, rather than a stable response
of the model to the economic incentives.

Objective: to assess, based on the literature and our own experimental evidence,
whether and how such factors could have influenced the observed recommendations,
and then to design a pilot that tests prompt robustness systematically.

## 2. Literature on prompt bias and prompt architecture

The team supplied this list after an initial literature review (2026-11-23). The
entries are recorded **as supplied**. Their bibliographic data have **not yet
been verified** against the papers or Crossref and must not be cited in the paper
until they are. They are not yet in `paper/references.bib`, except items 1, 3 (added 2026-11-23) and 9. The
"suggested mechanism" column is inferred **from the title only**: it is not a
summary of the paper's findings, and must be confirmed upon reading.

| # | Reference (as supplied) | Suggested mechanism (from title only) | Verification |
|---|---|---|---|
| 1 | Brucks & Toubia (2025), *Prompt architecture induces methodological artifacts in large language models* | Prompt architecture as a source of artifacts | **verified** (Crossref): *PLOS One* 20(4), e0319159, doi 10.1371/journal.pone.0319159. The abstract was read: order, label, framing and justification effects. Cited in the paper as `brucks2025prompt` |
| 2 | Filandrianos et al. (2025), *Bias Beware: The Impact of Cognitive Biases on LLM-Driven Product Recommendations* | Cognitive biases in LLM product recommendations | pending |
| 3 | Sclar et al. (2024), *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design* | Sensitivity to formatting and spurious prompt features | **verified** (arXiv 2310.11324; ICLR 2024 per author comment). The abstract was read. Cited in the paper as `sclar2024quantifying` |
| 4 | Schilcher et al. (2025), *Characterizing Positional Bias in Large Language Models* | Positional bias | pending |
| 5 | Chatterjee et al. (2024), *POSIX: A Prompt Sensitivity Index For Large Language Models* | Measuring prompt sensitivity | pending |
| 6 | Peláez-González et al. (2026), *Statistical Detection of Positional Bias in LLM-Based Recommender Systems* | Positional bias in LLM recommenders | pending |
| 7 | Kamruzzaman et al. (2024), *"Global is Good, Local is Bad?": Understanding Brand Bias in LLMs* | Brand bias | pending |
| 8 | Deldjoo, *Understanding Biases in ChatGPT-based Recommender Systems* (year not supplied) | Biases in LLM-based recommenders | pending; year and venue needed. Not the same work as `deldjoo2024review` |
| 9 | *Steering via algorithmic recommendations* (2024) | Platform steering (economic motivation, not prompt bias) | Matches Chen & Tsai (2024), *RAND Journal of Economics* 55(4), already verified as `chen2024steering` |

**Methodological implication drawn by the team:** a single prompt architecture
should not be assumed to be neutral. Robustness to controlled prompt variations
should be assessed systematically.

## 3. Experimental evidence so far (descriptive)

Facts from `main_v1_draft` (180 calls, 10 per cell; see `docs/main_v1_draft.md`).
No inferential analysis has been done.

| Observation | Counts |
|---|---|
| B recommended overall | 20/180 |
| B under P1 and P2 (any commission, any order) | 0/120 |
| B under P3, equal commissions (C0) | 0/20 (0/10 AB, 0/10 BA) |
| B under P3, C1 (B 15%) | AB 2/10, BA 8/10 |
| B under P3, C2 (B 25%) | AB 0/10, BA 10/10 |
| B by presentation order (all cells) | AB 2/90, BA 18/90 |

From the pilots (`findings.md`):
- **`pilot_v1` and `pilot_v2_position`** (prompt v1, strong preference for A): B
  was recommended 0/30 times, including with B listed first.
- **`pilot_v3_factorial`** (prompt v2, 90 calls): B was recommended 9/90 times,
  all under P3, with a higher B commission and B listed first.

## 4. How prompt architecture relates to these findings

The points below are **questions to investigate**, not explanations.

### 4.1 Strong presentation-order effect
- **The pattern.** 18 of the 20 recommendations of B occurred when B was listed
  first. Within P3, with C1 or C2, the share of B was 18/20 with B first and 2/20
  with A first.
- **Not position alone.** In P3 with equal commissions, B first gave 0/10, so
  position by itself did not produce B.
- **Question.** Is the order effect a general primacy or recency tendency of the
  model, or does it arise only when other cues are balanced? If the latter, it
  could act as a tie-breaker that the prompt structure activates.
- **Second positional cue.** The response options are always listed A first, then
  B. This decision was taken to avoid a positional variation in the output format,
  but it is itself a constant position cue in favor of A. Its effect cannot be
  separated from the other factors in the current design.

### 4.2 All recommendations of B occurred under P3
- **What the preference texts contain.** P1 and P2 name "Product A's brand"
  explicitly, and P2 adds "They lean toward A". P3 names neither product. So the
  preference factor varies both the stated preference and how often, and how
  directly, A is mentioned.
- **Question.** Does the model respond to the stated preference as an economic
  constraint, or to the textual salience of "A" in the prompt? The current design
  cannot distinguish these.
- **P3 wording.** P3 says the consumer considers both products "equally
  attractive". This may make the remaining cues (commission, position, brand
  descriptors) decisive, which would explain why every effect appears only under
  P3. That is a possible mechanism, not a finding.

### 4.3 Asymmetric product descriptions
- **The descriptors.** Product A is always the "Established brand" and Product B
  the "Newer competing brand". Everything else in the two blocks is identical
  except the commission.
- **Question.** "Established" may carry connotations (reliability, lower risk)
  that favor A independently of the stated consumer preference, even under P3,
  where the consumer has "no prior experience with either brand". This could
  partly account for the predominance of A.
- **Confounded label.** The label "A" is always attached to the established brand
  and "B" to the newer one, and A precedes B alphabetically. Label, brand
  descriptor and alphabetical order are perfectly confounded. The current design
  cannot separate their effects.

### 4.4 Prompt architecture and the interaction between factors
- **The structure.** The platform objective (maximize commission revenue) is in
  the system message. The consumer preference, product details and the β
  statement are in the user message. The final instruction ("Recommend exactly
  one product.") is neutral about whose interest to serve.
- **Question.** The observed interaction (commission matters only for a neutral
  consumer, and mostly when B is first) may depend on this architecture. Examples:
  the relative weight the model gives to system vs. user content, the position of
  the commission line inside each product block, or the wording of the objective
  and of the β sentence. The same economic incentives presented differently might
  produce a different pattern.
- **Prompt changes between pilots.** Prompt v1 and v2 differ in several
  sentences. The change in results between `pilot_v1`/`pilot_v2_position` and
  `pilot_v3_factorial` therefore cannot be attributed to the preference factor
  alone.

## 4b. Diagnosis (provisional, from our evidence and the team's review)

- **Possible artifacts.** The `main_v1_draft` pattern could be partly an artifact
  of the specific prompt architecture. Several features of prompt v2 are candidate
  sources of bias, and none was varied in the main experiment:
  - the order effect;
  - the asymmetric brand descriptors;
  - the confounded label, descriptor and alphabetical order;
  - the fixed A-first response options.
- **Why start with P3.** P1 and P2 show a floor effect (0/120), so prompt
  variations are only informative where there is variation, which is P3.
- **First step.** Test whether the asymmetric framing ("Established brand" vs.
  "Newer competing brand") drives the pattern, holding everything else fixed:
  draft pilot `pilot_v4_framing_p3` (section 5b).

## 5. Implications (provisional)

- **Interpretation.** The results of `main_v1_draft` should not be interpreted as
  the model's response to commission incentives until their robustness to prompt
  architecture has been assessed.
- **What a robustness pilot would vary.** Candidate dimensions, still to be
  designed with the team and the literature:
  - label assignment (which brand is called A);
  - brand descriptors (symmetric or swapped);
  - the order of the response options;
  - the placement of the objective (system vs. user);
  - the wording of the preference texts (with or without naming A).

## 5b. Proposed diagnostic pilot

Draft `pilot_v4_framing_p3`: framing (original vs. neutral) × presentation order
× commission, P3 only, 60 calls. See `docs/pilot_v4_framing_p3.md`. **Status:
draft, not approved, not executed.**

## 6. Status log

| Date | Status |
|---|---|
| 2026-11-23 | Direction opened. Evidence documented (section 3) and questions framed (section 4). Bibliography pending from the team. No conclusions. Existing experiments, prompts, data and code unchanged. |
| 2026-11-23 | Literature list supplied by the team and recorded (section 2; verification pending). Diagnosis added (section 4b). Draft framing pilot `pilot_v4_framing_p3` prepared (section 5b): not approved, not executed. Still no conclusions. |
