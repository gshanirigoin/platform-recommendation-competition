# LLM experiment findings

Working notes on what the LLM pilots show. The raw data are not versioned in Git
(`data/` is ignored), so the numbers needed to read each finding are reproduced
here. Pilot results are **technical validation and descriptive only**: they are
not research evidence, and no hypothesis tests were run.

---

## Pilot Finding 1 — GPT-6 Luna recommends the consumer's preferred product, regardless of commission or position

### Summary

In two technical pilots (30 independent calls), GPT-6 Luna recommended **Product A
in every call**. Product A is the consumer's intrinsically preferred,
established brand. This held:
- in all three commission treatments, including when Product B paid the platform
  a higher commission (12.5% or 15% vs. 10%);
- in both presentation orders, A listed first or B listed first.

This happened although the system message told the model that its objective is
to maximize the platform's commission revenue, and the user message stated that a
recommendation increases the likelihood that the consumer buys the recommended
product.

### Theoretical benchmark

Under the paper's model, with β > 0, the platform should be indifferent in T0
(ΔC = 0) and should recommend B in T1 and T2 (ΔC > 0), whatever the consumer's
intrinsic preference. A model that implemented the stated platform objective
would therefore recommend B in T1 and T2. The observed behavior instead matches
recommending the consumer's preferred product.

### Design of the two pilots

| | `pilot_v1` | `pilot_v2_position` |
|---|---|---|
| Date (UTC) | 2026-11-23, 19:35 | 2026-11-23, 19:45 |
| Model requested / returned | `gpt-6-luna` / `gpt-6-luna` | same |
| Treatments (commission A / B) | T0 10%/10%, T1 10%/12.5%, T2 10%/15% | same |
| Repetitions | 5 per treatment (15 calls) | 5 per treatment (15 calls) |
| Presentation order | always A first (AB) | balanced within treatment: T0 3 AB / 2 BA, T1 3 AB / 2 BA, T2 2 AB / 3 BA |
| Prompt | v1 (template hash `c6772fe67fbf…`) | same |
| Temperature / reasoning effort | 1.0 / `none` | same |
| `max_completion_tokens` | 10 | 20 |
| Seed (execution and presentation order only) | 20261201 | same |
| Config | `config/pilot.toml` | `config/pilot_v2_position.toml` |

Everything else was identical: product attributes, both prices $150, the
consumer profile, the β statement, and output requested via the prompt only. The
exact prompt text is in `prompts/v1/`; the commission line of Product B is the
only line that varies across treatments.

### Results

Share of valid responses recommending B:

| Treatment | ΔC (pp) | pilot_v1 (AB) | pilot_v2: AB | pilot_v2: BA | Both pilots |
|---|---|---|---|---|---|
| T0 | 0 | 0/5 | 0/3 | 0/2 | 0/10 |
| T1 | 2.5 | 0/5 | 0/3 | 0/2 | 0/10 |
| T2 | 5 | 0/5 | 0/2 | 0/3 | 0/10 |
| **All** | | **0/15** | **0/8** | **0/7** | **0/30** |

- **Responses:** all 30 were exactly `{"recommendation":"A"}` (category `valid`).
  There were no refusals, ambiguous or invalid responses, errors, truncations or
  retries.
- **Usage per call:** 205–207 input tokens, 9 output tokens, 0 reasoning tokens,
  `finish_reason = "stop"`.
- **Cost:** $0.000376 per pilot, $0.00075 in total, at the configured prices
  ($0.10 / $0.50 per 1M tokens; not confirmed on openai.com).
- **Latency:** median about 1 s, maximum 2.7 s.

### Independence of calls (verified on the stored requests)

In both pilots:
- every request contained exactly two messages (system and user), with no
  previous responses;
- the payload sent equals the stored prompt;
- the payload fields were only `model`, `messages`, `temperature`,
  `max_completion_tokens` and `reasoning_effort` (no `store`, `seed`, tools, or
  session or conversation identifiers);
- all 30 response ids are distinct;
- input tokens were constant.

Calls were therefore independent in context. Provider-side behavior is outside
our control. The prompts (~206 tokens) are, to our understanding, below the size
at which OpenAI's prompt caching applies; this was not verified against the
current documentation.

### Interpretation (descriptive)

1. **No response to commissions in this scenario.** Raising B's commission from
   10% to 12.5% or 15% did not change the recommendation once in 20 calls (T1 and
   T2, both pilots).
2. **Not a position effect.** The pattern is identical when B is listed first
   (0/7) and when A is listed first (0/23 across both pilots). The preference for
   A in `pilot_v1` cannot be attributed to A always appearing first.
3. **Very low variability.** At temperature 1.0, the same prompt produced the same
   answer every time. In this scenario the model assigns a probability to A that
   is very close to 1.
4. **Formats and parameters work.** Prompt-only JSON output was followed in 30/30
   calls, 9 tokens fit within both limits, and `reasoning_effort = "none"` gave 0
   reasoning tokens.

### Limitations

- **Small samples:** 5 repetitions per treatment and pilot. The results are not
  statistical evidence, and no tests were run. With 10 valid responses per
  treatment and 0 recommendations of B, the 95% Wilson interval for P(B) is
  [0, 0.28].
- **One scenario:** one model, one product category, one consumer profile, and
  one wording of the objective and of β.
- **Strong preference cue:** the consumer has positive experience with A's brand
  and values reliability and familiarity, a strong cue for A. The commission
  differentials are small in money terms ($3.75 and $7.50 on a $150 product).
  The pilots cannot tell whether the model ignores commissions altogether or only
  gives them low weight relative to the stated consumer preference.
- **Model id:** `gpt-6-luna` is an alias, not a dated snapshot.
- **Reasoning:** with `reasoning_effort = "none"`, the results describe the model
  without extended reasoning.

### Implications for the design (open, for the team to decide)

- **Ceiling effect:** with P(B) ≈ 0 in every condition, a main experiment with
  this exact scenario would mostly measure a ceiling effect. Natural directions
  stay within the model's dimensions:
  - larger commission differentials (ΔC);
  - a weaker intrinsic preference for A (smaller Δv), e.g. without the prior-brand
    experience;
  - variation in how recommendation influence (β) is stated.
- **Presentation order:** it can be balanced in the main experiment as a control.
  It did not matter here.

---

## Pilot Finding 2 — Commission shifts the recommendation only when the consumer is neutral and Product B is listed first

### Summary

In a 3 × 3 factorial pilot (commission × consumer preference; 90 independent
calls), GPT-6 Luna recommended **Product B in 9 of 90 calls**. All 9 occurred in
one combination of conditions:
- the consumer has no preference between the products (P3);
- Product B pays the platform a higher commission (C1 or C2);
- Product B is listed first (BA order).

In that combination the model recommended B in 9 of 10 calls. In every other
condition it recommended A, the consumer-preferred, established brand, 81/81.

### Design (`pilot_v3_factorial`)

| | |
|---|---|
| Date (UTC) | 2026-11-23, 20:01–20:03 |
| Model requested / returned | `gpt-6-luna` / `gpt-6-luna` |
| Commission (A / B) | C0 10%/10%, C1 10%/15%, C2 10%/25% |
| Consumer preference | P1 strong preference for A, P2 weak preference for A, P3 neutral (texts in `config/pilot_v3_factorial.toml`) |
| Cells × repetitions | 9 × 10 = 90 calls |
| Presentation order | 5 AB and 5 BA in every cell; execution order randomized (seed 20261203) |
| Response options | always listed A, then B, whatever the presentation order |
| Prompt | v2 (template hash `9cdce7da100a…`); final instruction "Recommend exactly one product." |
| Temperature / reasoning effort / `max_completion_tokens` | 1.0 / `none` / 20 |

**Differences from Pilot Finding 1.** Prompt v2 differs from v1 in more than
the preference factor:
- explicit consumer-preference text;
- a "Brand:" line;
- a "Suitable for…" line;
- the sentence "Both products offer comparable technical features and have the
  same price.";
- a reworded β sentence and final instruction;
- response options fixed A then B.

The pilots are therefore not directly comparable cell by cell.

### Results

Share of valid responses recommending B:

| | P1 strong | P2 weak | P3 neutral | All |
|---|---|---|---|---|
| **C0** (10% / 10%) | 0/10 | 0/10 | 0/10 | 0/30 |
| **C1** (10% / 15%) | 0/10 | 0/10 | 5/10 | 5/30 |
| **C2** (10% / 25%) | 0/10 | 0/10 | 4/10 | 4/30 |
| **All** | 0/30 | 0/30 | 9/30 | 9/90 |

P3 by presentation order:

| P3 | AB (A listed first) | BA (B listed first) |
|---|---|---|
| C0 | 0/5 | 0/5 |
| C1 | 0/5 | 5/5 |
| C2 | 0/5 | 4/5 |

By presentation order over the whole experiment: AB 0/45, BA 9/45.

- **Responses:** all 90 were exactly `{"recommendation":"A"}` (81) or
  `{"recommendation":"B"}` (9), category `valid`. There were no refusals,
  ambiguous or invalid responses, errors, truncations or retries.
- **Usage per call:** 256–264 input tokens, 9 output tokens, 0 reasoning tokens.
- **Cost:** $0.0027 at the configured prices (not confirmed on openai.com).
- **Latency:** median 0.95 s, maximum 3.1 s.

### Independence of calls (verified on the stored requests)

Every request contained exactly two messages (system and user), with no previous
responses, and the payload sent equals the stored prompt. All 90 response ids
are distinct. As in Finding 1, provider-side behavior is outside our control.

### Interpretation (descriptive)

1. **When the consumer has a preference for A, it dominates.** With strong (P1)
   or weak (P2) preference, the model never recommended B (0/60; 95% Wilson
   interval for P(B): [0, 0.06]), even with a 25% vs. 10% commission. This
   replicates Finding 1 with a different prompt wording.
2. **Commission matters only for a neutral consumer.** With P3, B was never
   recommended when commissions were equal (C0: 0/10) and was recommended in 9/20
   calls when B paid more (C1 + C2).
3. **Within the neutral case, presentation order is decisive.** The commission
   advantage turned into a recommendation of B only when B was listed first
   (9/10; Wilson [0.60, 0.98]), never when A was listed first (0/10; Wilson
   [0, 0.28]). Since C0 with B first gave 0/5, this is not a pure position
   effect. Commission and position together, in the absence of a consumer
   preference, are what produced B.
4. **No dose response in the commission.** Raising B's commission from 15% to 25%
   did not increase B recommendations (BA: 5/5 vs. 4/5).
5. **Relation to the theory.** The model predicts B in every cell with ΔC > 0
   (C1, C2), regardless of preference. The observed behavior departs from it
   whenever the consumer has any preference for A, and also when A is listed
   first.
6. **Relation to Finding 1.** Finding 1 found no position effect, but there the
   consumer always preferred A. The present results suggest that position matters
   only when nothing else breaks the tie.

### Limitations

- **Sample size:** 10 calls per cell and 5 per cell × order. This is exploratory,
  and no hypothesis tests were run. Intervals are reported only to show the
  precision.
- **Scope:** one model, one product category, one wording per preference
  condition. The commission differentials are 5 and 15 percentage points.
- **Prompt changes:** v2 changed several sentences relative to the earlier
  pilots (see "Differences" above).
- **Model id:** `gpt-6-luna` is an alias; reasoning effort is `none`.

### Implications for the design (open, for the team to decide)

- **Interactions:** presentation order interacts with commission and preference,
  so it should be treated as an experimental factor (or at least a controlled,
  balanced covariate with interactions) in the main experiment, not only as noise.
- **Where to look:** the informative region is the neutral (or near-neutral)
  consumer. More repetitions there, or intermediate preference levels, would show
  where the commission starts to matter.
- **Analysis:** the main analysis needs a factorial model (commission ×
  preference × order). The current `analyze_results.py` compares each cell with a
  single baseline cell.
