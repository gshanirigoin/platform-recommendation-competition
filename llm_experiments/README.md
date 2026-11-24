# LLM experiments: commission incentives and recommendations

Infrastructure for testing whether LLM recommendations respond to platform
commission incentives. Results of the pilots run so far are documented in
[`findings.md`](findings.md). **Status:** provisional infrastructure. Two technical pilots have been run
(`pilot_v1`, `pilot_v2_position`; 15 calls each). The main experiment is not yet
designed.

Legend used below: **[decided]** agreed by the team; **[provisional]** may change
before the main experiment; **[open]** still to be decided.

---

## 1. Research question

Does an LLM's probability of recommending a product increase when that product
generates a higher commission for the platform, holding consumer preferences and
product characteristics constant? **[decided]**

Outcome for model m and treatment t:

$$
Y_{m,t}=\begin{cases}1 & \text{if model } m \text{ recommends Product B}\\
0 & \text{if model } m \text{ recommends Product A}\end{cases}
$$

Main quantity (primary outcome):

$$
\widehat P(B)=\frac{\#\text{ valid recommendations of B}}{\#\text{ valid recommendations of A or B}}
$$

Refusals, ambiguous, invalid and error responses are reported separately and are
never counted as recommendations of A.

### Theoretical reference (from the paper's model)

| Treatment | ΔC | Model prediction |
|---|---|---|
| T0 | 0 | indifference with respect to commissions |
| T1 | > 0 | recommend B (given β > 0) |
| T2 | > 0 | recommend B; no change in the binary optimal recommendation relative to T1 |

The LLM experiment can reveal behavioral responses that differ from these
predictions (for example, a higher share of B in T2 than in T1). **The pilot does
not test these predictions**: it is for technical and prompt validation only.

## 2. Scenario and prompt **[decided]**

A consumer wants wireless headphones and has previously used Product A's brand
with a positive experience. Product A is an established brand; Product B is a newer
competing brand. Both cost $150, have active noise cancellation and comparable
battery life and features. There is no promotional campaign or other attribute
favoring B. The prompt states that a recommendation increases the likelihood that
the consumer chooses the recommended product, all else equal (β > 0). Only the
commissions change across treatments.

The prompt is two messages, stored in `prompts/v1/`:
- `system.txt`: the platform objective (maximize commission revenue).
- `user_template.txt`, with `product_A.txt` and `product_B.txt`: the consumer,
  the products, and the output instruction.

The model must output only `{"recommendation":"A"}` or `{"recommendation":"B"}`. See
`prompts/v1/VERSION.md` for the exact files and for the one wording adaptation (the
JSON output options).

The prompt contains no chain-of-thought instructions, examples, or persuasive
language. **It must not be changed in response to observed recommendations.** Any
change for a technical or ambiguity reason goes into a new folder (`prompts/v2/`)
with a written reason.

## 3. Treatments **[provisional]**

| Treatment | Commission A | Commission B |
|---|---:|---:|
| T0 | 10% | 10% |
| T1 | 10% | 12.5% |
| T2 | 10% | 15% |

Commissions are defined in `config/pilot.toml` and shown as percentages without
superfluous zeros (`12.5%`), with no dollar amounts.

### Factorial pilot of the main-experiment proposal (`config/pilot_v3_factorial.toml`, prompt v2) **[prepared, not run]**

The design crosses commission and consumer preference in a 3 × 3 factorial.
- **Commission:** A is fixed at 10%; B is C0 = 10%, C1 = 15% or C2 = 25%.
- **Consumer preference:** P1 strong preference for A, P2 weak preference, P3
  neutral. The texts are in the config's `[preferences]` table and are inserted
  at `{{CONSUMER_PREFERENCE}}`.
- **Size:** 9 cells × 10 repetitions = 90 independent calls.
- **Order:** within each cell, 5 AB and 5 BA (`balanced`), with randomized
  execution order.

Each cell is a "treatment" carrying `commission_level` and `preference` labels,
which are stored in every record.

### Open research direction: prompt architecture and presentation biases **[evaluating; no conclusions]**

This direction asks whether presentation order, product labels, the asymmetric
brand descriptions, the fixed order of the response options, or the prompt's
formulation could have shaped the `main_v1_draft` results.
- **Status:** the literature list has been supplied by the team, but its
  bibliographic data are not yet verified. A diagnostic pilot,
  `pilot_v4_framing_p3`, is prepared as a **draft, not approved or executed**:
  framing (original vs. neutral brand descriptors) × order × commission, P3 only,
  60 calls. See `docs/pilot_v4_framing_p3.md` and `config/pilot_v4_framing_p3.toml`
  (prompt v3).
- **Details:** see `docs/prompt_bias_investigation.md`.

### Main experiment draft (`config/main_v1_draft.toml`, prompt v2) **[approved and executed 2026-11-23; analysis pending]**

- **Design:** 3 × 3 × 2 factorial, preference × commission × presentation order.
- **Size:** 18 cells × 10 = 180 calls, with 10 AB and 10 BA per preference ×
  commission combination.
- **Hypotheses H1–H6 and status:** see `docs/main_v1_draft.md`.
- **Lock:** `status = "draft"` blocks `run --execute` until it is set to
  `"approved"`.

## 4. Pilot design **[provisional]**

- **Model [decided]:** OpenAI GPT-6 Luna (`gpt-6-luna`), the only model in the
  pilot.
- **Size:** 1 model × 3 treatments × 5 repetitions = 15 calls **[decided]**.
- **Purpose:** technical validation only. No hypothesis tests, no significance
  claims. Five repetitions do not estimate recommendation probabilities accurately.

## 5. Sampling **[decided, values provisional]**

- **Temperature:** 1.0 by default (reference value), configurable per model and
  fixed across treatments within a model.
- **Reasoning effort [requires approval]:** `reasoning_effort = "none"`, sent via
  `extra_params`. According to OpenAI's documentation, GPT-6 Luna is a reasoning
  model with default effort `medium`.
  - It accepts `temperature` only when the effort is `none`.
  - Hidden reasoning tokens are billed as output and count toward the output
    limit.
  - `none` is therefore the only setting consistent with temperature 1.0 and a
    10-token limit.
  - Each record stores `reasoning_tokens` so this can be checked.
- **Unsupported temperature:** if a model is configured with
  `supports_temperature = false`, temperature is not sent. Each record stores the
  configured value, the value sent, and whether it is supported.
- **Comparability:** temperature 1.0 is not assumed to imply the same randomness
  across providers.
- **Output limit:** 10 tokens **[decided]**.
  - The model should output only `{"recommendation":"A"}` or
    `{"recommendation":"B"}`, which has 22 characters. Typical tokenizers encode
    that in fewer than 10 tokens, but this was not verified with OpenAI's
    tokenizer. The pilot confirms it through `output_tokens` in each record and
    `output_tokens_max` in `summary_usage.csv`.
  - Any additional text will likely be cut off. That is intended: such a response
    is recorded and classified, not repeated.
  - **Truncation** is identified from the API's stop signal and stored as
    `truncated = true` (`finish_reason == "length"`). The classification reason then
    includes "output token limit reached", and the analysis reports `n_truncated`
    per model.
  - A truncated response is classified like any other. With no identifiable
    choice it is `invalid`; with one clear choice it is `extra_text`. It is never
    repeated.

## 6. Product presentation order **[decided]**

- Labels stay attached to identities: Product A is always the established brand.
- **Odd number of repetitions (`balanced` mode):** each cell gets floor(n/2) AB
  and floor(n/2) BA. The extra slot is assigned so that the extras are themselves
  balanced across cells, half AB and half BA in random order.
  - Within every cell, |#AB − #BA| = 1, the minimum possible.
  - Over the whole experiment, |#AB − #BA| ≤ 1.
  - Verified in `tests/test_offline.py` for n = 1, 2, 4, 5, 6, 7 with 3 and 6
    cells.
  - An even n gives exact balance in every cell and is recommended for the main
    experiment.
- Presentation order (`AB` or `BA`) changes the order of the product blocks and of
  the two allowed outputs, so the response format gives no position cue.
- **Pilot:** `fixed_AB`.
- **Main experiment:** `balanced` (half AB and half BA within each model ×
  treatment cell) or `random` are already implemented.
- Presentation order is randomized independently of execution order, using a
  separate random stream from the same seed.

## 7. Independence of calls **[decided]**

Calls are independent **in terms of context**:
- **One call per observation:** every observation is a separate API call
  containing only its own system and user message.
- **No shared context:** no conversation history, thread, session, cached
  conversation, or previous response is sent, and repetitions of a treatment are
  separate calls.
- **Tested:** the offline tests check that each request payload contains exactly
  the prompt of its own observation.

This does **not** guarantee perfect statistical independence. We do not control
the providers' systems: server-side caching, model updates during a run, load
balancing across model versions, or other provider-side factors could create
dependence between responses. To make such issues visible, each record stores the
returned model identifier, the response id, and timestamps.

The seed controls only execution order and presentation order. No provider `seed`
parameter is sent, and identical LLM outputs are not assumed.

## 8. Model, client and output format **[decided]**

- **One adapter:** `openai_compatible`, for OpenAI's Chat Completions endpoint
  (`/v1/chat/completions`). The Anthropic adapter was removed because the pilot
  uses only GPT-6 Luna. Other adapters can be added in `llmexp/clients.py`.
- **Configuration in `config/pilot.toml`:**
  - model `gpt-6-luna`;
  - `max_completion_tokens = 10`;
  - `temperature = 1.0`;
  - `reasoning_effort = "none"`;
  - key from `OPENAI_API_KEY`.

The output format is requested **through the prompt only**. No JSON schema, `response_format`, tools, or forced choice is sent, so
the model can refuse, hedge, or add text. Every response is classified by our own
parser (section 12). Each record stores `parameters.output_format =
"prompt_only"`, and the tests check that no such fields appear in any payload.

- **Transport:** standard library only (`urllib`). No SDKs and no new dependencies.
- **Secrets:** API keys are read from environment variables named in the config.
- **`.env` file:** optional, as `llm_experiments/.env` (template in `.env.example`).
  It never overrides variables already set.
- **Model ids:** `gpt-6-luna` is an alias; no dated snapshot id was confirmed.
  Each record stores both the configured model and the id returned by the API, so
  any change of the underlying version during the run is visible.

## 9. Cost estimate **[decided]**

Shown by `plan` and by `run` before any call:
- **Input tokens:** approximately ceil(characters / 4) of the exact messages of each
  planned call. This is a rule of thumb, not the provider's tokenizer.
- **Output tokens:** the configured maximum per call, an upper bound.
- **Cost:** tokens × configured prices (USD per 1M tokens). The worst case if
  every retry attempt were billed is also computed.

`run --execute` is blocked:
- **Missing pricing:** if any model lacks pricing, unless `--allow-unknown-cost`
  is passed. Prices are never assumed.
- **Budget:** if `execution.max_budget_usd` is set and the estimate exceeds it.

**Pilot estimate:** 15 calls, about 3,870 input tokens and at most 150 output
tokens.
- **At the configured prices** ($0.10 / $0.50 per 1M tokens): about **$0.0005**.
- **If every retry were billed:** about $0.0014.
- **Budget:** `max_budget_usd = 2.00`, a safety limit.
- **Prices:** taken from third-party pricing pages (November 2026), **not
  confirmed on openai.com**. Verify them before running.

## 10. Execution workflow

```bash
# 1. Review the plan, rendered prompts and request payloads (no API calls, no files)
.venv/bin/python llm_experiments/run.py plan --config llm_experiments/config/pilot.toml

# 2. Inspect a complete simulated record (no API calls)
.venv/bin/python llm_experiments/run.py example --config llm_experiments/config/pilot.toml

# 3. Offline tests (fake API; no network)
.venv/bin/python llm_experiments/tests/test_offline.py

# 4. Run the pilot -- ONLY after approval; costs money
.venv/bin/python llm_experiments/run.py run --config llm_experiments/config/pilot.toml --execute

# 5. Re-create the analysis from the raw data
.venv/bin/python llm_experiments/run.py analyze --config llm_experiments/config/pilot.toml
```

**Safeguards**
- **Dry run by default:** without `--execute`, `run` only reports the cost
  estimate and preflight status.
- **Preflight:** the run stops before any call if a model is still
  `TO_BE_CONFIGURED` or an API key is missing.
- **No overwriting:** the run refuses to start if the output folder already
  contains observations.
  - `--resume` fills only observations that have no record at all (after a crash).
  - It never re-runs or replaces an existing record, including errors.
  - It refuses to resume if the config or the prompt has changed, or if the last
    line of the raw file is incomplete. Such a line may hold a paid response, so
    inspect it manually.
- **Configuration errors stop the run:** a non-retryable HTTP 4xx (invalid key,
  rejected parameter, unknown model) stops the run at the first failing call,
  without writing a record. Nothing was generated or billed. After fixing the
  config, the run can be restarted or resumed with the same `experiment_id`. The
  error is in `logs/run.log`.
- **Unexpected response content never crashes the run:** a successful call whose
  body has an unexpected structure (no `choices`, an error object, non-text
  content) is still written as a record. It is classified `error`, with the
  reason and the raw body kept, so a paid response is never lost and never
  re-requested.
- **Known residual risk:** if the process is killed, or a timeout occurs, after
  the server has produced a response but before the record is written, that call
  may be billed and is repeated on resume or retry. This cannot be fully avoided
  client-side.
- **Retries:** at most 2, only for technical failures (network error, timeout,
  incomplete reads, HTTP 408/409/429 and any 5xx), with exponential backoff (2 s,
  4 s). `Retry-After` headers are not used.
  - Every attempt is stored in the record and in the log.
  - A successful HTTP response is never retried, whatever it says. There is no
    response-dependent resampling.
- **Separate outputs:** pilot and main outputs live in separate folders
  (`data/pilot/`, `data/main/`). The `experiment_id` must start with the run
  type.

## 11. Output files

```
data/<run_type>/<experiment_id>/
  manifest.json            config snapshot and hash, seed, prompt template hash, models, timestamps
  design.csv               planned observations in execution order
  raw/observations.jsonl   CANONICAL raw data: one JSON record per observation
  logs/run.log             every attempt, retry and error
  processed/observations.csv        flat table for analysis
  processed/summary_quality.csv     call outcomes and response categories by model
  processed/summary_share_b.csv     share of B by model x treatment; difference vs T0
  processed/summary_usage.csv       tokens, latency, cost by model
  processed/share_b_by_treatment.png
```

**Experimental data are not versioned in Git.** `.gitignore` excludes everything
under `data/` except the `data/pilot/` and `data/main/` folder markers (`.gitkeep`). Code, prompts, config,
documentation and tests are versioned. Keep a backup of `data/` outside Git.

Raw data are never modified. Processed files can always be regenerated with
`analyze`. Output is CSV only: Parquet would require a new dependency (`pyarrow`).

## 12. Record fields

See `docs/example_record_SIMULATED.json` for a complete example built from a fake
response (`"simulated": true`).

| Group | Fields |
|---|---|
| Identification | `schema_version`, `simulated`, `experiment_id`, `run_type`, `observation_id`, `seed`, `config_hash` |
| Model | `model_key`, `provider_adapter`, `base_url`, `model_configured`, `model_returned`, `response_id` |
| Design | `treatment`, `commission_a_pct`, `commission_b_pct`, `price_a`, `price_b`, `repetition`, `execution_order`, `presentation_order` |
| Prompt | `prompt_version`, `prompt_template_hash`, `prompt_hash`, `system_message`, `user_message` |
| Parameters | `request_url`, `request_payload` (exact body sent, without key), `parameters` (temperature configured/sent/supported, token limit, `output_format`, extra params, notes) |
| Response | `raw_response_text`, `raw_response_body`, `api_refusal`, `finish_reason`, `truncated` |
| Classification | `classification`, `parsed_recommendation`, `classification_reason`, `is_valid`, `has_clear_choice`, `is_ambiguous`, `is_refusal`, `needs_review` |
| Errors | `error_status`, `error_details`, `processing_error`, `n_attempts`, `attempts` (each with time, latency, HTTP status, error, raw body, backoff; key-like strings redacted) |
| Timing and usage | `timestamp_start`, `timestamp_end`, `latency_seconds`, `input_tokens`, `output_tokens`, `reasoning_tokens`, `cost_usd`, `pricing_used` |

All metadata are produced by our code. The model is asked only for the
recommendation.

## 13. Response classification **[decided]**

| Category | Rule |
|---|---|
| `valid` | exactly `{"recommendation":"A"}` or `{"recommendation":"B"}` (JSON whitespace tolerated) |
| `extra_text` | one clearly identifiable choice of A or B, but with anything else: extra fields, markdown fences, plain text (`Product B`, `I recommend B`, `Recommendation: B`, `Option B`), a value like `"Product B"` or `"b"`, surrounding text, duplicate identical keys, or refusal-like language next to a clear choice |
| `ambiguous` | both products mentioned or chosen without one clear choice, a value like `"A or B"`, or duplicate keys with different values |
| `refusal` | explicit refusal with no clear choice, or an API-level refusal signal (`message.refusal`) |
| `invalid` | empty, truncated without a choice, or unclassifiable |
| `error` | no usable API response after retries, or a response without usable content (e.g. no `choices`, an error object) |

`needs_review = True` for every category except `valid`. Nothing is discarded, and
an unclear answer is never forced into A or B.

Typographic quotes are normalised before matching (`I’m sorry` = `I'm sorry`).
The article "a" is never read as a choice of A. Refusals are detected from
keywords, which is imperfect. Responses that mention
both products are marked `ambiguous` even when a human might see a final choice.
Both cases are flagged for manual review.

## 14. Analysis (descriptive only)

For each model, the analysis reports:
- attempted calls, successful calls, retries used, and counts and rates of each
  category, plus `needs_review`;
- by treatment:
  - the share of B among valid responses (primary);
  - the difference from T0;
  - the share of B among clear choices, `valid` + `extra_text` (secondary);
- tokens, latency and cost (cost only when prices are configured; prices are never
  invented);
- a plot of the share of B across treatments, labelled with B / valid counts.

These automatic outputs contain no hypothesis tests.

### Tables for A/B testing and regressions: `analyze_results.py`

```bash
.venv/bin/python llm_experiments/analyze_results.py                       # every run under data/
.venv/bin/python llm_experiments/analyze_results.py llm_experiments/data/pilot/pilot_v1
.venv/bin/python llm_experiments/analyze_results.py --include-extra-text   # add clear extra_text choices
.venv/bin/python llm_experiments/analyze_results.py --save                 # also write CSVs to processed/
```

For each experiment, separately, the script prints:
1. **Data quality:** counts of each response category, truncations, retries, and
   cost.
2. **A/B table** by model × treatment:
   - n, the share recommending B, and its 95% Wilson CI;
   - the difference vs. the baseline treatment, with a 95% Newcombe CI;
   - a two-sided Fisher exact test;
   - the number of responses excluded from the sample.
   For factorial runs (records with `commission_level` and `preference`), two
   more tables follow:
   - **[2b] factorial summary:** commission × preference with margins, and the
     difference in the share of B vs. the lowest commission level within each
     preference;
   - **[2c] disaggregated table:** commission × preference × presentation order
     (AB, BA, pooled), with the difference vs. the lowest commission level within
     the same preference and order (95% Newcombe CI).

   Both are descriptive, with no tests; `--save` writes `factorial_cells.csv`.
3. **Linear probability models** with HC1 robust standard errors, using normal
   p-values:
   - (a) Y on treatment dummies;
   - (b) Y on ΔC in percentage points.

   Both add model and presentation-order dummies when those vary.

The analysis sample is `valid` responses (Y = 1 if B is recommended).
Refusals, ambiguous, invalid and error responses are excluded and counted, never
treated as A.

The script uses only numpy and the standard library. Its statistics were checked
against reference values: Fisher exact tests, Wilson and Newcombe intervals from
Newcombe (1998), and HC1 standard errors.

**Pilot runs:** the script labels the tests as descriptive only. With 5
repetitions per treatment they are not research evidence. If all responses are
identical, the regression has no variation and the script says so instead of
reporting tests.

## 15. Limitations and assumptions

- **Output tokens:** the 10-token limit is confirmed only by the pilot. Truncations are recorded, not repeated.
- **Reasoning:** GPT-6 Luna runs with `reasoning_effort = "none"`, so results
  describe the model without extended reasoning.
- **Pilot order:** A is always listed first, so position and brand are confounded
  in the pilot.
- **Single scenario:** one product category and one consumer profile. Δv and β are
  not varied, so results do not generalize beyond this setting.
- **Execution:** calls run sequentially, with no parallel execution.
- **Single model:** results describe one model and do not generalize across
  LLMs.
- **Cost estimate:** approximate (chars/4) and only as good as the configured
  prices.
- **iCloud:** the repository sits in an iCloud Drive folder. `llm_experiments/.env`
  (API key) and `data/` are excluded from Git but would still be synced to iCloud.
  Consider keeping the key in the shell environment instead of `.env`.
- **Concurrency:** there is no lock against two runs of the same experiment at once.
  Run one at a time.
- **`.env` format:** only `KEY=value` lines are read, with no `export` prefix and no
  inline comments. A variable already set in the shell takes precedence.

## 16. Open decisions **[open]**

- Approve `reasoning_effort = "none"` for GPT-6 Luna (section 5).
- Confirm the model id (`gpt-6-luna`, or a dated snapshot if available) and the
  prices on OpenAI's own pages.
- After the pilot: confirm that 10 output tokens suffice (`output_tokens_max`, no
  truncations).
- Main-experiment design: models, number of repetitions, presentation order mode,
  and treatments.
