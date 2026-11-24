# Monte Carlo findings

Working notes on what the simulations show. They will feed the separate Overleaf
document on the simulation methodology. Nothing here is part of the main paper.

---

## Finding 1 — The Recommendation Lift is a switching proportion

*Source: Step 1, `lift_simulation.py`. Results in `outputs/lift_results.csv` and
`outputs/lift_mc_vs_theory.png`.*

### Setup

Consumer i's utility is U_ij = v_j + β r_ij + ε_ij, with ε_iA, ε_iB iid
Gumbel(0, 1), v_B = 0, v_A = Δv > 0 and β ≥ 0. The consumer chooses the product with
the highest utility.

We use **common random numbers**: each simulated consumer keeps the same shocks
(ε_iA, ε_iB) under both counterfactual scenarios, so only the recommendation
changes. Let Y_i^(A) and Y_i^(B) be consumer i's choice when A and when B is
recommended, and define

$$
D_i = \mathbb{1}\{Y_i^{(B)} = B\} - \mathbb{1}\{Y_i^{(A)} = B\}.
$$

### Result

**1. D_i ∈ {0, 1}.** The utility advantage of B over A in each scenario is

$$
U_{iB}-U_{iA} =
\begin{cases}
-\Delta v - \beta + (\varepsilon_{iB}-\varepsilon_{iA}) & \text{if A is recommended},\\
-\Delta v + \beta + (\varepsilon_{iB}-\varepsilon_{iA}) & \text{if B is recommended}.
\end{cases}
$$

Switching the recommendation from A to B raises B's relative utility by 2β ≥ 0,
and the shocks do not change. A consumer who chooses B when A is recommended
therefore also chooses B when B is recommended, so D_i = −1 is impossible. There
are three types of consumer:

| Type | ε_iB − ε_iA | Y^(A) | Y^(B) | D_i |
|---|---|---|---|---|
| Always A | ≤ Δv − β | A | A | 0 |
| Switcher | in (Δv − β, Δv + β] | A | B | 1 |
| Always B | > Δv + β | B | B | 0 |

(Ties have probability zero; the code assigns them to A.)

**2. The estimator is a sample proportion.**

$$
\widehat G = \widehat P(B\mid B) - \widehat P(B\mid A) = \frac{1}{N}\sum_{i=1}^{N} D_i ,
$$

the share of simulated consumers whose choice the recommendation switches.

**3. Its distribution is known exactly.** Since ε_iB − ε_iA follows a standard
logistic distribution, P(D_i = 1) = Λ(β − Δv) − Λ(−β − Δv) = G(Δv, β). The D_i are
iid across consumers, so D_i ~ Bernoulli(G) and

$$
N\widehat G \sim \text{Binomial}(N, G), \qquad
\mathbb{E}[\widehat G] = G, \qquad
\operatorname{Var}(\widehat G) = \frac{G(1-G)}{N}, \qquad
\operatorname{SD}(\widehat G) = \sqrt{\frac{G(1-G)}{N}} .
$$

### Intuition

The recommendation only matters for consumers whose idiosyncratic taste for B
relative to A, ε_iB − ε_iA, lies in a window of width 2β around Δv. Recommending B
moves exactly those consumers from A to B and leaves everyone else unchanged. The
lift is the probability mass of that window. A larger β widens the window; a larger
Δv moves it into the tail of the logistic distribution, where there is less mass.
This is the same pattern as the analytical lift.

### Assumptions this relies on

- **Common random numbers across scenarios.** If the two scenarios used
  independent shocks, Ĝ would be a difference of two independent proportions, D_i
  would not exist at the consumer level, and the variance would be
  [P(B|B)(1 − P(B|B)) + P(B|A)(1 − P(B|A))]/N instead.
- **β ≥ 0.** With β < 0 (outside our scope), switching would run from B to A and
  D_i ∈ {−1, 0}.
- **Utility additive in the recommendation**, with β the same for every consumer
  and shocks that do not depend on the recommendation.
- **iid consumers** within a replication.

### Why it is useful

1. **Exact benchmark for simulation noise.** Unbiasedness and the sampling SD are
   known in closed form for any N, so the simulated spread can be checked against
   theory, not only the mean.
2. **Lower variance.** Common random numbers reduce the SD of Ĝ relative to
   independent draws whenever β > 0. At N = 10,000, the theoretical SD is:

   | Δv | β | G | SD with CRN | SD with independent draws | ratio |
   |---|---|---|---|---|---|
   | 0.25 | 0.5 | 0.2414 | 0.00428 | 0.00681 | 0.63 |
   | 1 | 1 | 0.3808 | 0.00486 | 0.00596 | 0.81 |
   | 2 | 2 | 0.4820 | 0.00500 | 0.00517 | 0.97 |
   | 4 | 2 | 0.1167 | 0.00321 | 0.00328 | 0.98 |

   The gain is largest when the consumer is close to indifferent (small Δv).
3. **Planning N.** Because SD(Ĝ) ≤ 0.5/√N, the N needed for a target precision can
   be chosen in advance. The SD is largest at G = 0.5, and relative precision is
   worst when G is small.
4. **Built-in correctness check.** A consumer with D_i = −1 can only arise from a
   coding error. The script tests for it in every replication and stops if it
   occurs. It never occurred.
5. **Interpretation.** The lift has a direct reading: the share of consumers whose
   purchase the recommendation changes.

### Step 1 validation results

Illustrative configuration (not research parameters): N = 10,000 consumers,
R = 200 replications, Δv ∈ {0.25, 0.50, …, 4.00} (16 values),
β ∈ {0, 0.5, 1, 2}, seed = 20261123; 64 (Δv, β) cells in total.

- **β = 0 (16 cells).** Ĝ = 0 exactly in every replication. With common random
  numbers this holds by construction: both scenarios produce identical choices.
- **β > 0 (48 cells), mean.** The Monte Carlo mean of Ĝ is close to the analytical
  value in every cell:
  - largest absolute deviation 0.00050 (Δv = 0.25, β = 0.5);
  - mean absolute deviation 0.00016;
  - largest relative deviation 0.32% of G.
- **β > 0, deviations relative to noise.** Dividing each deviation by its Monte
  Carlo SE (0.00009 to 0.00036) gives |z| ≤ 1.82 in all 48 cells; none exceeds 1.96,
  and 10 of 48 exceed 1.
  - The deviations are therefore of the size expected from simulation noise.
  - Because the same shocks are reused across cells within a replication, the 48
    z-statistics are positively correlated. They should not be read as 48
    independent tests, and their distribution (mean z = −0.23) should not be
    over-interpreted.
- **β > 0, spread.** The SD of Ĝ across replications divided by the theoretical
  √(G(1 − G)/N) ranges from 0.90 to 1.08 (mean 0.99). With R = 200, the sampling
  error of an estimated SD is about 1/√(2(R − 1)) ≈ 5%, so this range is consistent
  with the formula.
- **Large-N check.** N = 200,000, R = 20, β = 1, seed = 7: Ĝ = 0.38132 vs. 0.38080
  at Δv = 1 (z = 2.00), and 0.10121 vs. 0.10122 at Δv = 3 (z = −0.06). With 20
  replications and two cells, one |z| near 2 is not unusual. This run was a quick
  check, and its outputs were not saved in `outputs/`.
- **Reproducibility.** Re-running with the same seed reproduces the CSV byte for
  byte.
- **Figure.** In `outputs/lift_mc_vs_theory.png`, the simulated points lie on the
  analytical curves (left panel), and the 95% Monte Carlo interval of every
  deviation includes zero (right panel).

**Conclusion.** The simulation reproduces the analytical lift closely, in both mean
and spread, and the observed deviations are consistent with simulation noise. A
finite number of replications cannot prove the absence of bias. What the results
show is that any bias is too small to detect at this precision: below roughly two
Monte Carlo SEs, about 0.0002–0.0007 depending on the cell. Unbiasedness itself
follows from the derivation above (E[D_i] = G), not from the simulation.

---

## Finding 2 — Monte Carlo convergence and sample size

*Source: Step 2, `convergence.py`. Results in `outputs/convergence_results.csv`,
`outputs/convergence_slopes.csv`, `outputs/convergence_sanity_beta0.csv`, and figures
`outputs/convergence_main.png`, `outputs/convergence_normalized_sd.png`,
`outputs/convergence_relative_rmse.png`.*

### Theoretical result

From Finding 1, N·Ĝ_N ~ Binomial(N, G) under common random numbers and β ≥ 0.
Hence, exactly and for every N,

$$
\mathbb{E}[\widehat G_N] = G, \qquad
\operatorname{SD}(\widehat G_N) = \operatorname{RMSE}(\widehat G_N) = \sqrt{\frac{G(1-G)}{N}}
\;\propto\; N^{-1/2},
$$

so log SD = log √(G(1 − G)) − ½ log N: a straight line with slope −1/2 on
log-log axes, whose level is set by G. The SD is largest at G = 0.5, and it can
never exceed 0.5/√N.

### Simulation design

- **Sample sizes:** N ∈ {100, 250, 500, 1,000, 2,500, 5,000, 10,000, 25,000,
  50,000, 100,000}, with R = 1,000 replications per N.
- **Cases:** four illustrative (Δv, β) combinations, (4, 0.5), (3, 1), (2, 1) and
  (2, 2), giving G = 0.018, 0.101, 0.222 and 0.482.
- **Sanity check:** (Δv, β) = (2, 0).

All parameter values are illustrative, not research parameters.

### Simulation evidence

**1. Rate.** The slopes from OLS regressions of log SD on log N (10 points each),
with 95% t-intervals (df = 8):

| (Δv, β) | G | slope | 95% CI |
|---|---|---|---|
| (4, 0.5) | 0.018 | −0.5027 | [−0.5105, −0.4949] |
| (3, 1) | 0.101 | −0.5032 | [−0.5095, −0.4968] |
| (2, 1) | 0.222 | −0.5025 | [−0.5088, −0.4962] |
| (2, 2) | 0.482 | −0.4977 | [−0.5034, −0.4920] |

All four intervals contain −0.5. Regressions of log RMSE give the same slopes to
three decimals, because the bias is negligible relative to the SD.

**2. Level.** In all 40 (N, case) combinations, the simulated SD divided by
√(G(1 − G)/N) lies between 0.96 and 1.04 (mean 1.008). The SD of an estimated SD
based on R = 1,000 draws is about 1/√(2(R − 1)) ≈ 2.2% of its value, so this range
is consistent with sampling noise. √N·SD shows no trend in N and stays within the
approximate 95% band around √(G(1 − G)) (`convergence_normalized_sd.png`). The
simulation therefore matches the theoretical constant as well as the rate. (The
band uses the normal approximation for an estimated SD. For G = 0.018 at N = 100
the Binomial has positive excess kurtosis, so the band there is roughly 12% too
narrow; elsewhere the difference is negligible.)

**3. Bias.** Estimated bias is at most 0.0024 (case (2, 2), N = 100, about 5% of
the SD at that N) and below 0.0004 for all N ≥ 5,000.
- Of the 40 bias z-statistics, 5 exceed 1.96 in absolute value; the largest are
  3.43 and 2.54, both at N = 2,500.
- Within each N the four cases share the same shocks, so their z-statistics are
  correlated.
- Re-running N = 2,500 and N = 50,000 with three other seeds (1, 2 and 3) gave
  |z| ≤ 2.28 with changing signs. This check was not saved in `outputs/`. The large values did not persist and are attributed to
  simulation noise.

**4. β = 0.** Ĝ = 0 exactly in every replication at every N, as implied by
construction (identical choices in both scenarios).

### Sample-size implications

Theory gives the N required for a target precision; the simulation confirms the
formula in the tested range (N = 100 to 100,000).

- **Absolute precision** (the main metric): N = G(1 − G)/RMSE².
  - The requirement is largest near G = 0.5.
  - N = 2,500 guarantees RMSE ≤ 0.01 for any G; N = 10,000 guarantees ≤ 0.005.

- **Relative precision** (secondary): N = (1 − G)/(G · relRMSE²).
  - The requirement explodes as G → 0, so relative RMSE should be interpreted with
    care for small lifts.

| G | N for RMSE 0.01 | N for RMSE 0.005 | N for relRMSE 10% | N for relRMSE 5% |
|---|---|---|---|---|
| 0.018 | 180 | 720 | 5,357 | 21,428 |
| 0.101 | 910 | 3,639 | 888 | 3,552 |
| 0.222 | 1,725 | 6,898 | 352 | 1,406 |
| 0.482 | 2,497 | 9,988 | 108 | 430 |

(Computed from the formulas with the exact G of each case, rounded up.) In the simulation, relative RMSE fell
below 5% at N = 25,000 for G = 0.018 (0.046), against N = 500 for G = 0.482
(0.046), in line with the table. Small lifts are easy to estimate in absolute
terms but hard in relative terms.

### Coverage of the 95% Wald interval (supplementary)

Within each replication, the interval Ĝ ± 1.96 √(Ĝ(1 − Ĝ)/N) was computed. The
Monte Carlo SE of each coverage rate is √(0.95 · 0.05/1000) ≈ 0.007.

- **G = 0.018, N = 100:** coverage is 0.859, because Ĝ = 0 in 13.9% of replications
  (theory: (1 − G)^100 ≈ 0.157). When Ĝ = 0 the interval has zero width and cannot
  contain G > 0.
- **Other cases at N = 100:** coverage is 0.929–0.944.
- **N ≥ 1,000:** coverage is 0.933–0.956 across all cases (mean 0.946).

The Wald interval is unreliable when N·G is small. If the lift is ever estimated
from a small simulated sample, an interval designed for proportions near zero
(for example Wilson or Clopper–Pearson) would be preferable. This was not tested
here.

### Implementation and reproducibility

- **Seeds:** one independent seed stream per N, from
  `numpy.random.SeedSequence(20261124).spawn(10)`.
- **Shocks:** within a replication, one draw of shocks is shared by both
  recommendation scenarios and by all cases.
- **Workload:** 1.94 × 10⁸ simulated consumers in total. Shocks are drawn one
  replication at a time (at most 1.6 MB), and the comparisons are vectorized.
  Runtime is about 8 s.
- **Reuse:** the Step 1 functions are imported unchanged.
- **Reproducibility:** re-running reproduces `convergence_results.csv` byte for
  byte.

### Scope

The rate and level results are theorems for this DGP (Finding 1). The simulation
confirms them numerically for the tested DGP, four illustrative (Δv, β) cases, and
N between 100 and 100,000. It does not establish behavior outside this DGP (e.g.
heterogeneous β, non-Gumbel shocks, β < 0) or for parameter values not tested.

---

## Finding 3 — Incremental platform profit

*Source: Step 3, `profit_simulation.py`. Results in `outputs/profit_results.csv` and
`outputs/profit_identity_check.csv`. Figures: `outputs/profit_main.png` and
`outputs/profit_deviation.png`.*

### Setup

The DGP is the same as in Findings 1–2. Commissions are C_A = 1 (normalization)
and C_B = 1 + ΔC. Consumer i's commission revenue under recommendation
s ∈ {A, B} is

$$
\pi_i^{(s)} = C_A\,\mathbb{1}\{Y_i^{(s)}=A\} + C_B\,\mathbb{1}\{Y_i^{(s)}=B\},
$$

and the simulated incremental profit is

$$
\widehat{\Delta\pi}
= \frac{1}{N}\sum_{i=1}^{N}\pi_i^{(B)} - \frac{1}{N}\sum_{i=1}^{N}\pi_i^{(A)} .
$$

Fixed and token costs are identical across recommendations by assumption, so they
cancel and are not simulated.

### Theoretical result

**Exact identity.** If each consumer buys exactly one product, then
1{Y_i^(s) = A} = 1 − 1{Y_i^(s) = B}, and

$$
\pi_i^{(s)} = C_A + \Delta C\,\mathbb{1}\{Y_i^{(s)}=B\}.
$$

Taking the difference between the two scenarios,

$$
\pi_i^{(B)}-\pi_i^{(A)} = \Delta C\, D_i
\qquad\text{for every consumer } i,
$$

and averaging over consumers,

$$
\widehat{\Delta\pi} = \Delta C\,\widehat G
\qquad\text{in every simulated sample.}
$$

This is an algebraic identity, not an equality in expectation. It requires only:
1. exactly one product purchased per consumer;
2. commissions C_A and C_B fixed and common to all consumers;
3. commission revenue earned on the purchased product.

It does not require common random numbers or β ≥ 0. With independent shocks across
scenarios, or with β < 0, it would still hold, with D_i able to take the values
−1, 0 and 1.

**Moments.** Since E[Ĝ] = G (Finding 1),

$$
\mathbb{E}\bigl[\widehat{\Delta\pi}\bigr] = \Delta C\cdot G(\Delta v,\beta).
$$

Under common random numbers and β ≥ 0, Finding 1 gives
SD(Ĝ) = √(G(1 − G)/N). Hence, for ΔC > 0,

$$
\operatorname{SD}\bigl(\widehat{\Delta\pi}\bigr) = \Delta C\,\sqrt{\frac{G(1-G)}{N}} .
$$

**Role of the simulation design.** Common random numbers and β ≥ 0 do not affect the
identity, but they do determine two things:
- **Switching interpretation:** D_i ∈ {0, 1}, so incremental profit comes only from
  consumers who switch from A to B, each contributing exactly ΔC.
- **SD formula:** the expression above depends on this binary structure of D_i.

### Simulation design

- **Grids (illustrative, not research parameters):** Δv ∈ {0.25, 0.50, …, 4.00} and
  β ∈ {0, 0.5, 1, 2} (the Step 1 grids), and ΔC ∈ {0.25, 0.5, 1.0}; 192 cells.
- **Monte Carlo:** N = 10,000 consumers, R = 1,000 replications, seed = 20261125.
- **Common random numbers:** shocks are shared across the two scenarios, as in
  Steps 1–2.
- **Two computations of Δπ̂ in every sample:**
  1. directly from consumer-level commission revenues;
  2. as ΔC × Ĝ, with Ĝ from Step 1's `estimate_lift`.

### Simulation evidence

**1. Exact identity.**

| Check | Maximum absolute discrepancy |
|---|---|
| Consumer level: (π_i^(B) − π_i^(A)) − ΔC·D_i | 0 (exactly) |
| Sample level: Δπ̂ (revenues) − ΔC·Ĝ, over 192,000 samples | 2.2 × 10⁻¹⁶ |
| Means over R replications | 1.1 × 10⁻¹⁶ |

The sample-level discrepancies are floating-point rounding, about one machine
epsilon. The consumer-level discrepancy is exactly zero because the chosen values
of ΔC are exactly representable in binary.

**2. Agreement with the benchmark (β > 0, 144 cells).**
- **Bias:** the largest absolute bias is 0.00030 (Δv = 3, β = 2, ΔC = 1), and no
  bias exceeds about 0.20% of ΔC·G (maximum 0.204%).
- **Spread:** the simulated SD divided by ΔC·√(G(1 − G)/N) ranges from 0.956 to
  1.037 (mean 0.994).
- **Relative RMSE:** between 0.6% and 7.5%. It is undefined for β = 0, where the
  benchmark is zero.
- **Figure:** in `profit_main.png`, the simulated means lie on the theoretical
  curves.

**3. Deviations relative to noise.** Bias z-statistics are identical across ΔC up
to floating-point rounding (see point 5), so there are 48 distinct values, one per (Δv, β) pair.
- One exceeds 1.96 in absolute value: |z| = 2.18 (z = −2.18) at (Δv, β) = (3, 2). About 2.4
  would be expected at the 5% level.
- The 48 values are positively correlated, because shocks are shared across cells
  within a replication.
- The deviations are consistent with Monte Carlo noise. As in Findings 1–2, this
  does not prove zero bias; unbiasedness follows from the identity together with
  Finding 1.

**4. β = 0 (48 cells).** Δπ̂ = 0 exactly in every replication, for every ΔC. With
common random numbers both scenarios produce identical choices: without
recommendation influence, the recommendation has no profit value, whatever the
commission differential.

**5. Role of ΔC.** Within a replication, all ΔC values share the same Ĝ, and
Δπ̂ = ΔC·Ĝ exactly.
- **What ΔC changes:** the mean, bias, SD, RMSE and Monte Carlo SE all scale
  proportionally with ΔC.
- **What ΔC does not change:** z-statistics and relative RMSE are identical across
  ΔC up to floating-point rounding (about 10⁻¹²; verified for all 48 pairs).
- **Implication:** ΔC determines the magnitude of the platform's incentive but adds
  no independent simulation information. The 144 cells with β > 0 amount to 48
  independent validations of the lift, each rescaled three times.

### Scope and limitations

- **Identity:** it would fail if a consumer could buy nothing (an outside option),
  if commissions or prices varied across consumers, or if revenue did not depend
  only on the purchased product.
- **Costs:** fixed and token costs are assumed identical across recommendations
  and are not simulated.
- **What was not simulated:** ΔC ≤ 0. ΔC = 0 gives Δπ = 0 trivially, and C_B < C_A
  is the case in which incentives and preferences are aligned.
- **Coverage:** the validation covers this DGP and the illustrative grids above, at
  one sample size (N = 10,000).
- **Convergence in N:** this is a theoretical implication, not a simulation result
  of Step 3. Because Δπ̂ = ΔC·Ĝ exactly, the convergence results of Finding 2 carry
  over: for ΔC > 0, SD(Δπ̂) = ΔC·√(G(1 − G)/N) ∝ N^(−1/2). Convergence of Δπ̂ in N
  was not independently simulated.
