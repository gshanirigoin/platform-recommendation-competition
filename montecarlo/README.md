# Monte Carlo simulations

Work separate from the paper (`../paper/`). Nothing here modifies the paper.

- **`findings.md`:** the detailed findings (1–3), with derivations, evidence and
  scope.
- **`findings_summary.md`:** a short summary.
- **CSV outputs:** not versioned in Git. Re-run the three scripts (about 21 s in
  total) to regenerate them.

## Step 1 — Recommendation Lift (`lift_simulation.py`)

**DGP.** U_ij = v_j + β r_ij + ε_ij, with ε_iA, ε_iB iid Gumbel(0, 1), v_B = 0,
v_A = Δv > 0, β ≥ 0, and r_iA + r_iB = 1. Each consumer chooses the product with
the highest utility.

**Counterfactuals.** Every simulated consumer is evaluated under "recommend A" and
"recommend B" with the **same** shocks ε, so only the recommendation changes.

**Estimator.** For one replication of N consumers,
Ĝ = (share choosing B | recommend B) − (share choosing B | recommend A).
**Benchmark:** G = 1/(1+e^{Δv−β}) − 1/(1+e^{Δv+β}).

**Reported per (Δv, β) cell** (`outputs/lift_results.csv`):

| column | meaning |
|---|---|
| `p_B_given_A_mc`, `p_B_given_B_mc` | Monte Carlo mean of the two shares |
| `*_theory` | logit values |
| `lift_mc_mean`, `lift_theory`, `bias` | mean of Ĝ across R replications, G, and their difference |
| `lift_sd_across_reps` | SD of Ĝ across replications: the uncertainty of a single study with N consumers |
| `lift_sd_theory` | √(G(1−G)/N), the theoretical value of that SD |
| `lift_mcse` | Monte Carlo SE of the mean = SD/√R |
| `z_bias` | bias / MCSE |

With shared shocks and β ≥ 0, anyone who buys B when A is recommended also buys B
when B is recommended. Ĝ is therefore the share of consumers whose choice is
switched by the recommendation, which gives the SD formula √(G(1−G)/N) above. The
script checks this property in every replication and stops if it fails.

Within a replication, the same shocks are also reused across the (Δv, β) grid
(common random numbers). Each cell remains a valid estimator; estimates across
cells are positively correlated.

**Run** (from the project root):

```bash
.venv/bin/python montecarlo/lift_simulation.py                       # illustrative defaults
.venv/bin/python montecarlo/lift_simulation.py --N 5000 --R 100 --seed 1 --dv 0.5 1 2 4 --beta 0 1 2
```

Defaults (`ILLUSTRATIVE_CONFIG`): N = 10,000, R = 200, Δv ∈ {0.25, 0.50, …, 4.00},
β ∈ {0, 0.5, 1, 2}, seed = 20261123. **These values are illustrative, not research
parameters.** β = 0 is included as a check: the lift must be exactly 0.

Outputs: `outputs/lift_results.csv` and `outputs/lift_mc_vs_theory.png`. Both are
regenerated on every run. Runtime is about 1 s. The same seed reproduces the CSV
byte for byte; byte-identical PNGs also require the same matplotlib version.

## Step 2 — Convergence in N (`convergence.py`)

Reuses the Step 1 functions. N ∈ {100, 250, 500, 1k, 2.5k, 5k, 10k, 25k, 50k, 100k},
R = 1,000 per N, illustrative cases (Δv, β) ∈ {(4, 0.5), (3, 1), (2, 1), (2, 2)},
plus (2, 0) as a β = 0 sanity check. The same shocks are used in both
recommendation scenarios and across cases within a replication. Each N gets an
independent seed stream (`SeedSequence(20261124).spawn`). Total ≈ 1.94×10⁸
simulated consumers; shocks are drawn one replication at a time. Runtime is about
8 s.

```bash
.venv/bin/python montecarlo/convergence.py
```

Outputs:
- `outputs/convergence_results.csv`: per (N, case), the mean, bias, MCSE, SD vs.
  theory, RMSE, MAE, relative RMSE, √N·SD, coverage of the 95% Wald interval, and
  share of Ĝ = 0.
- `outputs/convergence_slopes.csv`: OLS slope of log SD and log RMSE on log N, with
  a 95% t-CI.
- `outputs/convergence_sanity_beta0.csv`: the β = 0 sanity check.
- Figures: `convergence_main.png` (main), `convergence_relative_rmse.png`,
  `convergence_normalized_sd.png`.

## Step 3 — Incremental platform profit (`profit_simulation.py`)

Same DGP and common random numbers as Steps 1–2; reuses `draw_shocks`,
`simulate_choices`, `estimate_lift` and `theoretical_lift`. Commissions: C_A = 1
(normalization), C_B = 1 + ΔC with ΔC ∈ {0.25, 0.5, 1.0}. Grid: the Step 1 grids of
Δv and β, giving 192 cells. N = 10,000, R = 1,000, seed = 20261125. All values are
illustrative. Runtime is about 12 s.

Incremental profit is computed two ways in every sample: (1) directly from
consumer-level commission revenues, and (2) as ΔC × Ĝ from `estimate_lift`. The
discrepancy is reported.

```bash
.venv/bin/python montecarlo/profit_simulation.py
```

Outputs:
- `outputs/profit_results.csv`
- `outputs/profit_identity_check.csv`
- Figures: `outputs/profit_main.png`, `outputs/profit_deviation.png`
