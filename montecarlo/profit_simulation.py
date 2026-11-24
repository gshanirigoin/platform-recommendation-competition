"""
Monte Carlo Step 3: incremental platform profit from recommending B rather than A.

DGP (identical to Steps 1-2, functions reused from `lift_simulation.py`):
    U_ij = v_j + beta * r_ij + eps_ij,  eps iid Gumbel(0, 1),  v_B = 0,  v_A = dv > 0.
Each consumer is evaluated under "recommend A" and "recommend B" with the same
shocks (common random numbers).

Commissions: C_A = 1 (normalization), C_B = 1 + dC.

Consumer-level profit under recommendation s in {A, B}:
    pi_i^(s) = C_A * 1{Y_i^(s) = A} + C_B * 1{Y_i^(s) = B}
Simulated incremental profit (one replication):
    dpi_hat = mean_i pi_i^(B) - mean_i pi_i^(A)
Theoretical benchmark:
    dpi = dC * G(dv, beta)

Exact identity checked in every replication: pi_i^(B) - pi_i^(A) = dC * D_i, so
dpi_hat = dC * G_hat holds in each simulated sample, not only in expectation.
The identity is algebraic: it needs only one purchase per consumer, fixed
commissions common to all consumers, and revenue earned on the purchased product.
Common random numbers and beta >= 0 are not required for it; they make
D_i in {0, 1} (switchers only), which matters for the SD formula.
Incremental profit is computed two ways: (1) directly from simulated
commission revenues, and (2) as dC times the lift from Step 1's
`estimate_lift`. The maximum discrepancy is reported.

All parameter values are illustrative, not research design choices.

Usage (from the project root):
    .venv/bin/python montecarlo/profit_simulation.py
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lift_simulation import (  # noqa: E402
    ILLUSTRATIVE_CONFIG,
    draw_shocks,
    estimate_lift,
    simulate_choices,
    theoretical_lift,
)

# ---------------------------------------------------------------------------
# Configuration (illustrative)
# ---------------------------------------------------------------------------
N = 10_000
R = 1_000
DV_GRID = ILLUSTRATIVE_CONFIG["dv_grid"]       # same grid as Step 1
BETA_GRID = ILLUSTRATIVE_CONFIG["beta_grid"]   # same grid as Step 1
C_A = 1.0                                      # normalization
DC_GRID = [0.25, 0.5, 1.0]                     # commission differential
SEED = 20261125

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
PREFIX = "profit_"


# ---------------------------------------------------------------------------
# Consumer-level profit
# ---------------------------------------------------------------------------
def consumer_profits(chose_B: np.ndarray, c_A: float, c_B: float) -> np.ndarray:
    """pi_i = C_A * 1{Y_i = A} + C_B * 1{Y_i = B}."""
    return np.where(chose_B, c_B, c_A)


def incremental_profit_direct(shocks, dv, beta, c_A, c_B) -> tuple[float, float]:
    """Return (dpi_hat from revenues, max consumer-level identity error)."""
    chose_B_if_rec_A = simulate_choices(shocks, dv, beta, "A")
    chose_B_if_rec_B = simulate_choices(shocks, dv, beta, "B")
    pi_A = consumer_profits(chose_B_if_rec_A, c_A, c_B)
    pi_B = consumer_profits(chose_B_if_rec_B, c_A, c_B)
    # Consumer-level identity: pi_i^(B) - pi_i^(A) = dC * D_i
    D = chose_B_if_rec_B.astype(float) - chose_B_if_rec_A.astype(float)
    consumer_err = float(np.max(np.abs((pi_B - pi_A) - (c_B - c_A) * D)))
    return float(pi_B.mean() - pi_A.mean()), consumer_err


def theoretical_incremental_profit(dv, beta, dC):
    return dC * theoretical_lift(dv, beta)


# ---------------------------------------------------------------------------
# Monte Carlo driver
# ---------------------------------------------------------------------------
def run(n, n_reps, dv_grid, beta_grid, dc_grid, c_A, seed):
    rng = np.random.default_rng(seed)
    cells = [(dv, beta, dC) for beta in beta_grid for dv in dv_grid for dC in dc_grid]
    direct = {c: np.empty(n_reps) for c in cells}
    via_lift = {c: np.empty(n_reps) for c in cells}
    max_sample_gap = 0.0      # |dpi_hat_direct - dC * G_hat| over all samples
    max_consumer_gap = 0.0    # consumer-level identity error over all consumers

    for r in range(n_reps):
        shocks = draw_shocks(rng, n)          # shared by all cells and scenarios
        for dv in dv_grid:
            for beta in beta_grid:
                g_hat = estimate_lift(shocks, dv, beta)["lift"]   # Step 1 path
                for dC in dc_grid:
                    d_hat, c_err = incremental_profit_direct(shocks, dv, beta,
                                                             c_A, c_A + dC)
                    direct[(dv, beta, dC)][r] = d_hat
                    via_lift[(dv, beta, dC)][r] = dC * g_hat
                    max_sample_gap = max(max_sample_gap, abs(d_hat - dC * g_hat))
                    max_consumer_gap = max(max_consumer_gap, c_err)
    return cells, direct, via_lift, max_sample_gap, max_consumer_gap


def summarize(cells, direct, n) -> list[dict]:
    rows = []
    for dv, beta, dC in cells:
        x = direct[(dv, beta, dC)]
        G = float(theoretical_lift(dv, beta))
        th = dC * G
        mean = x.mean()
        sd = x.std(ddof=1)
        mcse = sd / math.sqrt(len(x))
        rmse = math.sqrt(np.mean((x - th) ** 2))
        rows.append({
            "dv": dv, "beta": beta, "dC": dC, "C_A": C_A, "C_B": C_A + dC,
            "N": n, "R": len(x),
            "G_theory": G,
            "dpi_theory": th,
            "dpi_mc_mean": mean,
            "bias": mean - th,
            "sd": sd,
            # From Finding 1: SD(dC * G_hat) = dC * sqrt(G(1-G)/N)
            "sd_theory": dC * math.sqrt(G * (1 - G) / n),
            "rmse": rmse,
            "mcse": mcse,
            "z_bias": (mean - th) / mcse if mcse > 0 else 0.0,
            # Relative RMSE only where the benchmark is nonzero (beta > 0)
            "rel_rmse": rmse / th if th > 0 else float("nan"),
        })
    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_csv(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_main(rows, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    betas = sorted({r["beta"] for r in rows})
    dcs = sorted({r["dC"] for r in rows})
    dv_fine = np.linspace(0, max(r["dv"] for r in rows), 300)
    fig, axes = plt.subplots(1, len(betas), figsize=(4 * len(betas), 4.4),
                             sharey=True)
    for ax, beta in zip(axes, betas):
        for k, dC in enumerate(dcs):
            sub = sorted((r for r in rows if r["beta"] == beta and r["dC"] == dC),
                         key=lambda r: r["dv"])
            ax.plot(dv_fine, theoretical_incremental_profit(dv_fine, beta, dC),
                    color=f"C{k}", lw=1.3, label=rf"theory, $\Delta C$={dC:g}")
            ax.plot([r["dv"] for r in sub], [r["dpi_mc_mean"] for r in sub], "o",
                    color=f"C{k}", ms=3.5, label=rf"Monte Carlo, $\Delta C$={dC:g}")
        ax.set_title(rf"$\beta$ = {beta:g}")
        ax.set_xlabel(r"Intrinsic preference differential $\Delta v$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(r"Incremental profit $\Delta\pi = \pi(B)-\pi(A)$")
    axes[-1].legend(fontsize=7, loc="upper right")
    fig.suptitle(rf"Incremental platform profit from recommending B "
                 rf"($C_A$=1; illustrative parameters; N={N:,}, R={R:,})",
                 fontsize=10)
    fig.text(0.01, 0.01, "Lines: theory ΔC·G(Δv,β). Points: mean of the Monte "
             "Carlo estimate across replications. Values in commission units per "
             "consumer.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_diagnostic(rows, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    betas = sorted({r["beta"] for r in rows})
    dcs = sorted({r["dC"] for r in rows})
    fig, axes = plt.subplots(1, len(betas), figsize=(4 * len(betas), 4.2),
                             sharey=True)
    for ax, beta in zip(axes, betas):
        for k, dC in enumerate(dcs):
            sub = sorted((r for r in rows if r["beta"] == beta and r["dC"] == dC),
                         key=lambda r: r["dv"])
            dv = np.array([r["dv"] for r in sub]) + 0.04 * (k - 1)
            ax.errorbar(dv, [r["bias"] for r in sub],
                        yerr=[1.96 * r["mcse"] for r in sub], fmt="o", ms=3,
                        capsize=2, color=f"C{k}", label=rf"$\Delta C$={dC:g}")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(rf"$\beta$ = {beta:g}")
        ax.set_xlabel(r"$\Delta v$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Monte Carlo mean − theory")
    axes[-1].legend(fontsize=7)
    fig.suptitle("Deviation of simulated incremental profit from ΔC·G "
                 "(bars: ±1.96 Monte Carlo SE)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    cells, direct, via_lift, max_sample_gap, max_consumer_gap = run(
        N, R, DV_GRID, BETA_GRID, DC_GRID, C_A, SEED)
    elapsed = time.time() - t0
    rows = summarize(cells, direct, N)

    # Identity check across all summaries as well
    max_mean_gap = max(abs(direct[c].mean() - via_lift[c].mean()) for c in cells)

    pos = [r for r in rows if r["beta"] > 0]
    zero = [r for r in rows if r["beta"] == 0]
    z = np.array([r["z_bias"] for r in pos])
    sd_ratio = np.array([r["sd"] / r["sd_theory"] for r in pos])

    print(f"Step 3 (illustrative): N={N}, R={R}, seed={SEED}, C_A={C_A}, "
          f"dC grid={DC_GRID}")
    print(f"dv grid={DV_GRID}\nbeta grid={BETA_GRID}")
    print(f"{len(cells)} cells; simulation time {elapsed:.1f} s\n")
    print("Exact identity dpi_hat = dC * G_hat:")
    print(f"  max |direct - dC*G_hat| over all {len(cells) * R:,} samples: "
          f"{max_sample_gap:.3e}")
    print(f"  max consumer-level |(pi_B - pi_A) - dC*D_i|: {max_consumer_gap:.3e}")
    print(f"  max |difference of the R-means|: {max_mean_gap:.3e}\n")
    print(f"beta = 0 cells ({len(zero)}): max |dpi_hat| = "
          f"{max(np.max(np.abs(direct[(r['dv'], r['beta'], r['dC'])])) for r in zero)}")
    print(f"beta > 0 cells ({len(pos)}): max |bias| = "
          f"{max(abs(r['bias']) for r in pos):.6f}; max |bias|/theory = "
          f"{max(abs(r['bias']) / r['dpi_theory'] for r in pos):.4%}; "
          f"max |z| = {np.max(np.abs(z)):.2f}; #|z|>1.96 = {(np.abs(z) > 1.96).sum()}")
    print(f"  SD / theoretical SD: min {sd_ratio.min():.3f}, max {sd_ratio.max():.3f}, "
          f"mean {sd_ratio.mean():.3f}\n")

    print(f"{'beta':>4} {'dv':>5} {'dC':>5} {'theory':>8} {'MC mean':>8} {'bias':>9} "
          f"{'SD':>8} {'RMSE':>8} {'MCSE':>8} {'z':>6} {'relRMSE':>7}")
    for r in rows:
        if r["dv"] in (0.5, 1.0, 2.0, 4.0):
            print(f"{r['beta']:>4g} {r['dv']:>5g} {r['dC']:>5g} {r['dpi_theory']:>8.5f} "
                  f"{r['dpi_mc_mean']:>8.5f} {r['bias']:>9.6f} {r['sd']:>8.5f} "
                  f"{r['rmse']:>8.5f} {r['mcse']:>8.6f} {r['z_bias']:>6.2f} "
                  f"{r['rel_rmse']:>7.4f}")
    print("  (subset of dv values shown; full table in the CSV)")

    save_csv(rows, OUTPUT_DIR / f"{PREFIX}results.csv")
    save_csv([{"max_abs_direct_minus_dC_Ghat_per_sample": max_sample_gap,
               "max_abs_consumer_level_identity_error": max_consumer_gap,
               "max_abs_difference_of_means": max_mean_gap,
               "n_samples_checked": len(cells) * R,
               "N": N, "R": R, "seed": SEED}],
             OUTPUT_DIR / f"{PREFIX}identity_check.csv")
    plot_main(rows, OUTPUT_DIR / f"{PREFIX}main.png")
    plot_diagnostic(rows, OUTPUT_DIR / f"{PREFIX}deviation.png")
    print(f"\nOutputs written to {OUTPUT_DIR} with prefix '{PREFIX}'")


if __name__ == "__main__":
    main()
