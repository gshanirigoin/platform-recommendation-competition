"""
Monte Carlo Step 2: convergence of the Recommendation Lift estimator as N grows.

Same DGP and estimator as Step 1 (`lift_simulation.py`, whose functions are
reused). For each sample size N in N_GRID, R replications are run. In each
replication, one set of Gumbel(0, 1) shocks for N consumers is drawn and used for
both recommendation scenarios (common random numbers, so Finding 1 applies) and
for all parameter combinations.

Theory (Finding 1, `findings.md`): N * G_hat ~ Binomial(N, G), so G_hat is
unbiased with SD(G_hat) = sqrt(G(1 - G) / N), which falls at rate 1/sqrt(N).

Computational load: sum(N_GRID) = 194,350 consumers per replication; with
R = 1,000 that is 1.94e8 consumers (3.9e8 Gumbel draws). Shocks are drawn one
replication at a time (at most 100,000 x 2 floats = 1.6 MB), so memory stays small.

Random seeds: one independent child stream per N, spawned from SEED with
numpy's SeedSequence. Results for each N are therefore independent across N and
reproducible.

The parameter values below are illustrative, not research parameters.

Usage (from the project root):
    .venv/bin/python montecarlo/convergence.py
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lift_simulation import draw_shocks, estimate_lift, theoretical_lift  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration (illustrative; approved for Step 2)
# ---------------------------------------------------------------------------
N_GRID = [100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000]
R = 1_000
MAIN_CASES = [(4.0, 0.5), (3.0, 1.0), (2.0, 1.0), (2.0, 2.0)]   # (dv, beta)
SANITY_CASE = (2.0, 0.0)                                        # beta = 0 check
SEED = 20261124
Z95 = 1.959963984540054

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# Two-sided 97.5% Student-t quantiles for the slope CI (df = number of N values - 2)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
        15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate_estimates(n_grid, n_reps, cases, seed) -> dict:
    """Return {(N, dv, beta): array of R lift estimates}."""
    child_seeds = np.random.SeedSequence(seed).spawn(len(n_grid))
    estimates = {(N, dv, beta): np.empty(n_reps)
                 for N in n_grid for (dv, beta) in cases}
    for N, child in zip(n_grid, child_seeds):
        rng = np.random.default_rng(child)
        for r in range(n_reps):
            shocks = draw_shocks(rng, N)                 # shared by all cases
            for dv, beta in cases:
                estimates[(N, dv, beta)][r] = estimate_lift(shocks, dv, beta)["lift"]
    return estimates


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def summarize(estimates: dict) -> list[dict]:
    rows = []
    for (N, dv, beta), g_hat in estimates.items():
        G = float(theoretical_lift(dv, beta))
        R_ = len(g_hat)
        err = g_hat - G
        mean = g_hat.mean()
        sd = g_hat.std(ddof=1)
        sd_theory = math.sqrt(G * (1 - G) / N)
        rmse = math.sqrt(np.mean(err ** 2))
        mcse = sd / math.sqrt(R_)
        # Nominal 95% Wald interval computed within each replication
        half = Z95 * np.sqrt(g_hat * (1 - g_hat) / N)
        covered = (g_hat - half <= G) & (G <= g_hat + half)
        rows.append({
            "N": N, "dv": dv, "beta": beta, "R": R_,
            "G_theory": G,
            "mc_mean": mean,
            "bias": mean - G,
            "mcse_mean": mcse,
            "z_bias": (mean - G) / mcse if mcse > 0 else 0.0,
            "sd": sd,
            "sd_theory": sd_theory,
            "sd_ratio": sd / sd_theory if sd_theory > 0 else float("nan"),
            "rmse": rmse,
            "mae": float(np.mean(np.abs(err))),
            # MAE expected if G_hat were normal: SD * sqrt(2/pi)
            "mae_normal_approx": sd_theory * math.sqrt(2 / math.pi),
            "rel_rmse": rmse / G if G > 0 else float("nan"),
            "sqrtN_sd": math.sqrt(N) * sd,
            "sqrt_G1mG": math.sqrt(G * (1 - G)),
            "coverage95": float(covered.mean()),
            "coverage_mcse": math.sqrt(0.95 * 0.05 / R_),
            "share_ghat_zero": float(np.mean(g_hat == 0)),
        })
    return rows


def fit_slopes(rows: list[dict], cases) -> list[dict]:
    """OLS of log(SD) and log(RMSE) on log(N) for each case, with 95% t-CI."""
    out = []
    for dv, beta in cases:
        sub = sorted((r for r in rows if r["dv"] == dv and r["beta"] == beta),
                     key=lambda r: r["N"])
        x = np.log([r["N"] for r in sub])
        res = {"dv": dv, "beta": beta, "G_theory": sub[0]["G_theory"]}
        for metric in ("sd", "rmse"):
            y = np.log([r[metric] for r in sub])
            X = np.column_stack([np.ones_like(x), x])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ coef
            df = len(x) - 2
            s2 = resid @ resid / df
            se = math.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
            t = T975[df]
            res[f"slope_{metric}"] = coef[1]
            res[f"slope_{metric}_se"] = se
            res[f"slope_{metric}_ci_low"] = coef[1] - t * se
            res[f"slope_{metric}_ci_high"] = coef[1] + t * se
            # Implied constant: exp(intercept) vs sqrt(G(1-G))
            res[f"const_{metric}"] = math.exp(coef[0])
        res["const_theory"] = math.sqrt(res["G_theory"] * (1 - res["G_theory"]))
        out.append(res)
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def case_label(dv, beta, G):
    return rf"$\Delta v$={dv:g}, $\beta$={beta:g} (G={G:.3f})"


def plot_main(rows, cases, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_fine = np.logspace(np.log10(min(N_GRID)), np.log10(max(N_GRID)), 100)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, metric, title in zip(axes, ("sd", "rmse"),
                                 ("SD across replications", "RMSE")):
        for k, (dv, beta) in enumerate(cases):
            sub = sorted((r for r in rows if r["dv"] == dv and r["beta"] == beta),
                         key=lambda r: r["N"])
            G = sub[0]["G_theory"]
            ax.plot(n_fine, np.sqrt(G * (1 - G) / n_fine), color=f"C{k}", lw=1.2,
                    label=case_label(dv, beta, G))
            ax.plot([r["N"] for r in sub], [r[metric] for r in sub], "o",
                    color=f"C{k}", ms=5)
        # Slope -1/2 reference, placed below the curves
        ref = 0.05 / np.sqrt(n_fine)
        ax.plot(n_fine, ref, "k--", lw=1, label="reference slope −1/2")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of simulated consumers N")
        ax.set_title(f"{title} (points) vs. theory " + r"$\sqrt{G(1-G)/N}$ (lines)")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel(r"Error of $\widehat G_N$")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Convergence of the recommendation lift estimator "
                 f"(illustrative parameters, R={R:,} replications per N)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_supplementary(rows, cases, path_rel, path_norm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Relative RMSE
    fig, ax = plt.subplots(figsize=(7, 5))
    n_fine = np.logspace(np.log10(min(N_GRID)), np.log10(max(N_GRID)), 100)
    for k, (dv, beta) in enumerate(cases):
        sub = sorted((r for r in rows if r["dv"] == dv and r["beta"] == beta),
                     key=lambda r: r["N"])
        G = sub[0]["G_theory"]
        ax.plot(n_fine, np.sqrt((1 - G) / (G * n_fine)), color=f"C{k}", lw=1.2,
                label=case_label(dv, beta, G))
        ax.plot([r["N"] for r in sub], [r["rel_rmse"] for r in sub], "o",
                color=f"C{k}", ms=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of simulated consumers N")
    ax.set_ylabel(r"Relative RMSE = RMSE / G")
    ax.set_title("Relative RMSE (points) vs. theory " + r"$\sqrt{(1-G)/(GN)}$ (lines)",
                 fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path_rel, dpi=150)
    plt.close(fig)

    # 2. Normalized SD
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for k, (dv, beta) in enumerate(cases):
        sub = sorted((r for r in rows if r["dv"] == dv and r["beta"] == beta),
                     key=lambda r: r["N"])
        G = sub[0]["G_theory"]
        Ns = np.array([r["N"] for r in sub])
        y = np.array([r["sqrtN_sd"] for r in sub])
        # Approximate 95% band for an SD estimated from R draws: +-1.96/sqrt(2(R-1))
        band = Z95 / math.sqrt(2 * (R - 1)) * math.sqrt(G * (1 - G))
        ax.axhline(math.sqrt(G * (1 - G)), color=f"C{k}", lw=1.2,
                   label=case_label(dv, beta, G))
        ax.fill_between([Ns.min(), Ns.max()], math.sqrt(G * (1 - G)) - band,
                        math.sqrt(G * (1 - G)) + band, color=f"C{k}", alpha=0.12)
        ax.plot(Ns, y, "o", color=f"C{k}", ms=5)
    ax.set_xscale("log")
    ax.set_xlabel("Number of simulated consumers N")
    ax.set_ylabel(r"$\sqrt{N}\,\mathrm{SD}(\widehat G_N)$")
    ax.set_ylim(0, 0.6)
    ax.set_title(r"Normalized SD (points) vs. $\sqrt{G(1-G)}$ (lines; shaded: "
                 r"approx. 95% band for an SD from R draws)", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(path_norm, dpi=150)
    plt.close(fig)


def print_tables(rows, slopes, sanity_rows):
    print(f"{'dv':>4} {'beta':>4} {'N':>7} {'mean':>8} {'bias':>9} {'z':>6} "
          f"{'SD':>8} {'SDratio':>7} {'RMSE':>8} {'MAE':>8} {'relRMSE':>7} "
          f"{'cover':>6} {'P(G^=0)':>7}")
    for r in rows:
        print(f"{r['dv']:>4g} {r['beta']:>4g} {r['N']:>7d} {r['mc_mean']:>8.5f} "
              f"{r['bias']:>9.6f} {r['z_bias']:>6.2f} {r['sd']:>8.5f} "
              f"{r['sd_ratio']:>7.3f} {r['rmse']:>8.5f} {r['mae']:>8.5f} "
              f"{r['rel_rmse']:>7.3f} {r['coverage95']:>6.3f} "
              f"{r['share_ghat_zero']:>7.3f}")
    print("\nSlopes of log(error) on log(N) (theory: -0.5), 95% t-CI")
    for s in slopes:
        print(f"dv={s['dv']:g}, beta={s['beta']:g}: "
              f"SD slope {s['slope_sd']:.4f} [{s['slope_sd_ci_low']:.4f}, "
              f"{s['slope_sd_ci_high']:.4f}], RMSE slope {s['slope_rmse']:.4f} "
              f"[{s['slope_rmse_ci_low']:.4f}, {s['slope_rmse_ci_high']:.4f}]; "
              f"implied constant {s['const_sd']:.4f} vs sqrt(G(1-G)) "
              f"{s['const_theory']:.4f}")
    print("\nSanity check, beta = 0 (lift must be exactly 0 at every N):")
    print("  max |G_hat| over all N and replications =",
          max(abs(r["mc_mean"]) for r in sanity_rows),
          "; max SD =", max(r["sd"] for r in sanity_rows))


def main() -> None:
    cases = MAIN_CASES + [SANITY_CASE]
    t0 = time.time()
    estimates = simulate_estimates(N_GRID, R, cases, SEED)
    elapsed = time.time() - t0

    # Exact zero check for beta = 0 on the raw draws, not only the mean
    zero_ok = all(np.all(estimates[(N, *SANITY_CASE)] == 0) for N in N_GRID)

    rows_all = summarize(estimates)
    main_rows = [r for r in rows_all if (r["dv"], r["beta"]) in MAIN_CASES]
    sanity_rows = [r for r in rows_all if (r["dv"], r["beta"]) == SANITY_CASE]
    main_rows.sort(key=lambda r: (MAIN_CASES.index((r["dv"], r["beta"])), r["N"]))
    slopes = fit_slopes(main_rows, MAIN_CASES)

    print(f"Simulation time: {elapsed:.1f} s  (N grid {N_GRID}, R={R}, seed={SEED})\n")
    print_tables(main_rows, slopes, sanity_rows)
    print("  all beta=0 estimates exactly zero:", zero_ok)

    save_csv(main_rows, OUTPUT_DIR / "convergence_results.csv")
    save_csv(sanity_rows, OUTPUT_DIR / "convergence_sanity_beta0.csv")
    save_csv(slopes, OUTPUT_DIR / "convergence_slopes.csv")
    plot_main(main_rows, MAIN_CASES, OUTPUT_DIR / "convergence_main.png")
    plot_supplementary(main_rows, MAIN_CASES,
                       OUTPUT_DIR / "convergence_relative_rmse.png",
                       OUTPUT_DIR / "convergence_normalized_sd.png")
    print(f"\nOutputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
