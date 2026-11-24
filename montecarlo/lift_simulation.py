"""
Monte Carlo simulation of the Recommendation Lift (Step 1).

Data-generating process (DGP)
-----------------------------
Consumer i's utility from product j in {A, B}:

    U_ij = v_j + beta * r_ij + eps_ij,    eps_iA, eps_iB  iid  Gumbel(0, 1)

with v_B = 0 (normalization) and v_A = dv > 0, so product A is intrinsically
preferred. The platform recommends exactly one product (r_iA + r_iB = 1). The
consumer chooses the product with the highest utility.

Two counterfactual scenarios are evaluated for the SAME consumers, i.e. with the
SAME shocks eps: "recommend A" (r_A = 1, r_B = 0) and "recommend B" (r_A = 0,
r_B = 1). Only the recommendation changes.

Parameter of interest
---------------------
    Recommendation Lift  G(dv, beta) = P(B | B) - P(B | A)

Monte Carlo estimator (one replication of N consumers):

    G_hat = share choosing B under "recommend B" - share choosing B under "recommend A"

Analytical benchmark (logit):

    G(dv, beta) = 1 / (1 + exp(dv - beta)) - 1 / (1 + exp(dv + beta))

All parameter values in ILLUSTRATIVE_CONFIG are illustrative only. They are not
research parameters and are not part of any experimental design.

Usage (from the project root):
    .venv/bin/python montecarlo/lift_simulation.py
    .venv/bin/python montecarlo/lift_simulation.py --N 5000 --R 100 --seed 1 \
        --dv 0.5 1 2 4 --beta 0 1 2
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Illustrative configuration (NOT finalized research parameters)
# ---------------------------------------------------------------------------
ILLUSTRATIVE_CONFIG = {
    "N": 10_000,                                       # consumers per replication
    "R": 200,                                          # Monte Carlo replications
    "dv_grid": [float(round(x, 2)) for x in np.arange(0.25, 4.01, 0.25)],  # dv > 0
    "beta_grid": [0.0, 0.5, 1.0, 2.0],                 # beta = 0 is a sanity check
    "seed": 20261123,
}

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


# ---------------------------------------------------------------------------
# 1. Utility shocks
# ---------------------------------------------------------------------------
def draw_shocks(rng: np.random.Generator, n_consumers: int) -> np.ndarray:
    """Draw iid Gumbel(0, 1) shocks. Returns an (N, 2) array: column 0 = A, 1 = B."""
    return rng.gumbel(loc=0.0, scale=1.0, size=(n_consumers, 2))


# ---------------------------------------------------------------------------
# 2. Consumer choices under a given recommendation
# ---------------------------------------------------------------------------
def simulate_choices(shocks: np.ndarray, dv: float, beta: float,
                     recommended: str) -> np.ndarray:
    """Return a boolean array: True if consumer i chooses B.

    recommended is "A" or "B". v_A = dv, v_B = 0. Ties (U_A == U_B) have
    probability zero with continuous shocks; they are assigned to A.
    """
    if recommended not in ("A", "B"):
        raise ValueError("recommended must be 'A' or 'B'")
    r_A, r_B = (1, 0) if recommended == "A" else (0, 1)
    u_A = dv + beta * r_A + shocks[:, 0]
    u_B = 0.0 + beta * r_B + shocks[:, 1]
    return u_B > u_A


# ---------------------------------------------------------------------------
# 3. Monte Carlo estimate of the lift (one replication)
# ---------------------------------------------------------------------------
def estimate_lift(shocks: np.ndarray, dv: float, beta: float) -> dict:
    """Estimate P(B|B), P(B|A) and the lift with the same shocks in both scenarios."""
    chose_B_if_rec_A = simulate_choices(shocks, dv, beta, "A")
    chose_B_if_rec_B = simulate_choices(shocks, dv, beta, "B")

    # With beta >= 0, anyone who buys B when A is recommended also buys B when
    # B is recommended. Check it: a violation would signal a coding error.
    if beta >= 0 and np.any(chose_B_if_rec_A & ~chose_B_if_rec_B):
        raise RuntimeError("Monotonicity violated: check the utility specification.")

    p_B_given_A = chose_B_if_rec_A.mean()
    p_B_given_B = chose_B_if_rec_B.mean()
    return {"p_B_given_A": p_B_given_A,
            "p_B_given_B": p_B_given_B,
            "lift": p_B_given_B - p_B_given_A}


# ---------------------------------------------------------------------------
# 4. Analytical benchmark
# ---------------------------------------------------------------------------
def theoretical_probabilities(dv: float, beta: float) -> tuple[float, float]:
    """Logit P(B|A) and P(B|B)."""
    p_B_given_A = 1.0 / (1.0 + np.exp(dv + beta))
    p_B_given_B = 1.0 / (1.0 + np.exp(dv - beta))
    return float(p_B_given_A), float(p_B_given_B)


def theoretical_lift(dv, beta):
    """G(dv, beta) = 1/(1+e^(dv-beta)) - 1/(1+e^(dv+beta)). Works on arrays."""
    return 1.0 / (1.0 + np.exp(dv - beta)) - 1.0 / (1.0 + np.exp(dv + beta))


# ---------------------------------------------------------------------------
# Monte Carlo driver
# ---------------------------------------------------------------------------
def run_monte_carlo(N: int, R: int, dv_grid, beta_grid, seed: int) -> list[dict]:
    """Run R replications of N consumers for every (dv, beta) pair.

    In each replication one set of shocks is drawn and reused for every
    (dv, beta) pair and for both recommendation scenarios (common random
    numbers). Each cell's estimator is therefore valid on its own; the reuse
    only makes estimates across cells positively correlated.
    """
    rng = np.random.default_rng(seed)
    cells = [(dv, beta) for beta in beta_grid for dv in dv_grid]
    draws = {cell: {"p_B_given_A": np.empty(R), "p_B_given_B": np.empty(R),
                    "lift": np.empty(R)} for cell in cells}

    for r in range(R):
        shocks = draw_shocks(rng, N)
        for cell in cells:
            est = estimate_lift(shocks, *cell)
            for key, value in est.items():
                draws[cell][key][r] = value

    results = []
    for (dv, beta), d in draws.items():
        th_pBA, th_pBB = theoretical_probabilities(dv, beta)
        th_lift = float(theoretical_lift(dv, beta))
        mean_lift = d["lift"].mean()
        sd_lift = d["lift"].std(ddof=1)
        mcse = sd_lift / np.sqrt(R)
        results.append({
            "dv": dv,
            "beta": beta,
            "N": N,
            "R": R,
            "p_B_given_A_mc": d["p_B_given_A"].mean(),
            "p_B_given_A_theory": th_pBA,
            "p_B_given_B_mc": d["p_B_given_B"].mean(),
            "p_B_given_B_theory": th_pBB,
            "lift_mc_mean": mean_lift,
            "lift_theory": th_lift,
            "bias": mean_lift - th_lift,
            # Spread of a single replication's estimate (one study of size N)
            "lift_sd_across_reps": sd_lift,
            # Theoretical sampling SD of one replication's estimate. With shared
            # shocks, G_hat is a mean of 0/1 indicators with success prob. G,
            # so SD = sqrt(G(1-G)/N).
            "lift_sd_theory": np.sqrt(th_lift * (1 - th_lift) / N),
            # Uncertainty of the Monte Carlo mean itself
            "lift_mcse": mcse,
            "z_bias": (mean_lift - th_lift) / mcse if mcse > 0 else 0.0,
        })
    return results


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_csv(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


def print_summary(results: list[dict]) -> None:
    header = (f"{'beta':>5} {'dv':>5} {'MC mean':>9} {'theory':>9} {'bias':>9} "
              f"{'SD reps':>9} {'SD theory':>9} {'MCSE':>9} {'z':>6}")
    print(header)
    print("-" * len(header))
    for row in results:
        print(f"{row['beta']:>5.2f} {row['dv']:>5.2f} {row['lift_mc_mean']:>9.5f} "
              f"{row['lift_theory']:>9.5f} {row['bias']:>9.5f} "
              f"{row['lift_sd_across_reps']:>9.5f} {row['lift_sd_theory']:>9.5f} "
              f"{row['lift_mcse']:>9.6f} {row['z_bias']:>6.2f}")
    # z-statistics are only defined where the Monte Carlo SE is positive (it is
    # exactly 0 when beta = 0, and can be 0 when G is tiny relative to 1/N).
    z = np.array([row["z_bias"] for row in results
                  if row["beta"] > 0 and row["lift_mcse"] > 0])
    n_pos = sum(row["beta"] > 0 for row in results)
    if len(z) == 0:
        print(f"\nCells with beta > 0: {n_pos}; no cell with positive Monte Carlo "
              f"SE, so no z-statistics.")
        return
    print(f"\nCells with beta > 0: {n_pos} ({len(z)} with positive MC SE); "
          f"max |z| = {np.max(np.abs(z)):.2f}; "
          f"share with |z| > 1.96 = {np.mean(np.abs(z) > 1.96):.3f} "
          f"(about 0.05 expected if the estimator is unbiased; cells are correlated)")


def plot_lift(results: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    betas = sorted({row["beta"] for row in results})
    dv_max = max(row["dv"] for row in results)
    dv_fine = np.linspace(0.0, dv_max, 300)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for k, beta in enumerate(betas):
        color = f"C{k}"
        rows = [row for row in results if row["beta"] == beta]
        dv = np.array([row["dv"] for row in rows])
        mean = np.array([row["lift_mc_mean"] for row in rows])
        sd = np.array([row["lift_sd_across_reps"] for row in rows])
        bias = np.array([row["bias"] for row in rows])
        mcse = np.array([row["lift_mcse"] for row in rows])

        ax1.plot(dv_fine, theoretical_lift(dv_fine, beta), color=color,
                 label=f"theory, $\\beta$={beta:g}")
        ax1.errorbar(dv, mean, yerr=1.96 * sd, fmt="o", ms=4, color=color,
                     capsize=2, label=f"Monte Carlo, $\\beta$={beta:g}")
        ax2.errorbar(dv + 0.02 * (k - 1.5), bias, yerr=1.96 * mcse, fmt="o",
                     ms=4, color=color, capsize=2, label=f"$\\beta$={beta:g}")

    N, R = results[0]["N"], results[0]["R"]
    ax1.set_xlabel(r"Intrinsic preference differential $\Delta v = v_A - v_B$")
    ax1.set_ylabel(r"Recommendation lift $G(\Delta v,\beta)$")
    ax1.set_title("Theory (lines) vs. Monte Carlo (points)")
    ax1.legend(fontsize=7, ncol=2)
    ax1.grid(alpha=0.3)

    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlabel(r"Intrinsic preference differential $\Delta v$")
    ax2.set_ylabel("Monte Carlo mean − theory")
    ax2.set_title("Bias with 95% Monte Carlo intervals")
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.3)

    fig.suptitle(f"Recommendation lift: illustrative parameters, N={N:,} consumers, "
                 f"R={R} replications", fontsize=10)
    fig.text(0.01, 0.005,
             "Left: points = mean across replications; bars = ±1.96 × SD across "
             "replications (spread of a single study of size N). "
             "Right: bars = ±1.96 × Monte Carlo SE (SD/√R).",
             fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    c = ILLUSTRATIVE_CONFIG
    p = argparse.ArgumentParser(description="Monte Carlo of the recommendation lift.")
    p.add_argument("--N", type=int, default=c["N"], help="consumers per replication")
    p.add_argument("--R", type=int, default=c["R"], help="Monte Carlo replications")
    p.add_argument("--dv", type=float, nargs="+", default=c["dv_grid"],
                   help="values of dv = v_A - v_B (must be > 0)")
    p.add_argument("--beta", type=float, nargs="+", default=c["beta_grid"],
                   help="values of beta (must be >= 0)")
    p.add_argument("--seed", type=int, default=c["seed"], help="random seed")
    p.add_argument("--outdir", type=Path, default=OUTPUT_DIR)
    args = p.parse_args()
    if args.N < 1 or args.R < 2:
        p.error("need N >= 1 and R >= 2")
    if not all(np.isfinite(args.dv)) or not all(np.isfinite(args.beta)):
        p.error("dv and beta values must be finite numbers")
    if any(dv <= 0 for dv in args.dv):
        p.error("all dv values must be > 0 (product A is intrinsically preferred)")
    if any(b < 0 for b in args.beta):
        p.error("all beta values must be >= 0 (negative beta is out of scope)")
    if len(set(args.dv)) != len(args.dv) or len(set(args.beta)) != len(args.beta):
        p.error("dv and beta values must not contain duplicates")
    return args


def main() -> None:
    args = parse_args()
    print(f"Illustrative run: N={args.N}, R={args.R}, seed={args.seed}")
    print(f"dv grid: {args.dv}\nbeta grid: {args.beta}\n")
    results = run_monte_carlo(args.N, args.R, args.dv, args.beta, args.seed)
    save_csv(results, args.outdir / "lift_results.csv")      # save before printing
    print_summary(results)
    plot_lift(results, args.outdir / "lift_mc_vs_theory.png")
    print(f"\nSaved: {args.outdir / 'lift_results.csv'}")
    print(f"Saved: {args.outdir / 'lift_mc_vs_theory.png'}")


if __name__ == "__main__":
    main()
