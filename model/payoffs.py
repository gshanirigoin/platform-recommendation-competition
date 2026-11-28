"""Reproduce every number in the paper (paper/main.tex) and the slides (ppt/main.tex).

Model (see the paper's Appendix):
  - Two sellers, A and B, each choose a commission L = 0.10 or H = 0.20.
  - Pre-commission margin m = 0.30; seller profit per consumer pi_j = (m - C_j) Q_j(r*).
  - The platform recommends the higher-commission seller; ties are broken 50/50.
  - Logit choice with recommendation effect beta = 1.5:
        P(B | B) = 1 / (1 + exp(dv - beta)),   P(B | A) = 1 / (1 + exp(dv + beta)),
    where dv = v_A - v_B is +2 (prefers A), 0 (neutral) or -2 (prefers B).
  - Platform revenue per consumer: Pi_P = C_A Q_A(r*) + C_B Q_B(r*).

All values are computed unrounded and printed to 3 decimals, as in the paper.
Standard library only. Run from the repository root:

    python model/payoffs.py
"""

from itertools import product
from math import exp

BETA = 1.5
MARGIN = 0.30
LOW, HIGH = 0.10, 0.20
LEVELS = {"L": LOW, "H": HIGH}

# Number of consumers with dv = +2, 0, -2 in each scenario (1,500 in total).
SCENARIOS = {
    "1 Balanced": {+2: 500, 0: 500, -2: 500},
    "2 A-dominant": {+2: 1500, 0: 0, -2: 0},
    "3 B-dominant": {+2: 0, 0: 0, -2: 1500},
    "4 Neutral": {+2: 0, 0: 1500, -2: 0},
}


def prob_buy_a(dv: float, recommended: str) -> float:
    """Probability that a consumer with preference difference dv buys A."""
    shift = BETA if recommended == "A" else -BETA
    return 1.0 / (1.0 + exp(-(dv + shift)))


def demand_a(composition: dict[int, int]) -> dict[str, float]:
    """Aggregate share buying A, Q_A(r), for r = A and r = B."""
    n = sum(composition.values())
    return {
        r: sum(count * prob_buy_a(dv, r) for dv, count in composition.items()) / n
        for r in ("A", "B")
    }


def outcome(qa: dict[str, float], ca: float, cb: float) -> tuple[float, float, float]:
    """Seller profits (pi_A, pi_B) and platform revenue Pi_P for one commission profile."""
    if ca > cb:
        share_a = qa["A"]
    elif cb > ca:
        share_a = qa["B"]
    else:  # tie: each seller recommended with probability 1/2
        share_a = (qa["A"] + qa["B"]) / 2
    share_b = 1.0 - share_a
    return (MARGIN - ca) * share_a, (MARGIN - cb) * share_b, ca * share_a + cb * share_b


def pure_nash(table: dict[tuple[str, str], tuple[float, float, float]]) -> list[tuple[str, str]]:
    """Profiles where neither seller gains by changing its commission unilaterally."""
    other = {"L": "H", "H": "L"}
    return [
        (a, b)
        for a, b in table
        if table[(a, b)][0] >= table[(other[a], b)][0]
        and table[(a, b)][1] >= table[(a, other[b])][1]
    ]


def symmetric_mixed(table: dict[tuple[str, str], tuple[float, float, float]]) -> float:
    """Probability of High that makes Seller A indifferent (symmetric games only)."""
    ll, lh = table[("L", "L")][0], table[("L", "H")][0]
    hl, hh = table[("H", "L")][0], table[("H", "H")][0]
    return (ll - hl) / (ll - lh - hl + hh)


def main() -> None:
    for name, composition in SCENARIOS.items():
        qa = demand_a(composition)
        table = {
            (a, b): outcome(qa, LEVELS[a], LEVELS[b]) for a, b in product("LH", repeat=2)
        }
        equilibria = pure_nash(table)

        print(f"\nScenario {name}")
        print(f"  Share buying A: {qa['A']:.3f} if A recommended, {qa['B']:.3f} if B recommended")
        print("  Seller payoffs (pi_A, pi_B) per consumer; * = pure Nash equilibrium")
        print("               Low (10%)          High (20%)")
        for a in "LH":
            cells = []
            for b in "LH":
                pa, pb, _ = table[(a, b)]
                mark = "*" if (a, b) in equilibria else " "
                cells.append(f"({pa:.3f}, {pb:.3f}){mark}")
            label = "Low (10%) " if a == "L" else "High (20%)"
            print(f"  {label}   {cells[0]:<18} {cells[1]}")
        print("  Platform revenue per consumer:",
              ", ".join(f"({a},{b}) {table[(a, b)][2]:.3f}" for a, b in table))
        print("  Pure Nash equilibria:", ", ".join(f"({a},{b})" for a, b in equilibria))
        if len(equilibria) > 1:
            p = symmetric_mixed(table)
            print(f"  Symmetric mixed equilibrium: High with probability {p:.3f}, "
                  f"Low with probability {1 - p:.3f}")


if __name__ == "__main__":
    main()
