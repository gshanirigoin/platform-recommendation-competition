"""Reproduce every number in the paper (paper/main.tex) and the slides (ppt/main.tex).

Model (see the paper's Appendix):
  - Two sellers, A and B, each choose a commission L = 0.10 or H = 0.20.
  - Pre-commission margin m = 0.30; seller profit per consumer pi_j = (m - C_j) Q_j(r*).
  - The platform recommends the higher-commission seller; ties are broken 50/50.
  - Logit choice with recommendation effect beta = 1.5:
        P(B | B) = 1 / (1 + exp(dv - beta)),   P(B | A) = 1 / (1 + exp(dv + beta)),
    where dv = v_A - v_B is +2 (prefers A), 0 (neutral) or -2 (prefers B).
  - Platform revenue per consumer: Pi_P = C_A Q_A(r*) + C_B Q_B(r*).

The script prints, in order:
  1. the baseline results (demand, payoff matrices, equilibria, platform revenue);
  2. the mechanism (demand ratios compared with the margin ratio (m - L)/(m - H));
  3. equilibrium selection in the neutral market (payoff and risk dominance);
  4. consumer mismatch at the equilibrium (share buying their less-preferred product);
  5. robustness: the critical beta for (H,H), the H ranges at beta = 1.5, and H = 0.15.

All values are computed unrounded and printed to 3 decimals, as in the paper.
Standard library only. Run from the repository root:

    python model/payoffs.py
"""

from itertools import product
from math import exp

BETA = 1.5
MARGIN = 0.30
LOW, HIGH = 0.10, 0.20

# Number of consumers with dv = +2, 0, -2 in each scenario (1,500 in total).
SCENARIOS = {
    "1 Balanced": {+2: 500, 0: 500, -2: 500},
    "2 A-dominant": {+2: 1500, 0: 0, -2: 0},
    "3 B-dominant": {+2: 0, 0: 0, -2: 1500},
    "4 Neutral": {+2: 0, 0: 1500, -2: 0},
}

Table = dict[tuple[str, str], tuple[float, float, float]]


def prob_buy_a(dv: float, recommended: str, beta: float = BETA) -> float:
    """Probability that a consumer with preference difference dv buys A."""
    shift = beta if recommended == "A" else -beta
    return 1.0 / (1.0 + exp(-(dv + shift)))


def demand_a(composition: dict[int, int], beta: float = BETA) -> dict[str, float]:
    """Aggregate share buying A, Q_A(r), for r = A and r = B."""
    n = sum(composition.values())
    return {
        r: sum(count * prob_buy_a(dv, r, beta) for dv, count in composition.items()) / n
        for r in ("A", "B")
    }


def outcome(qa: dict[str, float], ca: float, cb: float,
            margin: float = MARGIN) -> tuple[float, float, float]:
    """Seller profits (pi_A, pi_B) and platform revenue Pi_P for one commission profile."""
    if ca > cb:
        share_a = qa["A"]
    elif cb > ca:
        share_a = qa["B"]
    else:  # tie: each seller recommended with probability 1/2
        share_a = (qa["A"] + qa["B"]) / 2
    share_b = 1.0 - share_a
    return (margin - ca) * share_a, (margin - cb) * share_b, ca * share_a + cb * share_b


def game(composition: dict[int, int], beta: float = BETA,
         low: float = LOW, high: float = HIGH) -> Table:
    """Payoff table {(C_A, C_B): (pi_A, pi_B, Pi_P)} for one scenario."""
    qa = demand_a(composition, beta)
    levels = {"L": low, "H": high}
    return {(a, b): outcome(qa, levels[a], levels[b]) for a, b in product("LH", repeat=2)}


def pure_nash(table: Table) -> list[tuple[str, str]]:
    """Profiles where neither seller gains by changing its commission unilaterally."""
    other = {"L": "H", "H": "L"}
    return [
        (a, b)
        for a, b in table
        if table[(a, b)][0] >= table[(other[a], b)][0]
        and table[(a, b)][1] >= table[(a, other[b])][1]
    ]


def symmetric_mixed(table: Table) -> float:
    """Probability of High that makes Seller A indifferent (symmetric games only)."""
    ll, lh = table[("L", "L")][0], table[("L", "H")][0]
    hl, hh = table[("H", "L")][0], table[("H", "H")][0]
    return (ll - hl) / (ll - lh - hl + hh)


def seller_demand(qa: dict[str, float], seller: str) -> tuple[float, float, float]:
    """Seller's demand when it wins the recommendation, at a tie, and when it loses."""
    win = qa["A"] if seller == "A" else 1.0 - qa["B"]
    lose = qa["B"] if seller == "A" else 1.0 - qa["A"]
    return win, (win + lose) / 2, lose


def mismatch(composition: dict[int, int], profile: tuple[str, str], beta: float = BETA) -> float:
    """Share of all consumers who buy the product they intrinsically like less."""
    n = sum(composition.values())
    ca, cb = profile
    recs = ["A"] if ca == "H" and cb == "L" else ["B"] if cb == "H" and ca == "L" else ["A", "B"]
    total = 0.0
    for r in recs:
        for dv, count in composition.items():
            p_a = prob_buy_a(dv, r, beta)
            total += count * ((1 - p_a) if dv > 0 else p_a if dv < 0 else 0.0)
    return total / (n * len(recs))


def critical_beta(composition: dict[int, int]) -> float:
    """Smallest beta at which (H,H) is a Nash equilibrium (bisection; L, H, m at baseline)."""
    lo, hi = 0.0, 20.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if ("H", "H") in pure_nash(game(composition, beta=mid)):
            hi = mid
        else:
            lo = mid
    return hi


def high_thresholds(composition: dict[int, int], beta: float = BETA) -> tuple[float, float]:
    """At a given beta, H below h_ll breaks (L,L) and H up to h_hh sustains (H,H).

    (L,L) fails for seller j iff (m - H) Q_j(win) > (m - L) Q_j(tie).
    (H,H) holds for seller j iff (m - H) Q_j(tie) >= (m - L) Q_j(lose).
    The scenario thresholds take the binding seller in each case.
    """
    qa = demand_a(composition, beta)
    h_ll, h_hh = [], []
    for seller in "AB":
        win, tie, lose = seller_demand(qa, seller)
        h_ll.append(MARGIN - (MARGIN - LOW) * tie / win)
        h_hh.append(MARGIN - (MARGIN - LOW) * lose / tie)
    return max(h_ll), min(h_hh)


def fmt_profiles(profiles: list[tuple[str, str]]) -> str:
    return ", ".join(f"({a},{b})" for a, b in profiles) or "none"


def baseline() -> None:
    for name, composition in SCENARIOS.items():
        qa = demand_a(composition)
        table = game(composition)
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
        print("  Pure Nash equilibria:", fmt_profiles(equilibria))
        if len(equilibria) > 1:
            p = symmetric_mixed(table)
            print(f"  Symmetric mixed equilibrium: High with probability {p:.3f}, "
                  f"Low with probability {1 - p:.3f}")


def mechanism() -> None:
    ratio = (MARGIN - LOW) / (MARGIN - HIGH)
    print(f"\n=== Mechanism: margin ratio (m - L)/(m - H) = {ratio:.3f} ===")
    print("  Raising from a tie pays iff win/tie > ratio; matching High pays iff tie/lose > ratio.")
    print("  Recommendation lift = Q_A(A) - Q_A(B).")
    for name, composition in SCENARIOS.items():
        qa = demand_a(composition)
        print(f"  {name:<13} lift {qa['A'] - qa['B']:.3f}")
        for seller in "AB":
            win, tie, lose = seller_demand(qa, seller)
            print(f"    seller {seller}: win {win:.3f} tie {tie:.3f} lose {lose:.3f} | "
                  f"win/tie {win / tie:.3f} | tie/lose {tie / lose:.3f}")


def selection() -> None:
    table = game(SCENARIOS["4 Neutral"])
    ll, lh = table[("L", "L")][0], table[("L", "H")][0]
    hl, hh = table[("H", "L")][0], table[("H", "H")][0]
    p = symmetric_mixed(table)
    mixed_payoff = (1 - p) * ll + p * lh
    print("\n=== Equilibrium selection, neutral market ===")
    print(f"  Payoff dominance: (L,L) {ll:.3f} vs (H,H) {hh:.3f}")
    print(f"  Risk dominance: loss from deviating at (L,L) {ll - hl:.3f}, at (H,H) {hh - lh:.3f}")
    print(f"  Mixed equilibrium: High with probability {p:.3f}, payoff per seller {mixed_payoff:.3f}")


def welfare() -> None:
    print("\n=== Consumer mismatch (share of all consumers buying their less-preferred product) ===")
    for name, composition in SCENARIOS.items():
        parts = [f"{prof[0]}{prof[1]} {mismatch(composition, prof):.3f}"
                 for prof in [("H", "L"), ("L", "H"), ("L", "L")]]
        print(f"  {name:<13} A recommended / B recommended / tie: " + " / ".join(parts))


def robustness() -> None:
    print("\n=== Robustness ===")
    print(f"  (L,L) is an equilibrium for every beta and every mix when H >= (m + L)/2 = "
          f"{(MARGIN + LOW) / 2:.3f}")
    print("  Critical beta above which (H,H) is also an equilibrium (L = 0.10, H = 0.20):")
    for name, composition in SCENARIOS.items():
        print(f"    {name:<13} {critical_beta(composition):.3f}")
    print(f"  At beta = {BETA}: (L,L) fails if H < h_LL; (H,H) holds if H <= h_HH")
    for name, composition in SCENARIOS.items():
        h_ll, h_hh = high_thresholds(composition)
        print(f"    {name:<13} h_LL {h_ll:.3f}   h_HH {h_hh:.3f}")
    alt = 0.15
    print(f"  Alternative high commission H = {alt} (beta = {BETA}):")
    for name, composition in SCENARIOS.items():
        table = game(composition, high=alt)
        equilibria = pure_nash(table)
        cells = "  ".join(f"{a}{b} ({table[(a, b)][0]:.3f}, {table[(a, b)][1]:.3f})"
                          for a, b in table)
        revenue = ", ".join(f"{table[e][2]:.3f}" for e in equilibria)
        print(f"    {name:<13} NE {fmt_profiles(equilibria):<8} platform {revenue}  | {cells}")


def main() -> None:
    baseline()
    mechanism()
    selection()
    welfare()
    robustness()


if __name__ == "__main__":
    main()
