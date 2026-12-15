"""Reproduce every number in the paper (paper/main.tex) and the slides (ppt/core.tex, ppt/appendix.tex).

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
  3. equilibrium selection in the new market (payoff and risk dominance);
  4. consumer mismatch at the equilibrium (share buying their less-preferred product);
  5. robustness: the critical beta for (H,H), the H ranges at beta = 1.5, and H = 0.15;
  6. sensitivity analysis (exact comparative statics, no simulation): equilibria as
     beta, the margin ratio rho = (m - H)/(m - L), the preference intensity |dv| and
     the consumer mix change, one at a time, plus beta x rho maps per scenario;
  7. Figures 2-3 of the paper: the gain from choosing High instead of Low, by market,
     as beta goes from 0 to 4 and as H goes from 0.10 to 0.30 (thresholds and coordinates);
  8. many commission levels: pure equilibria on finer grids of commissions in [0, m].

All values are computed unrounded and printed to 4 decimals, as in the paper.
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
    "1 Diverse": {+2: 500, 0: 500, -2: 500},
    "2 Concentrated-A": {+2: 1500, 0: 0, -2: 0},
    "3 Concentrated-B": {+2: 0, 0: 0, -2: 1500},
    "4 New": {+2: 0, 0: 1500, -2: 0},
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
         low: float = LOW, high: float = HIGH, margin: float = MARGIN) -> Table:
    """Payoff table {(C_A, C_B): (pi_A, pi_B, Pi_P)} for one scenario."""
    qa = demand_a(composition, beta)
    levels = {"L": low, "H": high}
    return {(a, b): outcome(qa, levels[a], levels[b], margin)
            for a, b in product("LH", repeat=2)}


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
        print(f"  Share buying A: {qa['A']:.4f} if A recommended, {qa['B']:.4f} if B recommended")
        print("  Seller payoffs (pi_A, pi_B) per consumer; * = pure Nash equilibrium")
        print("               Low (10%)          High (20%)")
        for a in "LH":
            cells = []
            for b in "LH":
                pa, pb, _ = table[(a, b)]
                mark = "*" if (a, b) in equilibria else " "
                cells.append(f"({pa:.4f}, {pb:.4f}){mark}")
            label = "Low (10%) " if a == "L" else "High (20%)"
            print(f"  {label}   {cells[0]:<18} {cells[1]}")
        print("  Platform revenue per consumer:",
              ", ".join(f"({a},{b}) {table[(a, b)][2]:.4f}" for a, b in table))
        print("  Pure Nash equilibria:", fmt_profiles(equilibria))
        if len(equilibria) > 1:
            p = symmetric_mixed(table)
            print(f"  Symmetric mixed equilibrium: High with probability {p:.4f}, "
                  f"Low with probability {1 - p:.4f}")


def mechanism() -> None:
    ratio = (MARGIN - LOW) / (MARGIN - HIGH)
    print(f"\n=== Mechanism: margin ratio (m - L)/(m - H) = {ratio:.4f} ===")
    print("  Raising from a tie pays iff win/tie > ratio; matching High pays iff tie/lose > ratio.")
    print("  Recommendation lift = Q_A(A) - Q_A(B) (absolute); relative gain R = win/lose.")
    print("  With rho = (m - H)/(m - L): raising vs Low pays iff rho >= tie/win = (1 + 1/R)/2;")
    print("  following High pays iff rho >= lose/tie = 2/(1 + R), i.e. R >= 2/rho - 1.")
    a_d = seller_demand(demand_a(SCENARIOS["2 Concentrated-A"]), "A")
    a_e = seller_demand(demand_a(SCENARIOS["2 Concentrated-A"]), "B")
    r_d, r_e = a_d[0] / a_d[2], a_e[0] / a_e[2]
    print(f"  Concentrated market: asymmetric eq. (entrant High, dominant Low) iff "
          f"{(1 + 1 / r_e) / 2:.4f} <= rho <= {2 / (1 + r_d):.4f}")
    for name, composition in SCENARIOS.items():
        qa = demand_a(composition)
        print(f"  {name:<13} lift {qa['A'] - qa['B']:.4f}")
        for seller in "AB":
            win, tie, lose = seller_demand(qa, seller)
            print(f"    seller {seller}: win {win:.4f} tie {tie:.4f} lose {lose:.4f} | "
                  f"win/tie {win / tie:.4f} | tie/lose {tie / lose:.4f} | "
                  f"relative gain R = win/lose {win / lose:.4f} | tie/win {tie / win:.4f} | lose/tie {lose / tie:.4f}")


def selection() -> None:
    table = game(SCENARIOS["4 New"])
    ll, lh = table[("L", "L")][0], table[("L", "H")][0]
    hl, hh = table[("H", "L")][0], table[("H", "H")][0]
    p = symmetric_mixed(table)
    mixed_payoff = (1 - p) * ll + p * lh
    print("\n=== Equilibrium selection, new market ===")
    print(f"  Payoff dominance: (L,L) {ll:.4f} vs (H,H) {hh:.4f}")
    print(f"  Risk dominance: loss from deviating at (L,L) {ll - hl:.4f}, at (H,H) {hh - lh:.4f}")
    print(f"  Mixed equilibrium: High with probability {p:.4f}, payoff per seller {mixed_payoff:.4f}")
    print(f"  Outcomes in the mixed equilibrium: both High {p * p:.4f}, both Low {(1 - p) ** 2:.4f}, "
          f"no match {2 * p * (1 - p):.4f}")


def welfare() -> None:
    print("\n=== Consumer mismatch (share of all consumers buying their less-preferred product) ===")
    for name, composition in SCENARIOS.items():
        parts = [f"{prof[0]}{prof[1]} {mismatch(composition, prof):.4f}"
                 for prof in [("H", "L"), ("L", "H"), ("L", "L")]]
        print(f"  {name:<13} A recommended / B recommended / tie: " + " / ".join(parts))


def robustness() -> None:
    print("\n=== Robustness ===")
    print(f"  (L,L) is an equilibrium for every beta and every mix when H >= (m + L)/2 = "
          f"{(MARGIN + LOW) / 2:.4f}")
    print("  Critical beta above which (H,H) is also an equilibrium (L = 0.10, H = 0.20):")
    for name, composition in SCENARIOS.items():
        print(f"    {name:<13} {critical_beta(composition):.4f}")
    print(f"  At beta = {BETA}: (L,L) fails if H < h_LL; (H,H) holds if H <= h_HH")
    for name, composition in SCENARIOS.items():
        h_ll, h_hh = high_thresholds(composition)
        print(f"    {name:<13} h_LL {h_ll:.4f}   h_HH {h_hh:.4f}")
    alt = 0.15
    print(f"  Alternative high commission H = {alt} (beta = {BETA}):")
    for name, composition in SCENARIOS.items():
        table = game(composition, high=alt)
        equilibria = pure_nash(table)
        cells = "  ".join(f"{a}{b} ({table[(a, b)][0]:.4f}, {table[(a, b)][1]:.4f})"
                          for a, b in table)
        revenue = ", ".join(f"{table[e][2]:.4f}" for e in equilibria)
        print(f"    {name:<13} NE {fmt_profiles(equilibria):<8} platform {revenue}  | {cells}")


# --------------------------------------------------------------------------
# Sensitivity analysis (comparative statics). Exact, no randomness: for each
# parameter value the game is solved again and its pure Nash equilibria listed.
# --------------------------------------------------------------------------

PROFILES = [("L", "L"), ("H", "H"), ("H", "L"), ("L", "H")]


def margin_ratio(low: float = LOW, high: float = HIGH, margin: float = MARGIN) -> float:
    """rho = (m - H)/(m - L): the share of the margin a seller keeps when it switches to High."""
    return (margin - high) / (margin - low)


def scaled(composition: dict[int, int], intensity: float) -> dict[float, int]:
    """Same mix of types, with preference difference +-intensity instead of +-2.
    Counts are added up, so intensity 0 merges all types into neutral consumers."""
    out: dict[float, int] = {}
    for dv, count in composition.items():
        key = dv / 2 * intensity
        out[key] = out.get(key, 0) + count
    return out


def mix(prefer_a: float, neutral: float) -> dict[int, float]:
    """Composition from shares of consumers preferring A and neutral (rest prefer B)."""
    return {+2: prefer_a, 0: neutral, -2: max(0.0, 1.0 - prefer_a - neutral)}


def rho_intervals(composition: dict, beta: float = BETA) -> dict[tuple[str, str], tuple[float, float]]:
    """Closed form: profile (a, b) is a pure Nash equilibrium iff lo <= rho <= hi.

    With win/tie/lose the seller's demand when it wins, ties or loses the
    recommendation, each condition compares (m - L) x share with (m - H) x share,
    so only rho = (m - H)/(m - L) matters:
      (L,L): rho <= tie/win for both sellers;
      (H,H): rho >= lose/tie for both sellers;
      (H,L): A keeps High (rho >= tie_A/win_A), B keeps Low (rho <= lose_B/tie_B);
      (L,H): the mirror image.
    """
    qa = demand_a(composition, beta)
    (wa, ta, la), (wb, tb, lb) = seller_demand(qa, "A"), seller_demand(qa, "B")
    return {
        ("L", "L"): (0.0, min(ta / wa, tb / wb)),
        ("H", "H"): (max(la / ta, lb / tb), 1.0),
        ("H", "L"): (ta / wa, lb / tb),
        ("L", "H"): (tb / wb, la / ta),
    }


def equilibria(composition: dict, beta: float = BETA, low: float = LOW,
               high: float = HIGH, margin: float = MARGIN) -> list[tuple[str, str]]:
    eqs = pure_nash(game(composition, beta, low, high, margin))
    return [p for p in PROFILES if p in eqs]


def eq_label(eqs: list[tuple[str, str]]) -> str:
    return " & ".join(f"({a},{b})" for a, b in eqs) or "none"


def eq_symbol(eqs: list[tuple[str, str]]) -> str:
    """One character for the maps: L = only (L,L), B = (L,L) and (H,H), H = only (H,H),
    a = an asymmetric equilibrium (H,L) or (L,H) exists, - = no pure equilibrium."""
    s = set(eqs)
    if ("H", "L") in s or ("L", "H") in s:
        return "a"
    return {frozenset({("L", "L")}): "L", frozenset({("L", "L"), ("H", "H")}): "B",
            frozenset({("H", "H")}): "H", frozenset(): "-"}[frozenset(s)]


def critical(f, lo: float, hi: float) -> float:
    """Bisection for the switch point of a monotone yes/no condition f on [lo, hi]."""
    f_lo = f(lo)
    assert f(hi) != f_lo, "condition does not switch on the interval"
    for _ in range(100):
        mid = (lo + hi) / 2
        if f(mid) == f_lo:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def check_rho_invariance() -> None:
    """Equilibria depend on (m, L, H) only through rho: same rho, same equilibria."""
    triples = [(0.30, 0.10, 0.20), (0.40, 0.10, 0.25), (0.50, 0.20, 0.35), (1.00, 0.00, 0.50)]
    for beta in [0.5 + 0.25 * i for i in range(15)]:
        for composition in SCENARIOS.values():
            sets = {tuple(equilibria(composition, beta, lo, hi, m)) for m, lo, hi in triples}
            assert len(sets) == 1, (beta, composition, sets)


def check_closed_form() -> None:
    """The closed-form rho intervals agree with the brute-force equilibrium search."""
    for beta in [0.5 + 0.25 * i for i in range(15)]:
        for composition in list(SCENARIOS.values()) + [mix(a / 10, n / 10)
                                                         for a in range(11) for n in range(11 - a)]:
            ints = rho_intervals(composition, beta)
            for k in range(1, 100):
                rho = k / 100
                high = MARGIN - rho * (MARGIN - LOW)
                if any(abs(rho - x) < 1e-9 for iv in ints.values() for x in iv):
                    continue  # exactly on a boundary: skip floating-point ties
                brute = set(equilibria(composition, beta, high=high))
                closed = {p for p, (lo, hi) in ints.items() if lo <= rho <= hi}
                assert brute == closed, (beta, composition, rho, brute, closed)


def sensitivity() -> None:
    rho0 = margin_ratio()
    print("\n" + "=" * 78)
    print("SENSITIVITY ANALYSIS: equilibria when one parameter changes (others at baseline)")
    print("=" * 78)
    print(f"Baseline: beta = {BETA}, m = {MARGIN}, L = {LOW}, H = {HIGH}, |dv| = 2.")
    check_rho_invariance()
    check_closed_form()
    print(f"Margins enter only through rho = (m - H)/(m - L), baseline {rho0:.4f}: changing m,")
    print("L or H matters only through rho (checked numerically). Closed-form rho intervals")
    print("checked against a brute-force equilibrium search (beta 0.5-4, 66 mixes, rho 0.01-0.99).")
    names = list(SCENARIOS)
    head = "".join(f"{n:<18}" for n in names)

    # S1. Recommendation effect beta
    print("\n--- S1. Recommendation effect beta ---")
    print(f"  {'beta':<6}{head}")
    for beta in [0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 2.75, 3.0, 4.0]:
        row = "".join(f"{eq_label(equilibria(c, beta)):<18}" for c in SCENARIOS.values())
        print(f"  {beta:<6}{row}")
    print("  Thresholds (above them (H,H) is also an equilibrium):",
          ", ".join(f"{n.split()[1]} {critical_beta(c):.4f}" for n, c in SCENARIOS.items()))

    # S2. Margin ratio rho (equivalently H, L or m)
    print("\n--- S2. Margin ratio rho = (m - H)/(m - L) (shown with L = 0.10, m = 0.30) ---")
    print("  Closed-form rho intervals where each profile is an equilibrium (beta = 1.5):")
    for name, composition in SCENARIOS.items():
        ints = rho_intervals(composition)
        parts = []
        for p in PROFILES:
            lo, hi = ints[p]
            parts.append(f"({p[0]},{p[1]}) " + (f"[{lo:.4f}, {hi:.4f}]" if lo <= hi else "never"))
        print(f"    {name:<13} " + "  ".join(parts))
    print(f"  {'H':<6}{'rho':<7}{head}")
    for high in [0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20, 0.22, 0.24, 0.26, 0.28]:
        row = "".join(f"{eq_label(equilibria(c, high=high)):<18}" for c in SCENARIOS.values())
        print(f"  {high:<6.2f}{margin_ratio(high=high):<7.4f}{row}")
    print(f"  (L,L) is an equilibrium for every beta and mix iff rho <= 1/2 (H >= (m + L)/2),")
    print(f"  because tie/win = (win + lose)/(2 win) > 1/2 always, and tends to 1/2 as beta grows;")
    print(f"  the baseline rho = {rho0:.4f} sits exactly on this boundary.")

    # S3. Preference intensity |dv|
    print("\n--- S3. Preference intensity |dv| (same mixes; new market unaffected) ---")
    print(f"  {'|dv|':<6}{head}")
    for d in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
        row = "".join(f"{eq_label(equilibria(scaled(c, d))):<18}" for c in SCENARIOS.values())
        print(f"  {d:<6}{row}")
    for name in names[:3]:
        c = SCENARIOS[name]
        d_star = critical(lambda d: ("H", "H") in equilibria(scaled(c, d)), 0.0, 4.0)
        print(f"  {name:<13} (H,H) stops being an equilibrium above |dv| = {d_star:.4f}")

    # S4. Composition, continuously
    print("\n--- S4. Composition: share of neutral consumers s (beta = 1.5) ---")
    print(f"  {'s':<6}{'rest split A/B 50:50':<24}{'rest all prefer A':<24}")
    for k in range(11):
        s = k / 10
        bal = eq_label(equilibria(mix((1 - s) / 2, s)))
        dom = eq_label(equilibria(mix(1 - s, s)))
        print(f"  {s:<6.1f}{bal:<24}{dom:<24}")
    for label, prefer_a in [("rest split 50:50", lambda s: (1 - s) / 2), ("rest all prefer A", lambda s: 1 - s)]:
        s_star = critical(lambda s: ("H", "H") in equilibria(mix(prefer_a(s), s)), 0.0, 1.0)
        print(f"  {label:<18}: (H,H) is an equilibrium iff neutral share s >= {s_star:.4f}")

    print("\n  Figure data (paper, Appendix Figure A1): rho_LL = largest rho with (L,L) an equilibrium,")
    print("  rho_HH = smallest rho with (H,H) an equilibrium; between them: asymmetric eq. if")
    print("  rho_LL < rho_HH, both symmetric eq. if rho_HH < rho_LL.")
    print(f"  {'s':<6}{'split: rho_LL':<15}{'rho_HH':<9}{'all A: rho_LL':<15}{'rho_HH':<9}")
    for k in range(21):
        s = k / 20
        bal = rho_intervals(mix((1 - s) / 2, s))
        dom = rho_intervals(mix(1 - s, s))
        print(f"  {s:<6.2f}{bal[('L', 'L')][1]:<15.4f}{bal[('H', 'H')][0]:<9.4f}"
              f"{dom[('L', 'L')][1]:<15.4f}{dom[('H', 'H')][0]:<9.4f}")

    print("\n  Map over all mixes (rows: share preferring A; columns: neutral share; rest prefer B).")
    print("  L = only (L,L); B = (L,L) and (H,H); H = only (H,H); a = asymmetric eq.; - = none")
    print("        " + "".join(f"{n / 10:<5.1f}" for n in range(11)))
    for a in range(11):
        cells = "".join(f"{eq_symbol(equilibria(mix(a / 10, n / 10))):<5}" for n in range(11 - a))
        print(f"  {a / 10:<6.1f}{cells}")

    # S5. Two-way: beta x rho, for each scenario
    print("\n--- S5. Two-way map: beta (rows) x rho (columns), same symbols ---")
    rhos = [0.30 + 0.05 * i for i in range(11)]
    for name, composition in SCENARIOS.items():
        print(f"  {name}")
        print("    beta  " + "".join(f"{r:<5.2f}" for r in rhos))
        for beta in [0.5 + 0.25 * i for i in range(15)]:
            cells = "".join(f"{eq_symbol(equilibria(composition, beta, high=MARGIN - r * (MARGIN - LOW))):<5}"
                            for r in rhos)
            print(f"    {beta:<6.2f}{cells}")


def grid_equilibria(composition: dict, step: float, beta: float = BETA,
                    margin: float = MARGIN) -> list[tuple[float, float]]:
    """Pure Nash equilibria when each seller may choose any commission on the grid
    0, step, 2 step, ..., m (same recommendation rule and demand as the main model)."""
    levels = [round(i * step, 10) for i in range(int(round(margin / step)) + 1)]
    qa = demand_a(composition, beta)
    pay = {(a, b): outcome(qa, a, b, margin)[:2] for a in levels for b in levels}
    tol = 1e-12
    return [(a, b) for a in levels for b in levels
            if all(pay[(a, b)][0] >= pay[(x, b)][0] - tol for x in levels)
            and all(pay[(a, b)][1] >= pay[(a, y)][1] - tol for y in levels)]


def continuous_check() -> None:
    print("\n--- S6. Many commission levels (towards a continuous choice in [0, m]) ---")
    print("  Pure Nash equilibria (C_A, C_B) when commissions lie on a grid from 0 to m:")
    for step in [0.10, 0.05, 0.02, 0.01, 0.005]:
        parts = [f"{n.split()[1]}: " + (", ".join(f"({a:.2f},{b:.2f})" for a, b in eqs) or "none")
                 for n, eqs in ((n, grid_equilibria(c, step)) for n, c in SCENARIOS.items())]
        print(f"  step {step:<6}" + " | ".join(parts))
    print("  With a fine grid there is no pure-strategy equilibrium: at a common commission")
    print("  below m a seller gains by bidding slightly more and winning the recommendation;")
    print("  at m both earn zero and cutting to 0 pays; a seller that loses the recommendation")
    print("  prefers commission 0, and the winner then wants the smallest positive commission.")


# --------------------------------------------------------------------------
# Figures 2 and 3 of the paper: the gain from choosing High instead of Low,
# one parameter at a time (beta in [0, 4]; H in [0.10, 0.30]), others at baseline.
# --------------------------------------------------------------------------

FIGURE_MARKETS = {  # scenario 3 is the mirror image of scenario 2
    "Diverse": [("A", SCENARIOS["1 Diverse"])],
    "Concentrated (A)": [("A", SCENARIOS["2 Concentrated-A"]), ("B", SCENARIOS["2 Concentrated-A"])],
    "New": [("A", SCENARIOS["4 New"])],
}
ROLE = {"Diverse": {"A": "either seller"}, "New": {"A": "either seller"},
        "Concentrated (A)": {"A": "dominant (A)", "B": "entrant (B)"}}


def gains(composition: dict, seller: str, beta: float = BETA,
          high: float = HIGH, low: float = LOW, margin: float = MARGIN) -> tuple[float, float]:
    """Gain in expected payoff per consumer from choosing High instead of Low,
    (1) when the rival plays Low:  (m - H) Q_win - (m - L) Q_tie,
    (2) when the rival plays High: (m - H) Q_tie - (m - L) Q_lose."""
    win, tie, lose = seller_demand(demand_a(composition, beta), seller)
    return (margin - high) * win - (margin - low) * tie, (margin - high) * tie - (margin - low) * lose


def zero_crossing(f, lo: float, hi: float) -> float | None:
    """Root of a function that changes sign once on [lo, hi] (None if no sign change)."""
    if (f(lo) > 0) == (f(hi) > 0):
        return None
    return critical(lambda x: f(x) > 0, lo, hi)


def figures() -> None:
    print("\n" + "=" * 78)
    print("FIGURES 2-3: gain from choosing High instead of Low (per consumer)")
    print("=" * 78)
    print("Figure 2: beta from 0 to 4 (H = 0.20). Figure 3: H from 0.10 to 0.30 (beta = 1.5).")
    print("Positive 'rival Low' gain: (L,L) breaks. Positive 'rival High' gain: matching pays.")
    for b in (BETA, 4.0):
        print(f"  beta = {b}: a neutral consumer buys the recommended product with probability "
              f"{prob_buy_a(0, 'A', b):.4f}; a consumer who prefers A buys A with probability "
              f"{prob_buy_a(2, 'B', b):.4f} when B is recommended")
    for market, sellers in FIGURE_MARKETS.items():
        for seller, comp in sellers:
            role = ROLE[market][seller]
            b_low = zero_crossing(lambda b: gains(comp, seller, beta=b)[0], 0.0, 4.0)
            b_high = zero_crossing(lambda b: gains(comp, seller, beta=b)[1], 0.0, 4.0)
            h_low = zero_crossing(lambda h: gains(comp, seller, high=h)[0], 0.10, 0.30)
            h_high = zero_crossing(lambda h: gains(comp, seller, high=h)[1], 0.10, 0.30)
            fmt = lambda x: "never" if x is None else f"{x:.4f}"
            print(f"  {market:<17}{role:<15} beta: rival-Low gain > 0 above {fmt(b_low)}, "
                  f"rival-High gain > 0 above {fmt(b_high)} | H: rival-Low gain > 0 below "
                  f"{fmt(h_low)}, rival-High gain > 0 below {fmt(h_high)}")
    print("\n  Baseline gains (beta = 1.5, H = 0.20): rival Low / rival High")
    for market, sellers in FIGURE_MARKETS.items():
        for seller, comp in sellers:
            g = gains(comp, seller)
            print(f"    {market:<17}{ROLE[market][seller]:<15}{g[0]:8.4f} {g[1]:8.4f}")
    print("\n  Equilibria along H at beta = 1.5 (changes only at the thresholds above):")
    for high in [0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20, 0.22, 0.24, 0.26, 0.28]:
        row = "".join(f"{eq_label(equilibria(c, high=high)):<18}" for c in SCENARIOS.values())
        print(f"    H = {high:<6.2f}{row}")
    print("\n  Figure coordinates (x, gain rival Low, gain rival High):")
    for label, xs, kw in [("Figure 2, beta", [i / 10 for i in range(41)], "beta"),
                          ("Figure 3, H", [0.10 + i / 100 for i in range(21)], "high")]:
        for market, sellers in FIGURE_MARKETS.items():
            for seller, comp in sellers:
                pts = [(x, *gains(comp, seller, **{kw: x})) for x in xs]
                print(f"  {label} | {market} | {ROLE[market][seller]}")
                print("    rival Low : " + " ".join(f"({x:.2f},{g0:.4f})" for x, g0, _ in pts))
                print("    rival High: " + " ".join(f"({x:.2f},{g1:.4f})" for x, _, g1 in pts))


def main() -> None:
    baseline()
    mechanism()
    selection()
    welfare()
    robustness()
    sensitivity()
    figures()
    continuous_check()


if __name__ == "__main__":
    main()
