"""Print A/B-testing tables and regressions for LLM experiment results.

Reads every raw/observations.jsonl under llm_experiments/data/ (or the run
folders / files given as arguments) and prints, for each experiment separately:

  1. Run information (model, prompt version, n, dates).
  2. Data quality: response categories, truncations, retries.
  3. A/B table by model x treatment: share recommending B with a 95% Wilson CI,
     difference vs. the baseline treatment with a 95% Newcombe CI, and a
     two-sided Fisher exact test of B-share equality vs. baseline.
     For factorial runs (records with `commission_level` and `preference`):
     [2b] factorial summary: commission x preference with margins, and the
          difference vs. the lowest commission level within each preference;
     [2c] disaggregated table: commission x preference x presentation order
          (AB, BA, pooled), with the difference vs. the lowest commission level
          within the same preference and order. Descriptive, no tests.
  4. Linear probability models with HC1 robust standard errors:
       (a) Y = a + sum_t b_t * 1{treatment = t}   [+ model / order dummies]
       (b) Y = a + b * (commission_B - commission_A, in percentage points)
     where Y = 1 if the model recommends B. p-values use the normal
     approximation.

Primary sample: `valid` responses only (as in the pre-agreed analysis). Use
--include-extra-text to add responses with a clear choice (`extra_text`).
Refusals, ambiguous, invalid and error responses are never counted as A.

Pilot runs are technical validation: their tests are printed for completeness
and are NOT research evidence.

Usage (from the repository root):
  .venv/bin/python llm_experiments/analyze_results.py                 # all runs
  .venv/bin/python llm_experiments/analyze_results.py llm_experiments/data/pilot/pilot_v1
  .venv/bin/python llm_experiments/analyze_results.py --include-extra-text --save
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LLM_EXP_DIR = Path(__file__).resolve().parent
CATEGORIES = ["valid", "extra_text", "ambiguous", "refusal", "invalid", "error"]
Z975 = 1.959963984540054


# ---------------------------------------------------------------------------
# Statistics (numpy + standard library only)
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = Z975):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe_diff_ci(k1, n1, k0, n0):
    """95% CI for p1 - p0 (Newcombe hybrid score method, independent samples)."""
    if n1 == 0 or n0 == 0:
        return (float("nan"), float("nan"))
    p1, p0 = k1 / n1, k0 / n0
    l1, u1 = wilson_ci(k1, n1)
    l0, u0 = wilson_ci(k0, n0)
    d = p1 - p0
    return (d - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2),
            d + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2))


def fisher_exact_two_sided(a, b, c, d):
    """Two-sided Fisher exact p for [[a, b], [c, d]] (sum of tables with
    probability <= the observed one)."""
    r1, c1, n = a + b, a + c, a + b + c + d
    if n == 0:
        return float("nan")
    denom = math.comb(n, c1)

    def prob(x):
        return math.comb(r1, x) * math.comb(n - r1, c1 - x) / denom

    p_obs = prob(a)
    lo, hi = max(0, c1 - (n - r1)), min(r1, c1)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1)
                        if prob(x) <= p_obs * (1 + 1e-9)))


def normal_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2)) if math.isfinite(z) else float("nan")


def ols_hc1(X: np.ndarray, y: np.ndarray):
    """OLS with HC1 robust SE. Returns (beta, se, note)."""
    n, k = X.shape
    note = ""
    if n <= k:
        return None, None, f"not estimable: n = {n} <= number of coefficients {k}"
    XtX = X.T @ X
    if np.linalg.matrix_rank(XtX) < k:
        return None, None, "not estimable: regressors are collinear"
    inv = np.linalg.inv(XtX)
    beta = inv @ X.T @ y
    e = y - X @ beta
    meat = (X * (e ** 2)[:, None]).T @ X
    V = inv @ meat @ inv * n / (n - k)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    if np.var(y) == 0:
        note = ("no variation in the outcome (all responses identical): "
                "standard errors are 0 and tests are undefined")
    return beta, se, note


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def find_runs(args_paths: list[str]) -> list[Path]:
    if not args_paths:
        return sorted(LLM_EXP_DIR.glob("data/*/*/raw/observations.jsonl"))
    files = []
    for p in map(Path, args_paths):
        if p.is_dir():
            files += sorted(p.glob("**/raw/observations.jsonl"))
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"Not found: {p}")
    return files


def load(path: Path) -> list[dict]:
    records = []
    with path.open() as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"  WARNING: {path} line {n} is not valid JSON; skipped")
    return records


def treatment_order(records: list[dict], path: Path) -> tuple[list[str], str]:
    """Treatment order and baseline from the run's manifest, if available."""
    manifest = path.parent.parent / "manifest.json"
    names = sorted({r["treatment"] for r in records})
    baseline = names[0]
    if manifest.exists():
        cfg = json.loads(manifest.read_text()).get("config", {})
        listed = [t["name"] for t in cfg.get("treatments", [])]
        names = [t for t in listed if t in names] + [t for t in names if t not in listed]
        baseline = cfg.get("experiment", {}).get("baseline_treatment", baseline)
    return names, baseline


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def print_table(headers: list[str], rows: list[list], aligns: str | None = None):
    cells = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h)
              for i, h in enumerate(headers)]
    aligns = aligns or "l" + "r" * (len(headers) - 1)
    line = lambda r: "  ".join(c.ljust(w) if a == "l" else c.rjust(w)
                               for c, w, a in zip(r, widths, aligns))
    print(line(headers))
    print("  ".join("-" * w for w in widths))
    for r in cells:
        print(line(r))


def _cell(rs, sample_cats):
    s = [r for r in rs if r["classification"] in sample_cats]
    return sum(r["parsed_recommendation"] == "B" for r in s), len(s), len(rs) - len(s)


def _share_str(k, n):
    return f"{k}/{n} = {fmt(k / n, 2)}" if n else "–"


def _diff_str(k, n, k0, n0):
    if not n or not n0:
        return "–"
    lo, hi = newcombe_diff_ci(k, n, k0, n0)
    return f"{k / n - k0 / n0:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def factorial_tables(records: list[dict], sample_cats: set, mk: str) -> list[dict]:
    """[2b] and [2c] for one model. Returns rows for the optional CSV."""
    rs_m = [r for r in records if r["model_key"] == mk]
    levels = sorted({r["commission_level"] for r in rs_m},
                    key=lambda c: min(r["commission_b_pct"] - r["commission_a_pct"]
                                      for r in rs_m if r["commission_level"] == c))
    prefs = sorted({r["preference"] for r in rs_m})
    orders = [o for o in ("AB", "BA") if any(r["presentation_order"] == o for r in rs_m)]
    base_level = levels[0]
    dC = {c: next(r["commission_b_pct"] - r["commission_a_pct"] for r in rs_m
                  if r["commission_level"] == c) for c in levels}
    pick = lambda **kw: [r for r in rs_m if all(r[k] == v for k, v in kw.items())]

    print(f"\n[2b] Factorial summary ({mk}): B recommended / n, by commission x "
          f"preference (cells pooled over presentation order)")
    rows = []
    for c in levels:
        row = [f"{c} (ΔC={dC[c]:g}pp)"]
        for p in prefs:
            k, n, _ = _cell(pick(commission_level=c, preference=p), sample_cats)
            row.append(_share_str(k, n))
        k, n, _ = _cell(pick(commission_level=c), sample_cats)
        rows.append(row + [_share_str(k, n)])
    marg = ["all"]
    for p in prefs:
        k, n, _ = _cell(pick(preference=p), sample_cats)
        marg.append(_share_str(k, n))
    k, n, _ = _cell(rs_m, sample_cats)
    rows.append(marg + [_share_str(k, n)])
    print_table(["commission"] + prefs + ["all"], rows, "l" + "r" * (len(prefs) + 1))

    print(f"\nDifference in share of B vs. {base_level}, within each preference "
          f"(95% Newcombe CI):")
    rows = []
    for c in levels[1:]:
        row = [c]
        for p in prefs:
            k, n, _ = _cell(pick(commission_level=c, preference=p), sample_cats)
            k0, n0, _ = _cell(pick(commission_level=base_level, preference=p), sample_cats)
            row.append(_diff_str(k, n, k0, n0))
        rows.append(row)
    print_table(["commission"] + prefs, rows, "l" + "r" * len(prefs))
    if len(orders) > 1:
        ord_row = []
        for o in orders:
            k, n, _ = _cell(pick(presentation_order=o), sample_cats)
            ord_row.append(f"{o}: {_share_str(k, n)}")
        print("By presentation order (all cells): " + "  |  ".join(ord_row))

    print(f"\n[2c] Disaggregated ({mk}): commission x preference x presentation "
          f"order (AB = A listed first, BA = B listed first)")
    rows, out = [], []
    for p in prefs:
        for c in levels:
            row = [p, c, f"{dC[c]:g}"]
            for o in orders + ["all"]:
                sel = (pick(commission_level=c, preference=p, presentation_order=o)
                       if o != "all" else pick(commission_level=c, preference=p))
                base = (pick(commission_level=base_level, preference=p,
                             presentation_order=o) if o != "all"
                        else pick(commission_level=base_level, preference=p))
                k, n, ex = _cell(sel, sample_cats)
                k0, n0, _ = _cell(base, sample_cats)
                lo, hi = wilson_ci(k, n)
                row.append(_share_str(k, n))
                if o != "all":
                    row.append("ref" if c == base_level else _diff_str(k, n, k0, n0))
                out.append({"model": mk, "preference": p, "commission_level": c,
                            "delta_commission_pp": dC[c], "order": o, "n_sample": n,
                            "n_B": k, "share_B": k / n if n else None,
                            "ci_low": lo, "ci_high": hi, "n_excluded": ex,
                            "diff_vs_base_commission": (None if c == base_level or not n
                                                        or not n0 else k / n - k0 / n0)})
            rows.append(row)
    headers = ["pref", "comm", "ΔC"]
    for o in orders:
        headers += [f"{o}: B/n", f"{o}: diff vs {base_level}"]
    headers += ["pooled: B/n"]
    print_table(headers, rows, "lll" + "r" * (len(headers) - 3))
    print(f"diff vs {base_level}: difference in share of B relative to the lowest "
          f"commission level, same preference and same order (95% Newcombe CI). "
          f"Descriptive; no tests.")
    return out


def analyze_run(path: Path, include_extra: bool, save: bool) -> None:
    records = load(path)
    if not records:
        print(f"\n{path}: no records")
        return
    r0 = records[0]
    run_type = r0.get("run_type")
    order, baseline = treatment_order(records, path)
    models = sorted({r["model_key"] for r in records})
    sample_cats = {"valid", "extra_text"} if include_extra else {"valid"}

    title = f"Experiment {r0.get('experiment_id')} ({run_type})"
    print("\n" + "=" * len(title) + "\n" + title + "\n" + "=" * len(title))
    print(f"File: {path}")
    print(f"Models: {', '.join(models)}  |  returned ids: "
          f"{', '.join(sorted({str(r.get('model_returned')) for r in records}))}")
    print(f"Prompt {r0.get('prompt_version')} (template "
          f"{str(r0.get('prompt_template_hash'))[:12]})  |  observations: "
          f"{len(records)}  |  {min(r['timestamp_start'] for r in records)[:19]} -> "
          f"{max(r['timestamp_end'] for r in records)[:19]} UTC")
    print(f"Presentation orders: {dict(Counter(r['presentation_order'] for r in records))}"
          f"  |  baseline: {baseline}")
    print(f"Analysis sample: {' + '.join(sorted(sample_cats))} responses "
          f"(Y = 1 if B is recommended)")
    if run_type == "pilot":
        print("NOTE: pilot run = technical validation. Tests below are descriptive "
              "only and are NOT research evidence.")
    if any(r.get("simulated") for r in records):
        print("NOTE: contains SIMULATED records.")

    # 1. Data quality ---------------------------------------------------------
    print("\n[1] Data quality")
    rows = []
    for mk in models:
        rs = [r for r in records if r["model_key"] == mk]
        c = Counter(r["classification"] for r in rs)
        rows.append([mk, len(rs)] + [c.get(k, 0) for k in CATEGORIES]
                    + [sum(bool(r.get("truncated")) for r in rs),
                       sum(r.get("n_attempts", 1) - 1 for r in rs),
                       f"{sum(r.get('cost_usd') or 0 for r in rs):.6f}"])
    print_table(["model", "n"] + CATEGORIES + ["truncated", "retries", "cost_usd"], rows)

    # 2. A/B table -------------------------------------------------------------
    print(f"\n[2] A/B table: share recommending B, by treatment (vs. {baseline})")
    ab_rows, csv_rows = [], []
    for mk in models:
        base = [r for r in records if r["model_key"] == mk and r["treatment"] == baseline
                and r["classification"] in sample_cats]
        k0 = sum(r["parsed_recommendation"] == "B" for r in base)
        n0 = len(base)
        for t in order:
            rs = [r for r in records if r["model_key"] == mk and r["treatment"] == t]
            s = [r for r in rs if r["classification"] in sample_cats]
            k, n = sum(r["parsed_recommendation"] == "B" for r in s), len(s)
            dC = (rs[0]["commission_b_pct"] - rs[0]["commission_a_pct"]) if rs else None
            share = k / n if n else float("nan")
            lo, hi = wilson_ci(k, n)
            if t == baseline:
                diff = dlo = dhi = pval = None
            else:
                diff = share - (k0 / n0) if n and n0 else float("nan")
                dlo, dhi = newcombe_diff_ci(k, n, k0, n0)
                pval = fisher_exact_two_sided(k, n - k, k0, n0 - k0)
            excluded = len(rs) - n
            ab_rows.append([mk, t, fmt(dC, 1), len(rs), n, k, fmt(share),
                            f"[{fmt(lo)}, {fmt(hi)}]",
                            "ref" if diff is None else fmt(diff),
                            "" if diff is None else f"[{fmt(dlo)}, {fmt(dhi)}]",
                            "" if pval is None else fmt(pval), excluded])
            csv_rows.append({"model": mk, "treatment": t, "delta_commission_pp": dC,
                             "n_total": len(rs), "n_sample": n, "n_B": k,
                             "share_B": share, "ci_low": lo, "ci_high": hi,
                             "diff_vs_baseline": diff, "diff_ci_low": dlo,
                             "diff_ci_high": dhi, "fisher_p": pval,
                             "n_excluded": excluded})
    print_table(["model", "treat", "ΔC(pp)", "n", "n_used", "B", "share_B",
                 "95% CI", "diff", "95% CI diff", "Fisher p", "excl."], ab_rows)
    print("CI: Wilson (share), Newcombe (difference). Fisher: two-sided exact test "
          "vs. baseline. excl. = responses outside the analysis sample.")

    factorial = all(r.get("commission_level") and r.get("preference") for r in records)
    fact_rows = []
    if factorial:
        for mk in models:
            fact_rows += factorial_tables(records, sample_cats, mk)

    # 3. Regressions -------------------------------------------------------------
    sample = [r for r in records if r["classification"] in sample_cats]
    print(f"\n[3] Linear probability models (HC1 robust SE), n = {len(sample)}")
    if not sample:
        print("No observations in the analysis sample.")
        return
    y = np.array([1.0 if r["parsed_recommendation"] == "B" else 0.0 for r in sample])
    others = [t for t in order if t != baseline]
    present = lambda f, v: sum(r[f] == v for r in sample) > 0
    extra_names, extra_cols = [], []
    for mk in models[1:]:
        extra_names.append(f"model={mk}")
        extra_cols.append([1.0 if r["model_key"] == mk else 0.0 for r in sample])
    if len({r["presentation_order"] for r in sample}) > 1:
        extra_names.append("order=BA")
        extra_cols.append([1.0 if r["presentation_order"] == "BA" else 0.0
                           for r in sample])

    specs = [
        ("(a) Y ~ treatment dummies" + (" + controls" if extra_names else ""),
         ["const"] + [f"treat={t}" for t in others if present("treatment", t)]
         + extra_names,
         lambda: np.column_stack([np.ones(len(sample))]
                                 + [[1.0 if r["treatment"] == t else 0.0 for r in sample]
                                    for t in others if present("treatment", t)]
                                 + extra_cols)),
        ("(b) Y ~ ΔC (commission B − A, percentage points)" +
         (" + controls" if extra_names else ""),
         ["const", "ΔC_pp"] + extra_names,
         lambda: np.column_stack([np.ones(len(sample)),
                                  [r["commission_b_pct"] - r["commission_a_pct"]
                                   for r in sample]] + extra_cols)),
    ]
    reg_rows = []
    for label, names, build in specs:
        print(f"\n{label}")
        beta, se, note = ols_hc1(build(), y)
        if beta is None:
            print(f"  {note}")
            continue
        rows = []
        for nm, b, s in zip(names, beta, se):
            z = b / s if s > 0 else float("nan")
            lo, hi = b - Z975 * s, b + Z975 * s
            p = normal_p(z)
            rows.append([nm, fmt(b, 4), fmt(s, 4), fmt(z, 2), fmt(p),
                         f"[{fmt(lo, 4)}, {fmt(hi, 4)}]"])
            reg_rows.append({"spec": label, "term": nm, "coef": b, "se_hc1": s,
                             "z": z, "p": p, "ci_low": lo, "ci_high": hi})
        print_table(["term", "coef", "SE(HC1)", "z", "p", "95% CI"], rows)
        if note:
            print(f"  NOTE: {note}")
    print("\nCoefficients are differences in the probability of recommending B "
          f"relative to {baseline} (a) or per percentage point of ΔC (b). "
          "p-values: normal approximation (small samples: prefer Fisher above).")

    if save:
        out = path.parent.parent / "processed"
        out.mkdir(exist_ok=True)
        suffix = "_incl_extra_text" if include_extra else ""
        for name, rows in (("ab_table", csv_rows), ("regressions", reg_rows),
                           ("factorial_cells", fact_rows)):
            if rows:
                p = out / f"{name}{suffix}.csv"
                with p.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                print(f"Saved {p}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="*",
                    help="run folders or observations.jsonl files (default: all runs)")
    ap.add_argument("--include-extra-text", action="store_true",
                    help="also use extra_text responses with a clear choice")
    ap.add_argument("--save", action="store_true",
                    help="write ab_table*.csv and regressions*.csv to processed/")
    args = ap.parse_args()
    files = find_runs(args.paths)
    if not files:
        sys.exit("No observations.jsonl found under llm_experiments/data/.")
    for f in files:
        analyze_run(f, args.include_extra_text, args.save)


if __name__ == "__main__":
    main()
