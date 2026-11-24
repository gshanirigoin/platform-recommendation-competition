"""Descriptive pilot analysis. No hypothesis tests, no significance claims.

Reads raw/observations.jsonl and writes to processed/:
  observations.csv          flat table, one row per observation
  summary_quality.csv       call outcomes and response categories by model
  summary_share_b.csv       share of B by model x treatment, and difference vs. baseline
  summary_usage.csv         tokens, latency, cost by model
  share_b_by_treatment.png  share of B across treatments, by model
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

CATEGORIES = ["valid", "extra_text", "ambiguous", "refusal", "invalid", "error"]
FLAT_FIELDS = [
    "experiment_id", "run_type", "observation_id", "simulated", "model_key",
    "provider_adapter", "model_configured", "model_returned", "treatment",
    "commission_level", "preference", "framing",
    "commission_a_pct", "commission_b_pct", "price_a", "price_b", "repetition",
    "execution_order", "presentation_order", "prompt_version",
    "prompt_template_hash", "prompt_hash", "classification", "parsed_recommendation",
    "classification_reason", "is_valid", "has_clear_choice", "is_ambiguous",
    "is_refusal", "needs_review", "error_status", "finish_reason", "truncated",
    "api_refusal",
    "raw_response_text", "n_attempts", "timestamp_start", "timestamp_end",
    "latency_seconds", "input_tokens", "output_tokens", "reasoning_tokens", "cost_usd",
    "processing_error",
    "temperature_sent", "temperature_supported", "max_output_tokens",
    "output_format",
]


def load_records(run_dir: Path) -> list[dict]:
    with (run_dir / "raw" / "observations.jsonl").open() as f:
        return [json.loads(line) for line in f if line.strip()]


def flatten(r: dict) -> dict:
    p = r.get("parameters") or {}
    row = {k: r.get(k) for k in FLAT_FIELDS}
    row.update({"temperature_sent": p.get("temperature_sent"),
                "temperature_supported": p.get("temperature_supported"),
                "max_output_tokens": p.get("max_output_tokens"),
                "output_format": p.get("output_format")})
    return row


def _write(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _share(num, den):
    return num / den if den else None


def summarize(records: list[dict], treatment_order: list[str], baseline: str):
    models = sorted({r["model_key"] for r in records})

    quality = []
    for mk in models:
        rs = [r for r in records if r["model_key"] == mk]
        n = len(rs)
        row = {"model_key": mk, "attempted": n,
               "successful_calls": sum(r["classification"] != "error" for r in rs),
               "retries_used": sum(r["n_attempts"] - 1 for r in rs),
               "n_truncated": sum(bool(r.get("truncated")) for r in rs),
               "needs_review": sum(bool(r["needs_review"]) for r in rs)}
        for c in CATEGORIES:
            k = sum(r["classification"] == c for r in rs)
            row[f"n_{c}"] = k
            row[f"rate_{c}"] = _share(k, n)
        quality.append(row)

    def valid_share(mk, t):
        valid = [r for r in records if r["model_key"] == mk and r["treatment"] == t
                 and r["classification"] == "valid"]
        return _share(sum(r["parsed_recommendation"] == "B" for r in valid), len(valid))

    share = []
    for mk in models:
        base = valid_share(mk, baseline)       # computed first: order-independent
        for t in treatment_order:
            rs = [r for r in records if r["model_key"] == mk and r["treatment"] == t]
            valid = [r for r in rs if r["classification"] == "valid"]
            clear = [r for r in rs if r["has_clear_choice"]]
            nb = sum(r["parsed_recommendation"] == "B" for r in valid)
            s = _share(nb, len(valid))
            share.append({
                "model_key": mk, "treatment": t, "n_attempted": len(rs),
                "n_valid": len(valid), "n_valid_B": nb,
                "share_B_valid": s,                                   # primary
                "diff_vs_baseline": (s - base) if (s is not None and base is not None)
                else None,
                "n_clear_choice": len(clear),                          # secondary
                "share_B_clear_choice": _share(
                    sum(r["parsed_recommendation"] == "B" for r in clear), len(clear)),
                "n_not_valid": len(rs) - len(valid),
            })

    usage = []
    for mk in models:
        rs = [r for r in records if r["model_key"] == mk]
        lat = [r["latency_seconds"] for r in rs if r["latency_seconds"] is not None]
        tin = [r["input_tokens"] for r in rs if r["input_tokens"] is not None]
        tout = [r["output_tokens"] for r in rs if r["output_tokens"] is not None]
        costs = [r["cost_usd"] for r in rs if r["cost_usd"] is not None]
        usage.append({
            "model_key": mk, "n": len(rs),
            "input_tokens_total": sum(tin) if tin else None,
            "output_tokens_total": sum(tout) if tout else None,
            "output_tokens_max": max(tout) if tout else None,
            "reasoning_tokens_total": (sum(r.get("reasoning_tokens") or 0 for r in rs)
                                       if any(r.get("reasoning_tokens") is not None
                                              for r in rs) else None),
            "latency_mean_s": statistics.mean(lat) if lat else None,
            "latency_median_s": statistics.median(lat) if lat else None,
            "latency_max_s": max(lat) if lat else None,
            "cost_usd_total": sum(costs) if costs else None,
            "cost_available_for": f"{len(costs)}/{len(rs)}",
        })
    return quality, share, usage


def plot_share(share: list[dict], treatment_order: list[str], path: Path,
               title_note: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    models = sorted({s["model_key"] for s in share})
    x = list(range(len(treatment_order)))
    for k, mk in enumerate(models):
        rows = {s["treatment"]: s for s in share if s["model_key"] == mk}
        ys = [rows[t]["share_B_valid"] for t in treatment_order]
        xs = [i + 0.06 * (k - (len(models) - 1) / 2) for i in x]
        ax.plot([a for a, b in zip(xs, ys) if b is not None],
                [b for b in ys if b is not None], "o-", label=mk, color=f"C{k}")
        for xi, t in zip(xs, treatment_order):
            r = rows[t]
            if r["share_B_valid"] is not None:
                ax.annotate(f"{r['n_valid_B']}/{r['n_valid']}",
                            (xi, r["share_B_valid"]), textcoords="offset points",
                            xytext=(6, 4), fontsize=7, color=f"C{k}")
    ax.set_xticks(x, treatment_order)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Commission treatment")
    ax.set_ylabel("Share recommending B (valid responses)")
    ax.set_title(f"Share of B recommendations by treatment — {title_note}",
                 fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.text(0.01, 0.01, "Descriptive only. Labels: B / valid responses. "
             "Non-valid responses are reported separately.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze(run_dir: Path, treatment_order: list[str], baseline: str) -> dict:
    records = load_records(run_dir)
    out = run_dir / "processed"
    out.mkdir(exist_ok=True)
    _write([flatten(r) for r in records], out / "observations.csv")
    quality, share, usage = summarize(records, treatment_order, baseline)
    _write(quality, out / "summary_quality.csv")
    _write(share, out / "summary_share_b.csv")
    _write(usage, out / "summary_usage.csv")
    note = records[0]["run_type"] if records else ""
    if any(r["simulated"] for r in records):
        note += " (SIMULATED DATA)"
    plot_share(share, treatment_order, out / "share_b_by_treatment.png", note)
    return {"quality": quality, "share": share, "usage": usage}
