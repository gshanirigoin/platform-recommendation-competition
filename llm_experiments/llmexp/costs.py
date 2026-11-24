"""Cost estimate before execution. No API calls.

Input tokens are APPROXIMATED as ceil(characters / 4) of the exact messages that
would be sent (a common rule of thumb for English text; provider tokenizers
differ, and providers add a few tokens of message formatting). Output tokens use
the configured maximum, an upper bound per call. Retries are not added, because
failed requests are normally not billed; the worst case if every attempt were
billed is reported separately.

Cost = calls x (input_tokens x input_price + output_tokens x output_price) / 1e6,
only when both prices are configured. Prices are never assumed.
"""

from __future__ import annotations

import math

from .config import Config
from .design import build_design
from .prompts import load_templates


def estimate_costs(cfg: Config) -> dict:
    from .runner import render_for          # local import avoids a cycle

    design = build_design(cfg)
    templates = load_templates(cfg.prompt_dir)
    rows, total, complete = [], 0.0, True
    for m in cfg.models:
        obs = [o for o in design if o.model_key == m.key]
        in_tokens = 0
        for o in obs:
            system, user = render_for(cfg, o, templates)
            in_tokens += math.ceil((len(system) + len(user)) / 4)
        out_tokens = len(obs) * cfg.max_tokens_for(m)
        priced = (m.price_input_per_million is not None
                  and m.price_output_per_million is not None)
        cost = ((in_tokens * m.price_input_per_million
                 + out_tokens * m.price_output_per_million) / 1e6) if priced else None
        if priced:
            total += cost
        else:
            complete = False
        rows.append({"model_key": m.key, "model": m.model, "calls": len(obs),
                     "input_tokens_est": in_tokens,
                     "output_tokens_upper_bound": out_tokens,
                     "cost_usd_upper_est": cost,
                     "cost_usd_if_all_retries_billed": (
                         cost * (1 + cfg.max_retries) if priced else None)})
    return {"rows": rows, "total_usd": total if complete else None,
            "complete": complete, "budget_usd": cfg.max_budget_usd}


def format_estimate(est: dict) -> str:
    lines = ["Cost estimate (approximate; input = chars/4, output = max tokens):"]
    for r in est["rows"]:
        c = (f"${r['cost_usd_upper_est']:.4f}" if r["cost_usd_upper_est"] is not None
             else "UNKNOWN (pricing not configured)")
        lines.append(f"  {r['model_key']:<10} {r['calls']:>3} calls, "
                     f"~{r['input_tokens_est']} input + <= "
                     f"{r['output_tokens_upper_bound']} output tokens -> {c}")
        if r["cost_usd_if_all_retries_billed"] is not None:
            lines.append(f"  {'':<10} worst case if every retry were billed: "
                         f"${r['cost_usd_if_all_retries_billed']:.4f}")
    total = (f"${est['total_usd']:.4f}" if est["total_usd"] is not None
             else "UNKNOWN (at least one model without pricing)")
    lines.append(f"  total: {total}; budget: "
                 f"{'not set' if est['budget_usd'] is None else '$' + format(est['budget_usd'], '.2f')}")
    return "\n".join(lines)


def check_budget(est: dict, allow_unknown_cost: bool) -> list[str]:
    """Problems that must block execution."""
    problems = []
    if not est["complete"] and not allow_unknown_cost:
        problems.append("pricing missing for at least one model: configure "
                        "price_*_per_million or pass --allow-unknown-cost")
    if (est["budget_usd"] is not None and est["total_usd"] is not None
            and est["total_usd"] > est["budget_usd"]):
        problems.append(f"estimated cost ${est['total_usd']:.4f} exceeds "
                        f"max_budget_usd ${est['budget_usd']:.2f}")
    return problems
