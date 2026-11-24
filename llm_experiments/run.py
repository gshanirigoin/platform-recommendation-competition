"""Command-line entry point. Run from the repository root, e.g.

  .venv/bin/python llm_experiments/run.py plan    --config llm_experiments/config/pilot.toml
  .venv/bin/python llm_experiments/run.py example --config llm_experiments/config/pilot.toml
  .venv/bin/python llm_experiments/run.py run     --config llm_experiments/config/pilot.toml --execute
  .venv/bin/python llm_experiments/run.py analyze --config llm_experiments/config/pilot.toml

`plan` and `example` never contact any API. `run` contacts the APIs only with
--execute; without it, it stops after showing what would be run.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llmexp.analysis import analyze  # noqa: E402
from llmexp.clients import build_request  # noqa: E402
from llmexp.config import LLM_EXP_DIR, load_config  # noqa: E402
from llmexp.costs import check_budget, estimate_costs, format_estimate  # noqa: E402
from llmexp.design import build_design  # noqa: E402
from llmexp.prompts import load_templates, prompt_hash, template_hash  # noqa: E402
from llmexp.runner import (load_dotenv, preflight, render_for,  # noqa: E402
                           run_experiment, simulated_example)


def cmd_plan(cfg) -> None:
    design = build_design(cfg)
    templates = load_templates(cfg.prompt_dir)
    print(f"Experiment {cfg.experiment_id} ({cfg.run_type}); output -> {cfg.run_dir}")
    print(f"Prompt {cfg.prompt_version}, template hash {template_hash(cfg.prompt_dir)}")
    print(f"Seed {cfg.seed}; presentation order mode: {cfg.presentation_order}")
    print(f"{len(design)} planned observations "
          f"({len(cfg.models)} models x {len(cfg.treatments)} treatments x "
          f"{cfg.repetitions} repetitions)")
    print("Per model/treatment:", dict(Counter((o.model_key, o.treatment)
                                               for o in design)))
    print("Presentation orders:", dict(Counter(o.presentation_order for o in design)))
    print("\nExecution order:")
    for o in design:
        print(f"  {o.execution_order:>3}  {o.model_key:<10} {o.treatment:<4} "
              f"rep {o.repetition}  order {o.presentation_order}")

    shown = set()
    for o in design:
        key = (o.treatment, o.presentation_order)
        if key in shown:
            continue
        shown.add(key)
        system, user = render_for(cfg, o, templates)
        print(f"\n===== {o.treatment}, order {o.presentation_order} "
              f"(prompt hash {prompt_hash(system, user)[:12]}) =====")
        print("[SYSTEM]\n" + system + "\n[USER]\n" + user)

    print("\nRequest payload per model (no API key; messages abbreviated):")
    o = design[0]
    system, user = render_for(cfg, o, templates)
    for m in cfg.models:
        req = build_request(m, system, user, cfg.temperature_for(m),
                            cfg.max_tokens_for(m))
        payload = json.loads(json.dumps(req.payload))
        for msg in payload.get("messages", []):
            msg["content"] = msg["content"][:40] + "..."
        if "system" in payload:
            payload["system"] = payload["system"][:40] + "..."
        print(f"\n--- {m.key} -> POST {req.url}")
        print(json.dumps(payload, indent=2))
        print("parameters:", json.dumps(req.params_record))

    print("\n" + format_estimate(estimate_costs(cfg)))
    problems = preflight(cfg)
    print("\nPreflight for a real run:",
          "OK" if not problems else "NOT READY\n  - " + "\n  - ".join(problems))


def main() -> None:
    p = argparse.ArgumentParser(description="LLM commission-incentive experiments")
    p.add_argument("command", choices=["plan", "example", "run", "analyze"])
    p.add_argument("--config", required=True)
    p.add_argument("--execute", action="store_true",
                   help="actually call the APIs (costs money)")
    p.add_argument("--resume", action="store_true",
                   help="fill only observations without a record")
    p.add_argument("--allow-unknown-cost", action="store_true",
                   help="run even if pricing is not configured for every model")
    p.add_argument("--out", help="example: write the simulated record to this file")
    args = p.parse_args()

    loaded = load_dotenv(LLM_EXP_DIR / ".env")
    cfg = load_config(args.config)

    if args.command == "plan":
        if loaded:
            print("Loaded from .env:", ", ".join(loaded))
        cmd_plan(cfg)
    elif args.command == "example":
        rec = simulated_example(cfg)
        text = json.dumps(rec, indent=2, ensure_ascii=False)
        if args.out:
            out = Path(args.out)
            if out.exists() and out.name != "example_record_SIMULATED.json":
                sys.exit(f"{out} exists; refusing to overwrite it.")
            out.write_text(text + "\n")
            print(f"Simulated record written to {args.out}")
        else:
            print(text)
    elif args.command == "run":
        est = estimate_costs(cfg)
        print(format_estimate(est))
        problems = preflight(cfg) + check_budget(est, args.allow_unknown_cost)
        if not args.execute:
            print("Dry run: no API calls made. Review with `plan`, then re-run with "
                  "--execute to call the APIs.")
            print("Preflight:", "OK" if not problems else
                  "NOT READY\n  - " + "\n  - ".join(problems))
            return
        if problems:
            sys.exit("Not executed:\n  - " + "\n  - ".join(problems))
        run_dir = run_experiment(cfg, resume=args.resume,
                                 allow_unknown_cost=args.allow_unknown_cost)
        analyze(run_dir, [t.name for t in cfg.treatments], cfg.baseline_treatment)
        print(f"Done. Outputs in {run_dir}")
    elif args.command == "analyze":
        analyze(cfg.run_dir, [t.name for t in cfg.treatments], cfg.baseline_treatment)
        print(f"Analysis written to {cfg.run_dir / 'processed'}")


if __name__ == "__main__":
    main()
