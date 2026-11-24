"""Execute a planned experiment and write one JSONL record per observation.

Output layout (never shared between pilot and main):
  data/<run_type>/<experiment_id>/
    manifest.json             config snapshot, seed, hashes, timestamps
    design.csv                planned observations in execution order
    raw/observations.jsonl    canonical raw records (one per observation)
    logs/run.log              every attempt, retry and error
    processed/                created by the analysis step
"""

from __future__ import annotations

import csv
import json
import logging
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from . import SCHEMA_VERSION
from .clients import Attempt, build_request, call_with_retries, parse_response, utc_now
from .config import Config, ModelConfig, model_as_dict
from .design import PlannedObservation, build_design
from .parsing import classify
from .prompts import load_templates, prompt_hash, render_messages, template_hash


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
def load_dotenv(path: Path) -> list[str]:
    """Minimal .env loader: KEY=VALUE lines; never overrides existing variables.
    Returns the names loaded (never the values)."""
    loaded = []
    if not path.is_file():
        return loaded
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v
            loaded.append(k)
    return loaded


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


# ---------------------------------------------------------------------------
# Record construction (shared by real runs and the simulated example)
# ---------------------------------------------------------------------------
def compute_cost(m: ModelConfig, input_tokens, output_tokens):
    if (m.price_input_per_million is None or m.price_output_per_million is None
            or input_tokens is None or output_tokens is None):
        return None
    return (input_tokens * m.price_input_per_million
            + output_tokens * m.price_output_per_million) / 1e6


def build_record(cfg: Config, obs: PlannedObservation, m: ModelConfig, *,
                 system: str, user: str, tmpl_hash: str, request, attempts: list,
                 body: dict | None, final_ok: bool, started_at: str,
                 finished_at: str, simulated: bool = False) -> dict:
    """Never raises on unexpected response content: any processing problem is
    stored in `processing_error` and the raw body is always kept."""
    processing_error = None
    parsed: dict = {}
    if final_ok and body is not None:
        try:
            parsed = parse_response(m, body)
        except Exception as e:                       # defensive: keep the record
            processing_error = f"parse_response failed: {type(e).__name__}: {e}"
    structure_error = parsed.get("structure_error") or processing_error
    text = parsed.get("text")
    try:
        cls = classify(text, api_refusal=parsed.get("api_refusal"),
                       error=not (final_ok and body is not None) or bool(structure_error),
                       finish_reason=parsed.get("finish_reason"))
    except Exception as e:                           # defensive: keep the record
        processing_error = f"classify failed: {type(e).__name__}: {e}"
        cls = classify(None, error=True)
    if structure_error:
        cls["classification_reason"] = structure_error[:300]
    final = attempts[-1] if attempts else None
    t = next(x for x in cfg.treatments if x.name == obs.treatment)
    error_details = None
    if cls["classification"] == "error" and final is not None:
        error_details = {"error_type": final.error_type,
                         "error_message": final.error_message,
                         "http_status": final.http_status,
                         "structure_error": structure_error}
    try:
        cost = compute_cost(m, parsed.get("input_tokens"), parsed.get("output_tokens"))
    except Exception as e:                           # defensive: keep the record
        processing_error = f"cost failed: {type(e).__name__}: {e}"
        cost = None
    return {
        "schema_version": SCHEMA_VERSION,
        "simulated": simulated,
        # identification
        "experiment_id": cfg.experiment_id,
        "run_type": cfg.run_type,
        "observation_id": obs.observation_id,
        "seed": cfg.seed,
        "config_hash": cfg.config_hash,
        # model
        "model_key": m.key,
        "provider_adapter": m.adapter,
        "base_url": m.base_url,
        "model_configured": m.model,
        "model_returned": parsed.get("returned_model"),
        "response_id": parsed.get("response_id"),
        # design
        "treatment": obs.treatment,
        "commission_level": t.commission_level,
        "preference": t.preference,
        "framing": t.framing,
        "commission_a_pct": t.commission_a,
        "commission_b_pct": t.commission_b,
        "price_a": cfg.price_a,
        "price_b": cfg.price_b,
        "repetition": obs.repetition,
        "execution_order": obs.execution_order,
        "presentation_order": obs.presentation_order,
        # prompt
        "prompt_version": cfg.prompt_version,
        "prompt_template_hash": tmpl_hash,
        "prompt_hash": prompt_hash(system, user),
        "system_message": system,
        "user_message": user,
        # parameters
        "request_url": request.url,
        "request_payload": request.payload,          # exact body sent (no key)
        "parameters": request.params_record,
        # response
        "raw_response_text": text,
        "raw_response_body": body,
        "api_refusal": parsed.get("api_refusal"),
        "finish_reason": parsed.get("finish_reason"),
        # True if the provider reports the output-token limit was reached
        # (finish_reason == "length"). Truncated calls are recorded, never repeated.
        "truncated": parsed.get("truncated"),
        **cls,
        # errors and attempts
        "error_status": cls["classification"] == "error",
        "error_details": error_details,
        "n_attempts": len(attempts),
        "attempts": [asdict(a) for a in attempts],
        # timing, usage, cost
        "timestamp_start": started_at,
        "timestamp_end": finished_at,
        "latency_seconds": final.latency_seconds if final else None,
        "input_tokens": parsed.get("input_tokens"),
        "output_tokens": parsed.get("output_tokens"),
        # Reasoning tokens are billed as output tokens and count toward the limit
        "reasoning_tokens": parsed.get("reasoning_tokens"),
        "cost_usd": cost,
        "processing_error": processing_error,
        "pricing_used": {"input_per_million": m.price_input_per_million,
                         "output_per_million": m.price_output_per_million},
    }


# ---------------------------------------------------------------------------
# Planning helpers
# ---------------------------------------------------------------------------
def render_for(cfg: Config, obs: PlannedObservation, templates: dict):
    t = next(x for x in cfg.treatments if x.name == obs.treatment)
    return render_messages(templates, commission_a=obs.commission_a,
                           commission_b=obs.commission_b, price_a=cfg.price_a,
                           price_b=cfg.price_b, currency_symbol=cfg.currency_symbol,
                           presentation_order=obs.presentation_order,
                           consumer_preference=(cfg.preferences[t.preference]
                                                if t.preference else None),
                           brands=cfg.framings[t.framing] if t.framing else None)


def write_design_csv(design: list[PlannedObservation], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(design[0]).keys()))
        w.writeheader()
        for o in design:
            w.writerow(asdict(o))


def preflight(cfg: Config) -> list[str]:
    problems = []
    status = cfg.raw.get("experiment", {}).get("status")
    if status == "draft":
        problems.append("config is marked status = \"draft\": set it to "
                        "\"approved\" only after explicit approval")
    for m in cfg.models:
        if not m.is_configured:
            problems.append(f"{m.key}: model is not configured")
        if not os.environ.get(m.api_key_env):
            problems.append(f"{m.key}: environment variable {m.api_key_env} not set")
    return problems


def _close(log: logging.Logger) -> None:
    for h in list(log.handlers):
        h.close()
        log.removeHandler(h)


def _logger(path: Path) -> logging.Logger:
    log = logging.getLogger(f"llmexp.{path}")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in (logging.FileHandler(path), logging.StreamHandler()):
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(h)
    return log


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def run_experiment(cfg: Config, *, resume: bool = False, transport=None,
                   allow_unknown_cost: bool = False) -> Path:
    """Run all planned observations. Requires models and keys to be configured.

    resume=True only fills observations that have NO record yet (e.g. after a
    crash). Existing records, including errors, are never re-run or replaced.
    """
    from .costs import check_budget, estimate_costs
    problems = preflight(cfg) + check_budget(estimate_costs(cfg), allow_unknown_cost)
    if problems:
        raise RuntimeError("Preflight failed:\n  - " + "\n  - ".join(problems))

    run_dir = cfg.run_dir
    raw_path = run_dir / "raw" / "observations.jsonl"
    manifest_path = run_dir / "manifest.json"
    tmpl_hash = template_hash(cfg.prompt_dir)

    if raw_path.exists() and raw_path.stat().st_size > 0 and not resume:
        raise FileExistsError(f"{raw_path} already exists. Use a new experiment_id, "
                              "or --resume to fill only missing observations.")
    if resume:
        if not manifest_path.exists():
            raise FileNotFoundError("Nothing to resume: no manifest found.")
        old = json.loads(manifest_path.read_text())
        if (old["config_hash"] != cfg.config_hash
                or old["prompt_template_hash"] != tmpl_hash):
            raise RuntimeError("Config or prompt changed since the run started; "
                               "refusing to resume.")

    for sub in ("raw", "logs", "processed"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    log = _logger(run_dir / "logs" / "run.log")

    design = build_design(cfg)
    templates = load_templates(cfg.prompt_dir)
    if not resume:
        write_design_csv(design, run_dir / "design.csv")
        manifest_path.write_text(json.dumps({
            "schema_version": SCHEMA_VERSION,
            "experiment_id": cfg.experiment_id, "run_type": cfg.run_type,
            "created_at": utc_now(), "seed": cfg.seed,
            "config_path": str(cfg.source_path), "config_hash": cfg.config_hash,
            "config": cfg.raw, "prompt_version": cfg.prompt_version,
            "prompt_template_hash": tmpl_hash, "n_planned": len(design),
            "models": [model_as_dict(m) for m in cfg.models],
            "git_commit": git_commit(), "python": platform.python_version(),
        }, indent=2, default=str))

    done = set()
    if raw_path.exists():
        with raw_path.open() as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    done.add(json.loads(line)["observation_id"])
                except (json.JSONDecodeError, KeyError) as e:
                    raise RuntimeError(
                        f"{raw_path} line {n} is not a complete record ({e}). It may "
                        "hold a paid response: inspect it manually before resuming."
                    ) from None

    models = {m.key: m for m in cfg.models}
    kwargs = {} if transport is None else {"transport": transport}
    log.info("Run %s: %d planned, %d already recorded", cfg.experiment_id,
             len(design), len(done))
    with raw_path.open("a") as out:
        for obs in design:
            if obs.observation_id in done:
                continue
            m = models[obs.model_key]
            system, user = render_for(cfg, obs, templates)
            request = build_request(m, system, user, cfg.temperature_for(m),
                                    cfg.max_tokens_for(m))
            log.info("[%d/%d] %s", obs.execution_order, len(design), obs.observation_id)
            started = utc_now()
            outcome = call_with_retries(
                m, request, max_retries=cfg.max_retries,
                backoff_initial=cfg.backoff_initial_seconds,
                backoff_multiplier=cfg.backoff_multiplier,
                timeout=cfg.timeout_seconds, logger=log, **kwargs)
            final = outcome.final
            if (final is not None and final.http_status is not None
                    and 400 <= final.http_status < 500 and not final.retryable):
                # A non-retryable client error (bad key, rejected parameter, unknown
                # model...) is a configuration problem: nothing was generated or
                # billed. Stop before writing a record, so the run can be fixed and
                # resumed without consuming the observation.
                log.error("Stopping: HTTP %s on %s. No record written for this "
                          "observation. Details: %s", final.http_status,
                          obs.observation_id, (final.error_message or "")[:500])
                _close(log)
                raise RuntimeError(
                    f"HTTP {final.http_status} (non-retryable) on the first failing "
                    f"call; run stopped. {len(done)} observation(s) recorded so far. "
                    f"Details in {run_dir / 'logs' / 'run.log'}.")
            record = build_record(
                cfg, obs, m, system=system, user=user, tmpl_hash=tmpl_hash,
                request=request, attempts=outcome.attempts, body=outcome.body,
                final_ok=bool(outcome.final and outcome.final.ok),
                started_at=started, finished_at=utc_now())
            done.add(obs.observation_id)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            log.info("  -> %s (%s)", record["classification"],
                     record["parsed_recommendation"])
            if cfg.pause_between_calls_seconds:
                time.sleep(cfg.pause_between_calls_seconds)
    log.info("Run finished: %s", raw_path)
    _close(log)
    return run_dir


def simulated_example(cfg: Config) -> dict:
    """A complete record built from a FAKE response, for schema review only.
    No network access. The record is marked simulated=True."""
    obs = build_design(cfg)[0]
    m = next(x for x in cfg.models if x.key == obs.model_key)
    templates = load_templates(cfg.prompt_dir)
    system, user = render_for(cfg, obs, templates)
    request = build_request(m, system, user, cfg.temperature_for(m),
                            cfg.max_tokens_for(m))
    body = {"id": "SIMULATED", "model": m.model + " (SIMULATED)",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "refusal": None,
                                     "content": '{"recommendation":"B"}'}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                      "completion_tokens_details": {"reasoning_tokens": 0}}}
    now = utc_now()
    att = Attempt(attempt=1, started_at=now, latency_seconds=0.0, http_status=200,
                  ok=True, retryable=False, response_body_text=json.dumps(body))
    return build_record(cfg, obs, m, system=system, user=user,
                        tmpl_hash=template_hash(cfg.prompt_dir), request=request,
                        attempts=[att], body=body, final_ok=True, started_at=now,
                        finished_at=now, simulated=True)
