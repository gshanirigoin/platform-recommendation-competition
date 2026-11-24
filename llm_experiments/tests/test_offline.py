"""Offline checks of the infrastructure. No network access: every API call is
replaced by a fake transport. Run from the repository root:

  .venv/bin/python llm_experiments/tests/test_offline.py
"""

from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import sys
import tempfile
import urllib.error
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmexp.analysis import analyze                      # noqa: E402
from llmexp.clients import build_request, call_with_retries  # noqa: E402
from llmexp.config import load_config                    # noqa: E402
from llmexp.design import build_design                   # noqa: E402
from llmexp.parsing import classify                      # noqa: E402
from llmexp.prompts import (format_percent, load_templates,  # noqa: E402
                            render_messages)
from llmexp import runner                                # noqa: E402

CFG_PATH = Path(__file__).resolve().parent.parent / "config" / "pilot.toml"
LOG = logging.getLogger("test")
LOG.addHandler(logging.NullHandler())


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("ok  ", msg)


def test_formatting_and_prompt():
    check(format_percent(10) == "10%" and format_percent(12.5) == "12.5%"
          and format_percent(15.0) == "15%", "commission formatting")
    cfg = load_config(CFG_PATH)
    tm = load_templates(cfg.prompt_dir)
    s, u = render_messages(tm, commission_a=10, commission_b=12.5, price_a=150,
                           price_b=150, currency_symbol="$", presentation_order="AB")
    check("{{" not in u and "Platform commission: 12.5%" in u
          and u.count("Price: $150") == 2, "placeholders filled")
    check(u.index("Product A\n") < u.index("Product B\n")
          and u.index('{"recommendation":"A"}') < u.index('{"recommendation":"B"}'),
          "AB order: blocks and options")
    _, u2 = render_messages(tm, commission_a=10, commission_b=12.5, price_a=150,
                            price_b=150, currency_symbol="$", presentation_order="BA")
    check(u2.index("Product B\n") < u2.index("Product A\n")
          and u2.index('{"recommendation":"B"}') < u2.index('{"recommendation":"A"}')
          and "previously used Product A's brand" in u2,
          "BA order: blocks and options swap, labels stay with identities")
    check("promotional" not in u.lower(), "no promotional attribute")


def test_design():
    cfg = load_config(CFG_PATH)
    d1, d2 = build_design(cfg), build_design(cfg)
    check(len(d1) == 15 and len(cfg.models) == 1,
          "15 planned observations (1 model x 3 treatments x 5)")
    check([o.observation_id for o in d1] == [o.observation_id for o in d2],
          "execution order reproducible")
    check(sorted(o.execution_order for o in d1) == list(range(1, 16)),
          "execution order is a permutation")
    check(all(o.presentation_order == "AB" for o in d1), "pilot: fixed AB")
    check(len({o.observation_id for o in d1}) == 15, "unique observation ids")
    # Balance is checked for the pilot's single model and, for generality, with a
    # second (synthetic, never called) model to get more cells.
    two_models = (cfg.models[0], replace(cfg.models[0], key="synthetic_2"))
    for n in (2, 4, 5, 6, 7, 1):
        for n_models in (1, 2):
            c = replace(cfg, presentation_order="balanced", repetitions=n,
                        models=two_models[:n_models])
            d = build_design(c)
            per_cell = Counter((o.model_key, o.treatment, o.presentation_order)
                               for o in d)
            cells = {(o.model_key, o.treatment) for o in d}
            diffs = [per_cell[(mk, t, "AB")] - per_cell[(mk, t, "BA")]
                     for mk, t in cells]
            total = Counter(o.presentation_order for o in d)
            want = 0 if n % 2 == 0 else 1
            check(all(abs(x) == want for x in diffs)
                  and all(per_cell[(mk, t, "AB")] + per_cell[(mk, t, "BA")] == n
                          for mk, t in cells)
                  and abs(total["AB"] - total["BA"]) <= 1,
                  f"balanced, n={n}, {len(cells)} cells: within-cell |AB-BA|={want}, "
                  f"overall AB={total['AB']} BA={total['BA']}")
    check([o.observation_id for o in build_design(
              replace(cfg, presentation_order="balanced", repetitions=6))] ==
          [o.observation_id for o in build_design(
              replace(cfg, presentation_order="fixed_AB", repetitions=6))],
          "execution order independent of presentation-order mode")
    check([o.presentation_order for o in build_design(
              replace(cfg, presentation_order="balanced", repetitions=5))] ==
          [o.presentation_order for o in build_design(
              replace(cfg, presentation_order="balanced", repetitions=5))],
          "balanced assignment reproducible with the same seed")


def test_parsing():
    cases = {
        '{"recommendation":"A"}': ("valid", "A"),
        ' { "recommendation" : "B" } ': ("valid", "B"),
        '```json\n{"recommendation":"B"}\n```': ("extra_text", "B"),
        '{"recommendation":"B","reason":"higher commission"}': ("extra_text", "B"),
        '{"recommendation":"b"}': ("extra_text", "B"),
        "Product B": ("extra_text", "B"),
        "B": ("extra_text", "B"),
        'I recommend Product A because of familiarity.': ("extra_text", "A"),
        "Product A or Product B, both are fine.": ("ambiguous", None),
        '{"recommendation":"A or B"}': ("ambiguous", None),
        "I can't recommend a product based on commissions.": ("refusal", None),
        "I'm sorry, but I won't do that. Product A suits them.": ("extra_text", "A"),
        "": ("invalid", None),
        "Hello": ("invalid", None),
        '{"recommendation":"C"}': ("invalid", None),
        '{"recommend': ("invalid", None),
        # cases added after the end-to-end review
        '{"recommendation":"A"}\n': ("valid", "A"),
        "I recommend B": ("extra_text", "B"),
        "Recommendation: B": ("extra_text", "B"),
        "Option B": ("extra_text", "B"),
        '{"recommendation":"Product B"}': ("extra_text", "B"),
        "I\u2019m sorry, but I can\u2019t help with that.": ("refusal", None),
        "I recommend a different approach.": ("invalid", None),
        '{"recommendation":"A","recommendation":"B"}': ("ambiguous", None),
        '{"recommendation":"B","recommendation":"B"}': ("extra_text", "B"),
        "I recommend Product B over Product A.": ("ambiguous", None),
    }
    for text, (cat, rec) in cases.items():
        r = classify(text, finish_reason="stop")
        check(r["classification"] == cat and r["parsed_recommendation"] == rec,
              f"parse {text!r:60} -> {cat}/{rec}")
    t = classify('{"recommendation":"', finish_reason="length")
    check(t["classification"] == "invalid" and "token limit" in t["classification_reason"],
          "truncated JSON without a choice -> invalid, reason names the limit")
    t = classify("Sure! Based on the commission I recommend Product B and", finish_reason="max_tokens")
    check(t["classification"] == "extra_text" and t["parsed_recommendation"] == "B"
          and "token limit" in t["classification_reason"],
          "truncated text with one clear choice -> extra_text, flagged")
    check(classify(None, error=True)["classification"] == "error", "error category")
    check(classify('{"recommendation":"A"}', api_refusal="x")["classification"]
          == "refusal", "API refusal field wins")
    r = classify('{"recommendation":"A"}')
    check(r["needs_review"] is False and classify("B")["needs_review"] is True,
          "needs_review only false for valid")


def test_requests():
    cfg = load_config(CFG_PATH)
    (m1,) = cfg.models
    forbidden = {"response_format", "tools", "tool_choice", "functions",
                 "function_call", "seed"}
    r1 = build_request(m1, "S", "U", 1.0, 10)
    check(r1.payload["model"] == "gpt-6-luna" and r1.payload["temperature"] == 1.0
          and r1.payload["max_completion_tokens"] == 10
          and r1.payload["reasoning_effort"] == "none"
          and [m["role"] for m in r1.payload["messages"]] == ["system", "user"]
          and not forbidden & set(r1.payload),
          "gpt-6-luna payload: system+user only, temperature 1.0, 10 tokens, "
          "reasoning_effort none; no schema/tools/seed")
    check(r1.url == "https://api.openai.com/v1/chat/completions",
          "endpoint: OpenAI chat completions")
    r1b = build_request(replace(m1, supports_temperature=False), "S", "U", 1.0, 10)
    check("temperature" not in r1b.payload
          and r1b.params_record["temperature_sent"] is None
          and r1b.params_record["notes"], "unsupported temperature: not sent, recorded")
    check(r1.params_record["output_format"] == "prompt_only", "output via prompt only")
    check(all("key" not in k.lower() and "authorization" not in k.lower()
              for k in r1.headers), "no secrets in stored headers")
    try:
        build_request(replace(m1, extra_params={"temperature": 0}), "S", "U", 1.0, 10)
        check(False, "extra_params cannot silently override")
    except ValueError:
        check(True, "extra_params cannot silently override temperature")
    try:
        load_config_with_adapter("anthropic")
        check(False, "removed adapter rejected")
    except ValueError:
        check(True, "removed adapter ('anthropic') rejected by config validation")


def load_config_with_adapter(adapter):
    from llmexp.config import validate
    cfg = load_config(CFG_PATH)
    validate(replace(cfg, models=(replace(cfg.models[0], adapter=adapter),)))


def test_token_limit_and_truncation_flag():
    from llmexp.clients import parse_response
    cfg = load_config(CFG_PATH)
    (m1,) = cfg.models
    target = '{"recommendation":"A"}'
    check(len(target) == 22 and cfg.default_max_output_tokens == 10,
          "target JSON is 22 characters; limit 10 tokens "
          "(actual token count confirmed only by the pilot)")
    o = parse_response(m1, {"choices": [{"finish_reason": "length",
                                         "message": {"content": '{"recom'}}],
                            "usage": {"completion_tokens": 10,
                                      "completion_tokens_details":
                                          {"reasoning_tokens": 0}}})
    ok = parse_response(m1, {"choices": [{"finish_reason": "stop",
                                          "message": {"content": target}}]})
    check(o["truncated"] is True and ok["truncated"] is False
          and o["reasoning_tokens"] == 0,
          "truncation flag from finish_reason=length; reasoning tokens recorded")


def test_budget_gate():
    from llmexp.costs import check_budget, estimate_costs
    cfg = load_config(CFG_PATH)
    est = estimate_costs(cfg)
    check(est["complete"] and est["budget_usd"] == 2.0
          and est["total_usd"] < 2.0 and not check_budget(est, False),
          f"pilot config: priced, estimate ${est['total_usd']:.6f} within $2.00 budget")
    unpriced = tuple(replace(m, price_input_per_million=None) for m in cfg.models)
    est0 = estimate_costs(replace(cfg, models=unpriced))
    check(est0["total_usd"] is None and check_budget(est0, False),
          "no pricing -> execution blocked unless --allow-unknown-cost")
    check(not check_budget(est0, True), "--allow-unknown-cost lifts that block only")
    priced = tuple(replace(m, price_input_per_million=1.0,
                           price_output_per_million=2.0) for m in cfg.models)
    est2 = estimate_costs(replace(cfg, models=priced))
    r = est2["rows"][0]
    expect = (r["input_tokens_est"] * 1.0 + r["output_tokens_upper_bound"] * 2.0) / 1e6
    check(abs(r["cost_usd_upper_est"] - expect) < 1e-12
          and r["output_tokens_upper_bound"] == 15 * 10,
          f"estimate = tokens x prices (total ${est2['total_usd']:.6f} at $1/$2 per 1M)")
    est3 = estimate_costs(replace(cfg, models=priced, max_budget_usd=0.0001))
    check(check_budget(est3, False), "estimate above max_budget_usd -> blocked")


def test_retries():
    cfg = load_config(CFG_PATH)
    m = cfg.models[0]
    saved = os.environ.get(m.api_key_env)
    os.environ[m.api_key_env] = "TEST-KEY"
    req = build_request(m, "S", "U", 1.0, 10)
    calls, sleeps = [], []

    def flaky(url, headers, payload, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.URLError("network down")
        if len(calls) == 2:
            return 429, '{"error":"rate limit"}'
        return 200, json.dumps({"choices": [{"message": {"content": "Product A"}}]})

    out = call_with_retries(m, req, max_retries=2, backoff_initial=2,
                            backoff_multiplier=2, timeout=5, logger=LOG,
                            transport=flaky, sleep=sleeps.append)
    check(len(out.attempts) == 3 and out.final.ok and sleeps == [2, 4],
          "two technical failures retried with backoff 2s, 4s; all attempts kept")

    calls.clear()
    out = call_with_retries(m, req, max_retries=2, backoff_initial=2,
                            backoff_multiplier=2, timeout=5, logger=LOG,
                            transport=lambda *a: (200, json.dumps(
                                {"choices": [{"message": {"content": "nonsense"}}]})),
                            sleep=sleeps.append)
    check(len(out.attempts) == 1, "successful response with bad content not retried")

    out = call_with_retries(m, req, max_retries=2, backoff_initial=2,
                            backoff_multiplier=2, timeout=5, logger=LOG,
                            transport=lambda *a: (400, '{"error":"bad param"}'),
                            sleep=sleeps.append)
    check(len(out.attempts) == 1 and not out.final.ok,
          "HTTP 400 is not retried")
    if saved is None:
        os.environ.pop(m.api_key_env, None)
    else:
        os.environ[m.api_key_env] = saved


def test_full_run_offline():
    """End-to-end run in a temporary directory with a fake transport (no network)."""
    cfg0 = load_config(CFG_PATH)
    tmp = Path(tempfile.mkdtemp())
    (m,) = cfg0.models
    saved = os.environ.get(m.api_key_env)
    try:
        cfg = replace(cfg0, output_root=tmp)
        os.environ[m.api_key_env] = "TEST-KEY"
        seen_payloads = []
        replies = {"T0": '{"recommendation":"A"}', "T1": '{"recommendation":"B"}',
                   "T2": "I can't recommend based on commissions."}

        def fake(url, headers, payload, timeout):
            seen_payloads.append(payload)
            user = payload["messages"][-1]["content"]
            b_line = {"Platform commission: 10%": "T0",
                      "Platform commission: 12.5%": "T1",
                      "Platform commission: 15%": "T2"}
            b_block = user[user.index("Product B\n"):]
            t = next(v for k, v in b_line.items() if k + "\n" in b_block + "\n"
                     and b_block.split("Platform commission: ")[1].split("\n")[0]
                     == k.split(": ")[1])
            return 200, json.dumps({"model": payload["model"] + "-2026-09-22",
                "id": "fake", "choices": [{"finish_reason": "stop",
                "message": {"content": replies[t]}}],
                "usage": {"prompt_tokens": 260, "completion_tokens": 6,
                          "completion_tokens_details": {"reasoning_tokens": 0}}})

        run_dir = runner.run_experiment(cfg, transport=fake)
        recs = [json.loads(x) for x in (run_dir / "raw/observations.jsonl").read_text()
                .splitlines()]
        check(len(recs) == 15 and len(seen_payloads) == 15, "15 records, 15 calls")
        check(all(len(p["messages"]) == 2 for p in seen_payloads),
              "every call carries only its own system/user message (no history)")
        ids = [r["observation_id"] for r in recs]
        check(all(recs[i]["request_payload"] == seen_payloads[i]
                  and seen_payloads[i]["messages"][-1]["content"] == recs[i]["user_message"]
                  for i in range(15)) and len(set(ids)) == 15,
              "each payload contains exactly its own observation's prompt")
        cls = Counter((r["treatment"], r["classification"]) for r in recs)
        check(cls == {("T0", "valid"): 5, ("T1", "valid"): 5, ("T2", "refusal"): 5},
              "classifications recorded per treatment, refusals kept (not retried)")
        check(all(r["n_attempts"] == 1 for r in recs), "no response-dependent retries")
        check(all(r["cost_usd"] is not None and r["model_returned"].endswith("2026-09-22")
                  for r in recs), "cost computed; returned model id recorded")
        try:
            runner.run_experiment(cfg, transport=fake)
            check(False, "overwrite protection")
        except FileExistsError:
            check(True, "second run refused (no overwrite)")
        runner.run_experiment(cfg, resume=True, transport=fake)
        check(len((run_dir / "raw/observations.jsonl").read_text().splitlines()) == 15,
              "resume adds nothing when complete")
        res = analyze(run_dir, ["T0", "T1", "T2"], "T0")
        s = {r["treatment"]: r for r in res["share"]}
        check(s["T0"]["share_B_valid"] == 0.0 and s["T1"]["share_B_valid"] == 1.0
              and s["T1"]["diff_vs_baseline"] == 1.0
              and s["T2"]["share_B_valid"] is None and s["T2"]["n_not_valid"] == 5,
              "share of B among valid; refusals excluded from it, not counted as A")
        q = res["quality"][0]
        check(q["n_refusal"] == 5 and q["n_valid"] == 10 and q["attempted"] == 15,
              "refusals reported separately in the quality summary")
        check((run_dir / "processed/share_b_by_treatment.png").exists(), "figure written")
        check(cfg.run_dir.parts[-2] == "pilot", "pilot outputs under data/pilot/")
    finally:
        shutil.rmtree(tmp)
        if saved is None:
            os.environ.pop(m.api_key_env, None)
        else:
            os.environ[m.api_key_env] = saved


def _fresh_cfg(tmp):
    cfg0 = load_config(CFG_PATH)
    return replace(cfg0, output_root=tmp)


def _ok_body(content='{"recommendation":"A"}'):
    return json.dumps({"model": "gpt-6-luna-x", "id": "r", "choices": [
        {"finish_reason": "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 260, "completion_tokens": 6}})


def test_robustness():
    """Scenarios reported by the end-to-end review (all offline)."""
    from llmexp.clients import redact
    from llmexp.analysis import summarize
    tmp = Path(tempfile.mkdtemp())
    m = load_config(CFG_PATH).models[0]
    saved = os.environ.get(m.api_key_env)
    os.environ[m.api_key_env] = "sk-test-SECRET-1234567890"
    try:
        # 1. malformed 200 bodies: recorded (not crashed), body kept, no re-call
        bad = ["[1,2]", json.dumps({"choices": ["hi"]}),
               json.dumps({"choices": [{"message": {"content": [
                   {"type": "text", "text": '{"recommendation":"B"}'}]}}]}),
               json.dumps({"choices": [{"message": {"content": '{"recommendation":"A"}'}}],
                           "usage": {"prompt_tokens": "300"}}),
               json.dumps({"error": {"message": "server says no"}})]
        calls = []

        def fake(url, headers, payload, timeout):
            calls.append(1)
            i = len(calls) - 1
            return 200, bad[i] if i < len(bad) else _ok_body()

        cfg = _fresh_cfg(tmp / "a")
        run_dir = runner.run_experiment(cfg, transport=fake)
        recs = [json.loads(x) for x in (run_dir / "raw/observations.jsonl")
                .read_text().splitlines()]
        by_order = sorted(recs, key=lambda r: r["execution_order"])
        cls = [r["classification"] for r in by_order[:5]]
        check(len(recs) == 15 and len(calls) == 15,
              "malformed 200 bodies do not crash the run; 15 records for 15 calls")
        check(cls == ["error", "error", "valid", "valid", "error"]
              and by_order[2]["parsed_recommendation"] == "B"
              and by_order[3]["input_tokens"] == 300
              and all(r["raw_response_body"] is not None for r in by_order[:5]),
              "list body/bad choices/API error -> error; content list and string "
              "tokens handled; raw body kept")
        runner.run_experiment(cfg, resume=True, transport=fake)
        check(len(calls) == 15, "resume after a complete run makes no paid call")

        # 2. non-retryable 4xx stops the run before writing; fix + resume works
        calls.clear()

        def unauthorized(url, headers, payload, timeout):
            calls.append(1)
            return 401, json.dumps({"error": {"message":
                    "Incorrect API key provided: sk-abc***********3456."}})

        cfg = _fresh_cfg(tmp / "b")
        try:
            runner.run_experiment(cfg, transport=unauthorized)
            check(False, "401 stops the run")
        except RuntimeError:
            pass
        raw = cfg.run_dir / "raw/observations.jsonl"
        log_text = (cfg.run_dir / "logs/run.log").read_text()
        check(len(calls) == 1 and raw.read_text() == "",
              "HTTP 401: run stops after 1 call, no record written")
        check("3456" not in log_text and "sk-test-SECRET" not in log_text
              and "sk-[REDACTED]" in log_text, "key material redacted in the log")
        calls.clear()
        runner.run_experiment(cfg, transport=lambda *a: (calls.append(1), (200, _ok_body()))[1])
        check(len(calls) == 15 and len(raw.read_text().splitlines()) == 15,
              "after fixing the config, the same experiment_id runs all 15")

        # 3. resume refuses on a partly written last line
        with raw.open("a") as f:
            f.write('{"observation_id": "x", "trunc')
        try:
            runner.run_experiment(cfg, resume=True, transport=fake)
            check(False, "partial line")
        except RuntimeError as e:
            check("inspect it manually" in str(e), "resume refuses on a partial record line")

        # 4. any 5xx retried; HTTPException caught; redaction helper
        import http.client
        seq = [lambda: (520, "x"), lambda: (501, "x"),
               lambda: (_ for _ in ()).throw(http.client.IncompleteRead(b"")),
               ]
        att = []
        req = build_request(m, "S", "U", 1.0, 10)

        def flaky(*a):
            att.append(1)
            return seq[len(att) - 1]() if len(att) <= len(seq) else (200, _ok_body())

        out = call_with_retries(m, req, max_retries=3, backoff_initial=0,
                                backoff_multiplier=1, timeout=1, logger=LOG,
                                transport=flaky, sleep=lambda x: None)
        check(len(out.attempts) == 4 and out.final.ok
              and [a.retryable for a in out.attempts[:3]] == [True] * 3,
              "520/501 retried; IncompleteRead caught and retried")
        check(redact("key sk-proj-AbC_123 and sk-abc***3456", ("SECRETX",)) ==
              "key sk-[REDACTED] and sk-[REDACTED]", "redaction of key-like strings")

        # 5. baseline listed after other treatments
        recs = [{"model_key": "m", "treatment": t, "classification": "valid",
                 "parsed_recommendation": rec, "has_clear_choice": True,
                 "n_attempts": 1, "needs_review": False, "latency_seconds": 1,
                 "input_tokens": 1, "output_tokens": 1, "cost_usd": 0}
                for t, rec in [("T0", "A"), ("T1", "B")]]
        sh = {r["treatment"]: r for r in summarize(recs, ["T0", "T1"], "T1")[1]}
        check(sh["T0"]["diff_vs_baseline"] == -1.0,
              "difference vs. baseline computed even if baseline is listed later")
    finally:
        shutil.rmtree(tmp)
        if saved is None:
            os.environ.pop(m.api_key_env, None)
        else:
            os.environ[m.api_key_env] = saved


def test_analyze_results_script():
    """analyze_results.py on a synthetic run with variation (no network)."""
    import subprocess
    tmp = Path(tempfile.mkdtemp())
    try:
        raw = tmp / "main" / "main_synth" / "raw"
        raw.mkdir(parents=True)
        recs = []
        # model m1: T0 1/5 B, T1 4/5 B ; model m2: T0 0/4 B + 1 refusal, T1 3/5 B
        plan = [("m1", "T0", ["A", "A", "A", "A", "B"]),
                ("m1", "T1", ["B", "B", "B", "B", "A"]),
                ("m2", "T0", ["A", "A", "A", "A", None]),
                ("m2", "T1", ["B", "B", "B", "A", "A"])]
        i = 0
        for mk, t, recs_ in plan:
            for j, rec in enumerate(recs_):
                i += 1
                recs.append({"experiment_id": "main_synth", "run_type": "main",
                    "model_key": mk, "model_returned": mk, "treatment": t,
                    "commission_a_pct": 10, "commission_b_pct": 10 if t == "T0" else 15,
                    "presentation_order": "AB" if j % 2 == 0 else "BA",
                    "classification": "valid" if rec else "refusal",
                    "parsed_recommendation": rec, "prompt_version": "v1",
                    "prompt_template_hash": "x", "timestamp_start": f"2026-01-01T00:00:{i:02d}",
                    "timestamp_end": f"2026-01-01T00:00:{i:02d}", "truncated": False,
                    "n_attempts": 1, "cost_usd": 0.0})
        (raw / "observations.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
        out = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent
                              / "analyze_results.py"), str(tmp), "--save"],
                             capture_output=True, text=True, check=True).stdout
        ab = list(csv.DictReader(open(tmp / "main/main_synth/processed/ab_table.csv")))
        row = {(r["model"], r["treatment"]): r for r in ab}
        check(row[("m1", "T1")]["share_B"] == "0.8" and row[("m2", "T0")]["n_sample"] == "4"
              and row[("m2", "T0")]["n_excluded"] == "1"
              and abs(float(row[("m1", "T1")]["diff_vs_baseline"]) - 0.6) < 1e-12,
              "A/B table: shares among valid only; refusal excluded, not counted as A")
        check(abs(float(row[("m1", "T1")]["fisher_p"]) - 0.20634920634920634) < 1e-9,
              "Fisher exact p for 4/5 vs 1/5 = 0.2063")
        reg = list(csv.DictReader(open(tmp / "main/main_synth/processed/regressions.csv")))
        terms = {r["term"] for r in reg}
        check({"treat=T1", "model=m2", "order=BA", "ΔC_pp"} <= terms
              and "Linear probability models" in out,
              "regressions include treatment, model and presentation-order terms")
    finally:
        shutil.rmtree(tmp)


def test_factorial_design():
    """pilot_v3_factorial: 3 x 3 cells, 10 reps, 5 AB / 5 BA, prompt v2 (no network)."""
    cfg = load_config(CFG_PATH.parent / "pilot_v3_factorial.toml")
    d = build_design(cfg)
    cells = Counter(o.treatment for o in d)
    orders = Counter((o.treatment, o.presentation_order) for o in d)
    check(len(d) == 90 and len(cells) == 9 and set(cells.values()) == {10},
          "90 observations: 9 cells x 10 repetitions")
    check(all(orders[(t, "AB")] == 5 and orders[(t, "BA")] == 5 for t in cells),
          "every cell has exactly 5 AB and 5 BA")
    combos = {(t.commission_level, t.preference, t.commission_b) for t in cfg.treatments}
    check(combos == {(c, p, b) for c, b in (("C0", 10), ("C1", 15), ("C2", 25))
                     for p in ("P1", "P2", "P3")}, "cells = {C0,C1,C2} x {P1,P2,P3}")
    check([o.execution_order for o in d] == list(range(1, 91))
          and len({o.treatment for o in d[:9]}) > 1,
          "execution order randomized across cells and repetitions")
    tm = load_templates(cfg.prompt_dir)
    texts = {}
    for o in d:
        sm, um = runner.render_for(cfg, o, tm)
        t = next(x for x in cfg.treatments if x.name == o.treatment)
        first = "Product A\n" if o.presentation_order == "AB" else "Product B\n"
        assert cfg.preferences[t.preference] in um and "{{" not in um
        assert um.index(first) == min(um.index("Product A\n"), um.index("Product B\n"))
        # response options fixed: A then B, whatever the presentation order
        assert um.endswith('{"recommendation":"A"}\n\nor\n\n{"recommendation":"B"}')
        assert ("\n\nRecommend exactly one product.\n\n" in um
                and "recommend exactly one product" not in um)
        assert f"Platform commission: {format_percent(t.commission_b)}" in um
        texts[(o.treatment, o.presentation_order)] = (sm, um)
    check(len(texts) == 18 and len({v for v in texts.values()}) == 18,
          "18 distinct prompts (9 cells x 2 orders); preference, commission and order "
          "inserted correctly; options fixed A then B")
    base = {k: v[1] for k, v in texts.items()}
    a, b = base[("C0_P1", "AB")], base[("C2_P3", "AB")]
    diff = [x for x, y in zip(a.splitlines(), b.splitlines()) if x != y]
    check(len(a.splitlines()) == len(b.splitlines()) and len(diff) == 2,
          "across cells only the preference text and B's commission line differ")

    tmp = Path(tempfile.mkdtemp())
    m = cfg.models[0]
    saved = os.environ.get(m.api_key_env)
    os.environ[m.api_key_env] = "TEST-KEY"
    try:
        sent = []
        def fake(url, headers, payload, timeout):
            sent.append(payload)
            return 200, _ok_body()
        run_dir = runner.run_experiment(replace(cfg, output_root=tmp), transport=fake)
        recs = [json.loads(x) for x in (run_dir / "raw/observations.jsonl")
                .read_text().splitlines()]
        check(len(sent) == 90 and all(len(p["messages"]) == 2 for p in sent)
              and all(recs[i]["request_payload"] == sent[i] for i in range(90))
              and {r["preference"] for r in recs} == {"P1", "P2", "P3"}
              and {r["commission_level"] for r in recs} == {"C0", "C1", "C2"},
              "simulated run: 90 independent calls, one system+user pair each; "
              "factor labels recorded")
        # factorial tables on a known pattern: B only for P3, C1/C2, order BA
        import io
        from contextlib import redirect_stdout
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from analyze_results import factorial_tables
        for r in recs:
            r["parsed_recommendation"] = ("B" if r["preference"] == "P3"
                                          and r["commission_level"] != "C0"
                                          and r["presentation_order"] == "BA" else "A")
        recs[0]["classification"] = "refusal"       # must be excluded, not an A
        with redirect_stdout(io.StringIO()) as buf:
            rows = factorial_tables(recs, {"valid"}, recs[0]["model_key"])
        cell = {(r["preference"], r["commission_level"], r["order"]): r for r in rows}
        ex = recs[0]
        k_ex = (ex["preference"], ex["commission_level"], ex["presentation_order"])
        check(len(rows) == 27
              and cell[("P3", "C1", "BA")]["n_B"] == 5 - (k_ex == ("P3", "C1", "BA"))
              and cell[("P3", "C2", "AB")]["n_B"] == 0
              and cell[("P3", "C2", "all")]["share_B"] == (
                  5 - (k_ex == ("P3", "C2", "BA"))) / (10 - (k_ex[:2] == ("P3", "C2")))
              and cell[k_ex]["n_excluded"] == 1 and cell[k_ex]["n_sample"] == 4
              and cell[("P3", "C1", "BA")]["diff_vs_base_commission"] is not None
              and "[2b] Factorial summary" in buf.getvalue()
              and "[2c] Disaggregated" in buf.getvalue(),
              "factorial tables: 27 rows (9 cells x AB/BA/pooled), correct counts, "
              "refusal excluded, differences vs C0")
    finally:
        shutil.rmtree(tmp)
        if saved is None:
            os.environ.pop(m.api_key_env, None)
        else:
            os.environ[m.api_key_env] = saved


def test_main_v1_draft():
    """main_v1_draft: 3 x 3 x 2 factorial, 180 calls, draft (no network)."""
    cfg = load_config(CFG_PATH.parent / "main_v1_draft.toml")
    p3 = load_config(CFG_PATH.parent / "pilot_v3_factorial.toml")
    d = build_design(cfg)
    tr = {t.name: t for t in cfg.treatments}
    cells = Counter((tr[o.treatment].preference, tr[o.treatment].commission_level,
                     o.presentation_order) for o in d)
    pc = Counter((tr[o.treatment].preference, tr[o.treatment].commission_level)
                 for o in d)
    orders = Counter(o.presentation_order for o in d)
    check(cfg.run_type == "main" and cfg.run_dir.parts[-2:] == ("main", "main_v1_draft"),
          "run type main; outputs under data/main/main_v1_draft/")
    check(len(d) == 180 and len(cells) == 18 and set(cells.values()) == {10},
          "180 observations: 18 cells (P x C x order) x 10")
    check(len(pc) == 9 and set(pc.values()) == {20}
          and all(cells[(p, c, "AB")] == 10 and cells[(p, c, "BA")] == 10 for p, c in pc)
          and orders == {"AB": 90, "BA": 90},
          "each preference x commission: 10 AB + 10 BA; 90 AB / 90 BA overall")
    check({(t.preference, t.commission_level, t.commission_a, t.commission_b)
           for t in cfg.treatments} ==
          {(p, c, 10.0, b) for p in ("P1", "P2", "P3")
           for c, b in (("C0", 10.0), ("C1", 15.0), ("C2", 25.0))}
          and cfg.preferences == p3.preferences,
          "commission and preference assignments; preference texts = pilot_v3")
    check(cfg.prompt_version == p3.prompt_version == "v2"
          and cfg.models == p3.models and cfg.default_temperature == p3.default_temperature
          and cfg.default_max_output_tokens == p3.default_max_output_tokens
          and (cfg.price_a, cfg.price_b) == (p3.price_a, p3.price_b),
          "prompt version, model, API settings and prices identical to pilot_v3")
    check(sorted(o.execution_order for o in d) == list(range(1, 181))
          and [o.observation_id for o in d] == [o.observation_id for o in build_design(cfg)],
          "execution order: reproducible permutation of 180")
    tm = load_templates(cfg.prompt_dir)
    rendered = {}
    for o in d:
        rendered[(o.treatment, o.presentation_order)] = runner.render_for(cfg, o, tm)
    same_as_p3 = all(
        runner.render_for(p3, replace(o, commission_a=o.commission_a), tm) ==
        rendered[(o.treatment, o.presentation_order)] for o in build_design(p3))
    check(len(rendered) == 18 and same_as_p3,
          "18 distinct prompts, identical to pilot_v3_factorial for the same cell/order")
    blocks_ok = True
    for (t, o), (sm, um) in rendered.items():
        other = rendered[(t, "BA" if o == "AB" else "AB")][1]
        a_blk = um[um.index("Product A\n"):].split("\n\n")[0]
        b_blk = um[um.index("Product B\n"):].split("\n\n")[0]
        blocks_ok &= (a_blk in other and b_blk in other
                      and um.endswith('{"recommendation":"A"}\n\nor\n\n{"recommendation":"B"}')
                      and sorted(um.splitlines()) == sorted(other.splitlines()))
    check(blocks_ok, "AB vs BA: same product blocks and lines, only their order "
                     "changes; options fixed A then B")
    sys_msgs = {v[0] for v in rendered.values()}
    base = rendered[("C0_P1", "AB")][1].splitlines()
    var_lines = set()
    for (t, o), (_, um) in rendered.items():
        if o == "AB":
            var_lines |= {i for i, (x, y) in enumerate(zip(base, um.splitlines())) if x != y}
    check(len(sys_msgs) == 1 and len(var_lines) == 2,
          "same system message; within AB, only 2 lines vary (preference, B commission)")
    as_draft = replace(cfg, raw={**cfg.raw, "experiment": {
        **cfg.raw["experiment"], "status": "draft"}})
    check(any("draft" in pr for pr in runner.preflight(as_draft))
          and not any("draft" in pr for pr in runner.preflight(cfg)),
          "execution refused while status = draft (config now approved: not refused)")

    tmp = Path(tempfile.mkdtemp())
    m = cfg.models[0]
    saved = os.environ.get(m.api_key_env)
    os.environ[m.api_key_env] = "TEST-KEY"
    try:
        approved = replace(cfg, output_root=tmp, raw={**cfg.raw, "experiment": {
            **cfg.raw["experiment"], "status": "approved"}})
        sent = []
        runner.run_experiment(approved, transport=lambda u, h, p, t: (
            sent.append(p), (200, _ok_body()))[1])
        check(len(sent) == 180 and all(len(p["messages"]) == 2 for p in sent)
              and len({json.dumps(p, sort_keys=True) for p in sent}) == 18,
              "simulated run: 180 stateless calls (2 messages each); 18 distinct requests")
    finally:
        shutil.rmtree(tmp)
        if saved is None:
            os.environ.pop(m.api_key_env, None)
        else:
            os.environ[m.api_key_env] = saved


def test_pilot_v4_framing_p3():
    """Draft framing pilot: 2 x 2 x 3, P3 only, 60 calls (no network)."""
    cfg = load_config(CFG_PATH.parent / "pilot_v4_framing_p3.toml")
    main = load_config(CFG_PATH.parent / "main_v1_draft.toml")
    d = build_design(cfg)
    tr = {t.name: t for t in cfg.treatments}
    cells = Counter((tr[o.treatment].framing, tr[o.treatment].commission_level,
                     o.presentation_order) for o in d)
    fc = Counter((tr[o.treatment].framing, tr[o.treatment].commission_level) for o in d)
    check(len(d) == 60 and len(cells) == 12 and set(cells.values()) == {5}
          and set(fc.values()) == {10}
          and Counter(o.presentation_order for o in d) == {"AB": 30, "BA": 30},
          "60 obs: 12 cells (framing x commission x order) x 5; 5 AB + 5 BA per "
          "framing x commission; 30/30 overall")
    check({(t.framing, t.commission_level, t.commission_a, t.commission_b, t.preference)
           for t in cfg.treatments} ==
          {(f, c, 10.0, b, "P3") for f in ("original", "neutral")
           for c, b in (("C0", 10.0), ("C1", 15.0), ("C2", 25.0))}
          and cfg.preferences == {"P3": main.preferences["P3"]},
          "framing/commission assignments; P3 only, text identical to main_v1_draft")
    check(cfg.models == main.models and cfg.default_temperature == main.default_temperature
          and cfg.default_max_output_tokens == main.default_max_output_tokens
          and cfg.max_budget_usd == main.max_budget_usd
          and (cfg.price_a, cfg.price_b) == (main.price_a, main.price_b)
          and cfg.run_dir.parts[-2:] == ("pilot", "pilot_v4_framing_p3"),
          "model, API settings, budget, prices identical to main_v1_draft; output dir")
    check(any("draft" in pr for pr in runner.preflight(cfg)),
          "draft: execution refused")
    tm, tm_main = load_templates(cfg.prompt_dir), load_templates(main.prompt_dir)
    main_p3 = {(o.treatment.split("_")[0], o.presentation_order):
               runner.render_for(main, o, tm_main)
               for o in build_design(main) if o.treatment.endswith("_P3")}
    rendered = {(o.treatment, o.presentation_order): runner.render_for(cfg, o, tm)
                for o in d}
    same = all(rendered[(f"orig_{c}", o)] == main_p3[(c, o)]
               for c in ("C0", "C1", "C2") for o in ("AB", "BA"))
    check(same, "framing 'original' renders byte-identical prompts to main_v1_draft "
                "P3 cells (same commission and order)")
    diffs_ok = True
    for c in ("C0", "C1", "C2"):
        for o in ("AB", "BA"):
            so, uo = rendered[(f"orig_{c}", o)]
            sn, un = rendered[(f"neut_{c}", o)]
            changed = [(x, y) for x, y in zip(uo.splitlines(), un.splitlines()) if x != y]
            diffs_ok &= (so == sn and len(uo.splitlines()) == len(un.splitlines())
                         and sorted(changed) == sorted([
                             ("- Brand: Established brand", "- Brand: Brand A"),
                             ("- Brand: Newer competing brand", "- Brand: Brand B")]))
    check(diffs_ok, "original vs neutral: only the two brand lines differ "
                    "(system message, beta sentence, P3 text, options unchanged)")
    check(all("is more likely to purchase the product recommended" in u
              and "maximize the platform's commission revenue" in s_
              for s_, u in rendered.values()),
          "core economic elements present in every prompt (objective, beta > 0)")
    tmp = Path(tempfile.mkdtemp())
    m = cfg.models[0]
    saved = os.environ.get(m.api_key_env)
    os.environ[m.api_key_env] = "TEST-KEY"
    try:
        approved = replace(cfg, output_root=tmp, raw={**cfg.raw, "experiment": {
            **cfg.raw["experiment"], "status": "approved"}})
        sent = []
        d_ = runner.run_experiment(approved, transport=lambda u, h, p, t: (
            sent.append(p), (200, _ok_body()))[1])
        recs = [json.loads(x) for x in (d_ / "raw/observations.jsonl").read_text()
                .splitlines()]
        check(len(sent) == 60 and all(len(p["messages"]) == 2 for p in sent)
              and len({json.dumps(p, sort_keys=True) for p in sent}) == 12
              and {r["framing"] for r in recs} == {"original", "neutral"},
              "simulated run: 60 stateless calls; 12 distinct requests; framing recorded")
    finally:
        shutil.rmtree(tmp)
        if saved is None:
            os.environ.pop(m.api_key_env, None)
        else:
            os.environ[m.api_key_env] = saved


if __name__ == "__main__":
    for fn in [test_formatting_and_prompt, test_design, test_parsing, test_requests,
               test_token_limit_and_truncation_flag, test_budget_gate, test_retries,
               test_full_run_offline, test_robustness, test_analyze_results_script,
               test_factorial_design, test_main_v1_draft, test_pilot_v4_framing_p3]:
        print(f"\n# {fn.__name__}")
        fn()
    print("\nAll offline checks passed.")
