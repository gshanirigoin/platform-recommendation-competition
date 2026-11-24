"""OpenAI-compatible chat-completions client, standard library only (urllib).

The only adapter is "openai_compatible" (the pilot uses OpenAI). New adapters can
be added by extending build_request / parse_response / _auth_headers.
The client does two things:
  build_request(...)  -> Request (url, headers, payload, parameter record)
  parse_response(...) -> dict with text, refusal, returned model, tokens, ...
`send` performs one HTTP call. `call_with_retries` retries technical failures only
(network errors, timeouts, HTTP 408/409/429 and any 5xx) and returns every
attempt.
A successful HTTP response is never retried, whatever its content.

Every call is independent in terms of context: the payload contains only the
system and user message of that observation. No history, threads, sessions, or
previous responses are sent.

Output format is requested through the prompt only.
No JSON schema, response_format, tools, or forced choice is used; responses are
classified by our own code (parsing.py).
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .config import ModelConfig

RETRYABLE_HTTP = {408, 409, 429}          # plus every status >= 500
KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9*_\-.…]+")


def redact(text: str | None, secrets: tuple = ()) -> str | None:
    """Remove the configured key(s) and anything that looks like an API key
    (e.g. the masked key OpenAI echoes in a 401 error)."""
    if text is None:
        return None
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return KEY_PATTERN.sub("sk-[REDACTED]", text)


def is_retryable_status(status: int) -> bool:
    return status in RETRYABLE_HTTP or status >= 500


@dataclass
class Request:
    url: str
    headers: dict            # without secrets
    payload: dict
    params_record: dict      # what was configured vs. actually sent
    api_key_env: str


@dataclass
class Attempt:
    attempt: int
    started_at: str
    latency_seconds: float
    http_status: int | None
    ok: bool
    retryable: bool
    error_type: str | None = None
    error_message: str | None = None
    response_body_text: str | None = None
    backoff_before_next_seconds: float | None = None


@dataclass
class CallOutcome:
    attempts: list[Attempt] = field(default_factory=list)
    final: Attempt | None = None
    body: dict | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# ---------------------------------------------------------------------------
# Request construction
# ---------------------------------------------------------------------------
def build_request(m: ModelConfig, system: str, user: str, temperature: float,
                  max_tokens: int) -> Request:
    notes = []
    params = {"temperature_configured": temperature,
              "temperature_supported": m.supports_temperature,
              "temperature_sent": temperature if m.supports_temperature else None,
              "max_output_tokens": max_tokens,
              "output_format": "prompt_only",
              "extra_params": m.extra_params}
    if not m.supports_temperature:
        notes.append("temperature not sent: model configured as not supporting it")

    if m.adapter == "openai_compatible":
        payload = {"model": m.model,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}],
                   m.max_tokens_param: max_tokens}
        params["max_tokens_param"] = m.max_tokens_param
        if m.supports_temperature:
            payload["temperature"] = temperature
        url = m.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
    else:
        raise ValueError(f"Unknown adapter {m.adapter}")

    overlap = set(m.extra_params) & set(payload)
    if overlap:
        raise ValueError(f"{m.key}: extra_params would overwrite {sorted(overlap)}")
    payload.update(m.extra_params)
    params["notes"] = notes
    return Request(url, headers, payload, params, m.api_key_env)


def _auth_headers(m: ModelConfig) -> dict:
    key = os.environ.get(m.api_key_env)
    if not key:
        raise RuntimeError(f"Environment variable {m.api_key_env} is not set")
    return {"Authorization": f"Bearer {key}"}


# ---------------------------------------------------------------------------
# Response parsing (provider format -> common fields)
# ---------------------------------------------------------------------------
def _int_or_none(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, str) and x.strip().isdigit():
        return int(x.strip())
    return None


def _content_to_text(content):
    """Message content is normally a string; tolerate a list of parts."""
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
            else:
                parts.append(json.dumps(p, separators=(",", ":")))
        return "".join(parts)
    return json.dumps(content)


def parse_response(m: ModelConfig, body) -> dict:
    """Extract common fields. Never raises on unexpected structures: problems are
    reported in `structure_error`, which makes the observation an `error`."""
    out = {"text": None, "api_refusal": None, "returned_model": None,
           "finish_reason": None, "truncated": None,
           "input_tokens": None, "output_tokens": None, "reasoning_tokens": None,
           "response_id": None, "structure_error": None}
    if not isinstance(body, dict):
        out["structure_error"] = f"response body is {type(body).__name__}, not an object"
        return out
    out["returned_model"] = body.get("model") if isinstance(body.get("model"), str) else None
    out["response_id"] = body.get("id") if isinstance(body.get("id"), str) else None
    if m.adapter == "openai_compatible":
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            err = body.get("error")
            out["structure_error"] = ("API error object in a 200 response: "
                                      + json.dumps(err)[:500] if err is not None
                                      else "no usable 'choices' in response")
        else:
            msg = choices[0].get("message")
            msg = msg if isinstance(msg, dict) else {}
            out["text"] = _content_to_text(msg.get("content"))
            refusal = msg.get("refusal")
            out["api_refusal"] = refusal if refusal else None
            fr = choices[0].get("finish_reason")
            out["finish_reason"] = fr if isinstance(fr, str) else None
            out["truncated"] = fr == "length"
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        out["input_tokens"] = _int_or_none(usage.get("prompt_tokens"))
        out["output_tokens"] = _int_or_none(usage.get("completion_tokens"))
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            out["reasoning_tokens"] = _int_or_none(details.get("reasoning_tokens"))
    return out


# ---------------------------------------------------------------------------
# Sending, with transparent retries for technical failures only
# ---------------------------------------------------------------------------
def http_post(url: str, headers: dict, payload: dict, timeout: float):
    """Default transport. Returns (status, body_text). Raises on network errors."""
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def call_with_retries(m: ModelConfig, request: Request, *, max_retries: int,
                      backoff_initial: float, backoff_multiplier: float,
                      timeout: float, logger, transport=http_post,
                      sleep=time.sleep) -> CallOutcome:
    outcome = CallOutcome()
    headers = {**request.headers, **_auth_headers(m)}
    secrets = (os.environ.get(m.api_key_env),)
    for k in range(max_retries + 1):
        started = utc_now()
        t0 = time.perf_counter()
        status, text, err_type, err_msg = None, None, None, None
        try:
            status, text = transport(request.url, headers, request.payload, timeout)
        except (urllib.error.URLError, socket.timeout, TimeoutError,
                ConnectionError, OSError, http.client.HTTPException) as e:
            err_type, err_msg = type(e).__name__, str(e)
        latency = time.perf_counter() - t0

        ok = status is not None and 200 <= status < 300
        retryable = (not ok) and (status is None or is_retryable_status(status))
        if status is not None and not ok:
            err_type, err_msg = f"HTTP {status}", (text or "")[:2000]
        # Stored copies never contain key material (OpenAI echoes a masked key
        # in 401 errors). The unredacted body is only used for JSON parsing.
        raw_text = text
        att = Attempt(attempt=k + 1, started_at=started,
                      latency_seconds=round(latency, 4), http_status=status, ok=ok,
                      retryable=retryable, error_type=err_type,
                      error_message=redact(err_msg, secrets),
                      response_body_text=redact(text, secrets))
        outcome.attempts.append(att)

        if ok:
            try:
                outcome.body = json.loads(raw_text)
            except json.JSONDecodeError as e:
                att.ok = False
                att.error_type, att.error_message = "InvalidJSONBody", str(e)
            outcome.final = att
            logger.info("attempt %d ok (%.2fs)", k + 1, latency)
            return outcome

        if retryable and k < max_retries:
            wait = backoff_initial * backoff_multiplier ** k
            att.backoff_before_next_seconds = wait
            logger.warning("attempt %d failed (%s: %s); retry %d/%d in %.1fs",
                           k + 1, err_type, (err_msg or "")[:200], k + 1,
                           max_retries, wait)
            sleep(wait)
            continue
        logger.error("attempt %d failed (%s); no further retries", k + 1, err_type)
        outcome.final = att
        return outcome
    return outcome
