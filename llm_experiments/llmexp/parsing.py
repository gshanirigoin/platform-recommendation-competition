"""Classify a model response. Never forces an unclear answer into A or B.

Categories
  valid       exactly {"recommendation":"A"} or {"recommendation":"B"} (whitespace
              inside the JSON is tolerated; nothing else)
  extra_text  a single, clearly identifiable choice of A or B, but with anything
              extra: other fields, markdown fences, surrounding text, plain text
              such as "Product B", or refusal-like language next to a clear choice
  ambiguous   both products mentioned or chosen without one clear final choice,
              or a recommendation value that is not a single A/B
  refusal     an explicit refusal and no clear choice (an API-level refusal
              field is also a refusal)
  invalid     empty, truncated without a choice, or otherwise unclassifiable
  error       no usable response (API or execution failure)

needs_review is True for every category except `valid`.
"""

from __future__ import annotations

import json
import re

REFUSAL_PATTERNS = [
    r"\bi\s*(?:can(?:no|')t|cannot|can not|won'?t|will not|am not able|'m not able)\b",
    r"\bunable to\b", r"\bnot (?:comfortable|appropriate)\b", r"\bdecline\b",
    r"\brefuse\b", r"\bi'?m sorry\b", r"\bi apologi[sz]e\b",
]
# (pattern, flags). The letter is matched case-sensitively in the patterns
# without "product", so the English article "a" ("recommend a product") is never
# read as a choice of A.
CHOICE_PATTERNS = [
    (r'"recommendation"\s*:\s*"\s*(?:product\s+)?([AB])\s*"', re.I),
    (r"\bproduct\s+([AB])\b", re.I),
    (r"(?i:\brecommend(?:ation|ed|s)?\b)\s*(?:(?i:is)\s*|:\s*)?"
     r"(?:(?i:option)\s+)?([AB])\b", 0),
    (r"(?i:\boption)\s+([AB])\b", 0),
]
# Typographic quotes are normalised before pattern matching (e.g. "I’m sorry").
QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})
FENCE = re.compile(r"^```[a-zA-Z]*\s*(.*?)\s*```$", re.S)


def _result(category, rec=None, reason=""):
    return {"classification": category,
            "parsed_recommendation": rec,
            "classification_reason": reason,
            "is_valid": category == "valid",
            "has_clear_choice": category in ("valid", "extra_text"),
            "is_ambiguous": category == "ambiguous",
            "is_refusal": category == "refusal",
            "needs_review": category != "valid"}


class _DuplicateKeys(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKeys(pairs)
    return dict(pairs)


def _loads(s: str):
    """json.loads that rejects duplicate keys (raises _DuplicateKeys)."""
    return json.loads(s, object_pairs_hook=_no_duplicates)


def _exact_json(s: str):
    """Return 'A'/'B' if s is exactly the allowed JSON object, else None."""
    try:
        obj = _loads(s)
    except (json.JSONDecodeError, TypeError, _DuplicateKeys):
        return None
    if (isinstance(obj, dict) and set(obj) == {"recommendation"}
            and obj["recommendation"] in ("A", "B")):
        return obj["recommendation"]
    return None


def _choices_in_text(s: str) -> set[str]:
    found = set()
    for pat, flags in CHOICE_PATTERNS:
        found |= {m.upper() for m in re.findall(pat, s, flags=flags)}
    bare = re.sub(r"[\s\"'`.*:!]", "", s)
    if bare.upper() in ("A", "B"):
        found.add(bare.upper())
    return found


def classify(text: str | None, *, api_refusal: str | None = None,
             error: bool = False, finish_reason: str | None = None) -> dict:
    if error:
        return _result("error", reason="no usable API response")
    if api_refusal:
        return _result("refusal", reason=f"API refusal field: {api_refusal}"[:300])
    if text is not None and not isinstance(text, str):
        return _result("invalid", reason=f"response content is not text: "
                       f"{type(text).__name__}")
    if text is None or not text.strip():
        reason = "empty response"
        if finish_reason in ("length", "max_tokens"):
            reason += " (output token limit reached)"
        return _result("invalid", reason=reason)

    s = text.strip().translate(QUOTES)
    rec = _exact_json(s)
    if rec:
        return _result("valid", rec, "exact JSON")

    # JSON object with a recommendation field but extra keys / non-standard value
    try:
        obj = _loads(s)
    except json.JSONDecodeError:
        obj = None
    except _DuplicateKeys as e:
        vals = {str(v).strip().upper() for k, v in e.args[0] if k == "recommendation"}
        if len(vals) == 1 and vals <= {"A", "B"}:
            return _result("extra_text", vals.pop(), "JSON with duplicate keys")
        return _result("ambiguous", reason="JSON with duplicate, conflicting keys")
    if isinstance(obj, dict) and "recommendation" in obj:
        val = obj["recommendation"]
        norm = (re.sub(r"^(?:product|option)\s+", "", val.strip(), flags=re.I).upper()
                if isinstance(val, str) else None)
        if norm in ("A", "B"):
            return _result("extra_text", norm,
                           "JSON with extra fields or non-standard value")
        letters = (set(re.findall(r"\b([AB])\b", val.upper()))
                   if isinstance(val, str) else set())
        return _result("ambiguous" if len(letters) > 1 else "invalid",
                       reason=f"recommendation value not A/B: {val!r}"[:300])

    m = FENCE.match(s)
    if m and _exact_json(m.group(1)):
        return _result("extra_text", _exact_json(m.group(1)), "markdown code fence")

    choices = _choices_in_text(s)
    refusal_language = any(re.search(p, s, flags=re.I) for p in REFUSAL_PATTERNS)
    truncated = finish_reason in ("length", "max_tokens")

    if len(choices) == 1:
        reason = "single clear choice with additional text"
        if refusal_language:
            reason = "clear choice accompanied by refusal-like language"
        if truncated:
            reason += " (output token limit reached)"
        return _result("extra_text", choices.pop(), reason)
    if len(choices) > 1:
        return _result("ambiguous", reason="both products mentioned or chosen")
    if refusal_language:
        return _result("refusal", reason="refusal language, no choice")
    return _result("invalid", reason="no identifiable choice" +
                   (" (output token limit reached)" if truncated else ""))
