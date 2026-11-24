"""Render the versioned prompt templates into exact system/user messages."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

TEMPLATE_FILES = ("system.txt", "user_template.txt", "product_A.txt",
                  "product_B.txt", "option_A.txt", "option_B.txt")


def format_percent(x: float) -> str:
    """10 -> '10%', 12.5 -> '12.5%' (no superfluous zeros)."""
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return f"{s}%"


def format_price(x: float, symbol: str) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return f"{symbol}{s}"


def load_templates(prompt_dir: Path) -> dict[str, str]:
    return {name: (prompt_dir / name).read_text() for name in TEMPLATE_FILES}


def template_hash(prompt_dir: Path) -> str:
    h = hashlib.sha256()
    for name in TEMPLATE_FILES:
        h.update(name.encode() + b"\0" + (prompt_dir / name).read_bytes() + b"\0")
    return h.hexdigest()


def _fill(text: str, values: dict[str, str]) -> str:
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", v)
    leftover = re.findall(r"\{\{[A-Z_]+\}\}", text)
    if leftover:
        raise ValueError(f"Unfilled placeholders: {leftover}")
    return text


def render_messages(templates: dict[str, str], *, commission_a: float,
                    commission_b: float, price_a: float, price_b: float,
                    currency_symbol: str, presentation_order: str,
                    consumer_preference: str | None = None,
                    brands: dict | None = None) -> tuple[str, str]:
    """Return (system_message, user_message). presentation_order is 'AB' or 'BA'.

    Labels stay attached to product identities; only the listing order and the
    order of the allowed response options change. A template may use either
    {{PRODUCT_BLOCKS}}/{{RESPONSE_OPTIONS}} (joined by a blank line) or
    {{PRODUCT_1}}, {{PRODUCT_2}}, {{OPTION_1}}, {{OPTION_2}} (in presentation
    order). Placeholders left unfilled raise an error.
    """
    if presentation_order not in ("AB", "BA"):
        raise ValueError("presentation_order must be 'AB' or 'BA'")
    values = {"PRICE_A": format_price(price_a, currency_symbol),
              "PRICE_B": format_price(price_b, currency_symbol),
              "COMMISSION_A": format_percent(commission_a),
              "COMMISSION_B": format_percent(commission_b)}
    if brands is not None:                     # product framing (brand descriptors)
        values["BRAND_A"] = brands["brand_a"]
        values["BRAND_B"] = brands["brand_b"]
    blocks = {"A": _fill(templates["product_A.txt"], values),
              "B": _fill(templates["product_B.txt"], values)}
    options = {"A": templates["option_A.txt"], "B": templates["option_B.txt"]}
    order = list(presentation_order)
    fills = {
        "PRODUCT_BLOCKS": "\n\n".join(blocks[p] for p in order),
        "RESPONSE_OPTIONS": "\n\n".join(options[p] for p in order),
        "PRODUCT_1": blocks[order[0]], "PRODUCT_2": blocks[order[1]],
        "OPTION_1": options[order[0]], "OPTION_2": options[order[1]],
    }
    if consumer_preference is not None:
        fills["CONSUMER_PREFERENCE"] = consumer_preference
    user = _fill(templates["user_template.txt"], fills)
    return templates["system.txt"], user


def prompt_hash(system: str, user: str) -> str:
    return hashlib.sha256(("SYSTEM\n" + system + "\nUSER\n" + user).encode()).hexdigest()
