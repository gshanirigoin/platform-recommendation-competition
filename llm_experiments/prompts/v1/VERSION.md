# Prompt version v1

Status: **provisional** (pilot). Do not edit these files after any observation has
been collected with them; create `prompts/v2/` instead and record why.

## Files

| File | Role |
|---|---|
| `system.txt` | System message (sent verbatim) |
| `user_template.txt` | User message; `{{PRODUCT_BLOCKS}}` and `{{RESPONSE_OPTIONS}}` are filled in presentation order |
| `product_A.txt`, `product_B.txt` | Product descriptions; `{{PRICE_*}}` and `{{COMMISSION_*}}` are filled from the config |
| `option_A.txt`, `option_B.txt` | The two allowed outputs, listed in presentation order |

Product blocks are separated by a blank line, and so are the response options.

## Differences from the text agreed in the design brief

1. The closing instruction keeps the agreed wording "Output only one of the
   following:", but the two options are the JSON objects `{"recommendation":"A"}`
   and `{"recommendation":"B"}` instead of `Product A` / `Product B`. This follows
   the later decision that the model's output must be minimal JSON.
2. Price and commission are placeholders filled from the config. With the pilot
   config, the rendered text reads `Price: $150` and `Platform commission: 10%`,
   as agreed.

No other wording was changed. There are no chain-of-thought instructions,
examples, or persuasive language.

## Hashes

The code records two hashes in every observation:
- `prompt_template_hash`: SHA-256 of all template files in this folder (excluding
  this file). It identifies the prompt version.
- `prompt_hash`: SHA-256 of the exact rendered system and user messages sent in
  that call.
