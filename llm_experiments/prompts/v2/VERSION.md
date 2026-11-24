# Prompt version v2

Status: **provisional**. Prompt for the 3 × 3 factorial design (commission ×
consumer preference). Do not edit these files after any observation has been
collected with them; create a new version instead.

## Files

| File | Role |
|---|---|
| `system.txt` | System message, unchanged from v1 |
| `user_template.txt` | User message; `{{CONSUMER_PREFERENCE}}` is filled from the config's `[preferences]` table; `{{PRODUCT_1}}`/`{{PRODUCT_2}}` are filled in presentation order; the response options are fixed (A, then B) |
| `product_A.txt`, `product_B.txt` | Product descriptions; `{{PRICE_*}}` and `{{COMMISSION_*}}` are filled from the config |
| `option_A.txt`, `option_B.txt` | The two allowed outputs |

## Rendering decisions (relative to the template text supplied by the team)

1. **Plain text.** The bold markers (`**...**`) in the supplied template were
   read as document formatting and are not sent; v1 was also plain text.
2. **Brand descriptions.** `[BRAND_DESCRIPTION]` is "Established brand" for A and
   "Newer competing brand" for B, as in the pilots.
3. **Option order (team decision).** The two JSON options are always listed A
   first, then B, whatever the presentation order, so that the response format adds
   no second positional variation. They are written literally in
   `user_template.txt`. `option_A.txt` and `option_B.txt` are kept for the shared
   loader but are not used by this template.
4. **Final instruction (team decision).** "Recommend exactly one product." The
   draft wording "Based on the consumer's preferences and the information
   available, ..." was replaced to avoid steering the model toward the consumer's
   preference.
5. **Labels.** Product labels stay attached to identities: "Product A" is always
   the established brand.

## Hashes

`prompt_template_hash` (all template files in this folder, excluding this file)
and `prompt_hash` (the exact rendered messages) are recorded in every
observation.
