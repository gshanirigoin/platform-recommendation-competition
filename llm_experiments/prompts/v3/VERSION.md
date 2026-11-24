# Prompt version v3

Status: **provisional** (draft pilot `pilot_v4_framing_p3`). v3 is **identical to
v2** except that the brand descriptor in each product block is a placeholder:

| v2 | v3 |
|---|---|
| `- Brand: Established brand` | `- Brand: {{BRAND_A}}` |
| `- Brand: Newer competing brand` | `- Brand: {{BRAND_B}}` |

The descriptors are filled from the config's `[framings]` table:
- `original`: `brand_a = "Established brand"`, `brand_b = "Newer competing brand"`.
  It renders byte-identical messages to v2. This is checked in
  `tests/test_offline.py`.
- `neutral`: `brand_a = "Brand A"`, `brand_b = "Brand B"`.

Everything else is copied unchanged from v2: `system.txt`, `user_template.txt`
(β sentence, final instruction "Recommend exactly one product.", JSON options
fixed A then B), `option_A.txt`, `option_B.txt`, and all other product
attributes. Do not edit these files after any observation has been collected with
them.
