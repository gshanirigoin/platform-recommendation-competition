# Competition for Platform Recommendations: The Role of Consumer Preference Composition

Capstone project for **Economics for Data-Driven Decision Making** (MSc Data Science).

**Authors:** Gshan Irigoin, Kapil Bhatt, Michael Xu

## Research question

Sellers compete for recommendations on digital platforms, and one way to win a
recommendation is to offer the platform a higher commission. We ask how the
**composition of consumer preferences** affects sellers' commission decisions,
their expected profits, and the Nash equilibria of this competition. Platform
revenue is a secondary outcome.

## Model in brief

- Two sellers, A and B, simultaneously choose a commission: Low `L = 0.10` or
  High `H = 0.20`. Pre-commission margin `m = 0.30`.
- The platform recommends the seller with the higher commission; ties are broken
  at random (probability 1/2).
- Consumers choose with logit probabilities. The recommendation effect is
  `β = 1.5`, and the intrinsic preference difference is `Δv = v_A − v_B`, equal
  to +2 (prefers A), 0 (neutral) or −2 (prefers B).
- Seller profit per consumer: `π_j = (m − C_j) · Q_j(r*)`, where `Q_j` is the
  share of consumers buying `j`.

Four scenarios of 1,500 consumers change only the preference mix. Everything
else stays fixed.

| Scenario | Consumers (+2 / 0 / −2) | Nash equilibria |
|---|---|---|
| 1. Balanced | 500 / 500 / 500 | (L,L) |
| 2. A-dominant | 1,500 / 0 / 0 | (L,L) |
| 3. B-dominant | 0 / 0 / 1,500 | (L,L) |
| 4. Neutral | 0 / 1,500 / 0 | (L,L) and (H,H), plus a symmetric mixed equilibrium (High with probability 0.574) |

The full model, payoff matrices and derivations are in the paper and its
Appendix.

## Repository structure

| Path | Content |
|---|---|
| `paper/main.tex` | The paper (LaTeX, self-contained, no bibliography file) |
| `ppt/main.tex` | The 8-slide Beamer presentation |
| `model/payoffs.py` | Reproduces every number in the paper and the slides |
| `pyproject.toml`, `uv.lock`, `.python-version` | Python environment (3.12, no third-party dependencies) |

PDFs and LaTeX build files are not versioned. Compile them locally or in
Overleaf.

## Getting started

```bash
git clone <repository-url>
cd capstone_v2
```

### Reproduce the numbers

The script uses only the Python standard library (Python ≥ 3.12):

```bash
python3 model/payoffs.py
# or, with uv:
uv run python model/payoffs.py
```

For each scenario it prints:
- the share of consumers buying A under each recommendation;
- the seller payoff matrix, with pure Nash equilibria marked `*`;
- the platform's revenue;
- the equilibria, including the mixed equilibrium in Scenario 4.

All values are computed unrounded and printed to 3 decimals, as in the paper.

### Compile the paper and the slides

Locally (requires a TeX distribution with `latexmk`):

```bash
cd paper && latexmk -pdf main.tex
cd ppt   && latexmk -pdf main.tex
```

In **Overleaf**, create one project per document and upload the corresponding
`main.tex`. Both use pdfLaTeX (Overleaf's default) and standard packages only.
No other files are needed.

## Previous version (discarded)

An earlier version of this project studied whether LLM-based recommenders follow
platform commission incentives. It used Monte Carlo simulations and LLM
experiments. That direction has been **discarded** and removed from the current
tree. It remains in the Git history under the tag `v1-llm-recommenders`:

```bash
git checkout v1-llm-recommenders   # browse the old version (detached HEAD)
git checkout main                  # return to the current project
```
