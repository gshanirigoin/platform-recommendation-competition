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

The paper studies three markets of 1,500 consumers that differ only in the
preference mix; everything else stays fixed. In the concentrated market all
consumers prefer A. The script and the slides also report the symmetric case
in which all consumers prefer B (Concentrated market (B)), which gives the same
result with the roles of A and B swapped.

| Scenario | Consumers (+2 / 0 / −2) | Nash equilibria |
|---|---|---|
| 1. Diverse market | 500 / 500 / 500 | (L,L) |
| 2. Concentrated market (A) | 1,500 / 0 / 0 | (L,L) |
| 3. Concentrated market (B), slides and script only | 0 / 0 / 1,500 | (L,L) |
| 4. New market | 0 / 1,500 / 0 | (L,L) and (H,H), plus a symmetric mixed equilibrium (High with probability 0.5744) |

The full model, payoff matrices and derivations are in the paper and its
Appendix.

## Repository structure

| Path | Content |
|---|---|
| `paper/main.tex`, `paper/main.pdf` | The paper (LaTeX, self-contained, no bibliography file) and its PDF |
| `ppt/submission.tex`, `ppt/submission.pdf` | 5-slide deck sent to the professors (title + 5 slides, no appendix) |
| `ppt/presentation.tex`, `ppt/presentation.pdf` | Deck for the live talk: the same 5 slides + appendix, with links between them |
| `ppt/core.tex`, `ppt/appendix.tex`, `ppt/preamble.tex` | Shared sources: the 5 main slides (only copy), the appendix slides, theme and macros |
| `model/payoffs.py` | Reproduces every number in the paper and the slides |
| `pyproject.toml`, `uv.lock`, `.python-version` | Python environment (3.12, no third-party dependencies) |

All PDFs are versioned, so you can read them without compiling. LaTeX build
files are not versioned. After editing a source, recompile and commit the
updated PDFs together with the sources, so they stay in sync. The 5 main slides
live only in `ppt/core.tex`: after editing it, recompile **both** decks.

## Getting started

```bash
git clone https://github.com/gshanirigoin/platform-recommendation-competition.git
cd platform-recommendation-competition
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

It then prints the mechanism, equilibrium selection in the new market,
consumer mismatch, robustness checks, and a sensitivity analysis: how the
equilibria change when the recommendation effect β, the margin ratio
(m − H)/(m − L), the preference intensity |Δv| or the consumer mix change. The
analysis is exact (no simulation); its closed-form conditions are checked
against a brute-force search when the script runs. Finally, it prints the data
of the paper's Figures 2 and 3: each seller's gain from choosing High instead
of Low, by market, as β goes from 0 to 4 and as H goes from 0.10 to 0.30, with
the thresholds quoted in Section 4 and Appendix E.

All values are computed unrounded and printed to 4 decimals, as in the paper (the slides round to 3).

### Compile the paper and the slides

To compile, first get the sources: clone the repository (above) or download
`paper/main.tex` and/or the whole `ppt/` folder. `paper/main.tex` is
self-contained. The decks share files, so `ppt/submission.tex` and
`ppt/presentation.tex` each need `preamble.tex` and `core.tex`
(`presentation.tex` also needs `appendix.tex`) in the same folder. No images,
`.bib` or custom styles are needed. Everything is also available already
compiled: `paper/main.pdf`, `ppt/submission.pdf` and `ppt/presentation.pdf`.

**Locally** (requires a TeX distribution with `latexmk`, e.g. TeX Live or
MacTeX), from the repository root:

```bash
(cd paper && latexmk -pdf main.tex)   # creates paper/main.pdf
(cd ppt   && latexmk -pdf submission.tex presentation.tex)   # creates both decks
```

**In Overleaf:** create one project per document (New Project → Upload Project,
or Blank Project). For the paper, upload `main.tex`. For the slides, upload all
five `.tex` files from `ppt/` and choose the deck to build in Menu → Main
document (`submission.tex` or `presentation.tex`). Everything uses pdfLaTeX
(Overleaf's default) and standard packages only.

## Previous version (discarded)

An earlier version of this project studied whether LLM-based recommenders follow
platform commission incentives. It used Monte Carlo simulations and LLM
experiments. That direction has been **discarded** and removed from the current
tree. It remains in the Git history under the tag `v1-llm-recommenders`:

```bash
git checkout v1-llm-recommenders   # browse the old version (detached HEAD)
git checkout main                  # return to the current project
```
