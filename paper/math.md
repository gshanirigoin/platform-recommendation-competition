# Mathematical notes (not part of the paper)

Supporting derivations and results for the model in `main.tex`. They are kept here
to check consistency with the main text and the appendices; they are **not**
included in the paper. Notation follows the paper's appendices
(Platform Profit Maximization, Consumer Utility Maximization, Platform Profit
Maximization and Consumer Choice).

All closed forms and numbers below were checked numerically in Python
(2026-11-23): closed form of G vs. the logit difference, both derivatives vs.
finite differences, and every number in the tables.

## 1. Setup

- Products A, B; commissions C_A, C_B; ΔC = C_B − C_A.
- Utility: U_j = v_j + β r_j + ε_j, with r_A + r_B = 1, ε_j i.i.d. Type-I extreme value.
- Δv = v_A − v_B > 0 (consumer intrinsically prefers A); β ≥ 0.
- Logistic function: Λ(x) = 1 / (1 + e^{−x}). Properties: Λ'(x) = Λ(x)(1 − Λ(x)) > 0,
  Λ(−x) = 1 − Λ(x), Λ(0) = 1/2.
- Profit: π(r) = C_A P(A|r) + C_B P(B|r) − F − c_T T. Costs are identical across
  recommendations and cancel in π(B) − π(A).

## 2. Choice probabilities

P(B|r) = Λ(U_B − U_A without ε) with U_B − U_A = −Δv + β(r_B − r_A). Hence

- P(B|B) = Λ(β − Δv) = 1 / (1 + e^{Δv − β})
- P(B|A) = Λ(−β − Δv) = 1 / (1 + e^{Δv + β})
- P(A|r) = 1 − P(B|r)

## 3. Incremental profit

Since P(A|r) = 1 − P(B|r):

π(r) = C_A + ΔC · P(B|r) − F − c_T T, so

**Δπ ≡ π(B) − π(A) = ΔC · G(Δv, β)**, with **G(Δv, β) ≡ P(B|B) − P(B|A)**.

The platform's profit depends on the recommendation only through P(B|r): the
commission is paid on the purchased product, not on the recommended one.

## 4. Closed form of the recommendation lift

Let a = β − Δv and b = −β − Δv. Then

Λ(a) − Λ(b) = (e^a − e^b) / ((1 + e^a)(1 + e^b)).

- Numerator: e^{−Δv}(e^β − e^{−β}) = 2 e^{−Δv} sinh β.
- Denominator: 1 + e^a + e^b + e^{a+b} = 1 + 2 e^{−Δv} cosh β + e^{−2Δv}.

Multiplying both by e^{Δv}:

**G(Δv, β) = 2 sinh β / (e^{Δv} + e^{−Δv} + 2 cosh β) = sinh β / (cosh β + cosh Δv).**

Special values:
- G(0, β) = sinh β / (1 + cosh β) = tanh(β/2).
- G(Δv, 0) = 0 for all Δv.
- G → 1 as β → ∞ for fixed Δv; G → 0 as Δv → ∞ for fixed β.
- G is even in Δv, so over all real Δv it is maximized at Δv = 0.

## 5. Derivatives of the lift

- ∂G/∂Δv = − sinh β · sinh Δv / (cosh β + cosh Δv)²  (< 0 for β > 0, Δv > 0)
- ∂G/∂β = (1 + cosh β · cosh Δv) / (cosh β + cosh Δv)²  (> 0 always)

(The second uses cosh²β − sinh²β = 1.)

Local influence: if B is recommended, ∂P(B|B)/∂β = Λ'(β − Δv) = P(B|B)(1 − P(B|B)),
maximized at P(B|B) = 1/2, the standard logit result that choice is most sensitive
near indifference.

## 6. Results (formerly Propositions 1–3 of the earlier draft)

**Optimal recommendation.** If β > 0, the platform recommends B if ΔC > 0,
recommends A if ΔC < 0, and is indifferent if ΔC = 0. If β = 0, it is
indifferent for any commissions.

*Proof.* Δπ = ΔC · G and G = sinh β / (positive) > 0 iff β > 0. So for β > 0,
sign(Δπ) = sign(ΔC); for β = 0, G = 0 and Δπ = 0. ∎

**Comparative statics of Δπ** (β > 0, ΔC > 0):
1. ∂Δπ/∂ΔC = G > 0 (increasing in the commission differential).
2. ∂Δπ/∂Δv = ΔC · ∂G/∂Δv < 0 for Δv > 0; supremum ΔC · tanh(β/2) as Δv → 0.
3. ∂Δπ/∂β = ΔC · ∂G/∂β > 0 (increasing in recommendation influence).
4. ∂²Δπ/∂ΔC∂Δv = ∂G/∂Δv < 0: a larger commission differential is worth less when
   the consumer's preference for A is stronger.

**Preference reversal.** If B is recommended, the consumer is more likely to buy B
than A iff β > Δv.

*Proof.* P(B|B) = Λ(β − Δv) > 1/2 = Λ(0) iff β − Δv > 0, since Λ is strictly
increasing. ∎

Remarks:
- The conflict between the platform's optimal recommendation (B) and the consumer's
  preferred product (A) occurs on the whole set {ΔC > 0, β > 0}, independently of
  Δv. Reversal of the consumer's most likely choice is a subset of it (β > Δv);
  recommending B is optimal even when β ≤ Δv.
- If C_B < C_A, incentives and preferences are aligned: the platform recommends A.

## 7. Earlier list of predictions (for reference only)

These organized the earlier draft and are no longer in the paper.

1. With C_B > C_A and β > 0, the platform recommends B.
2. Recommendations have economic value only if β > 0: Δπ = 0 when β = 0.
3. Δπ increases with ΔC.
4. G, and hence Δπ, is largest near indifference (small Δv) and falls as Δv grows.
5. With B recommended and β > Δv, the consumer is more likely to buy B.
6. With C_B > C_A and β > 0, the optimal recommendation differs from the consumer's
   preferred product.

## 8. Numerical illustrations (β = 1, illustrative only)

The values of Δv and C_B below are those of the **earlier, provisional design**
(C_A = 10; C_B ∈ {10, 15, 20, 30}; Δv ∈ {4, 2, 0.5}). The design has not been
defined yet; this table is only an illustration of magnitudes.

| Δv | G(Δv, 1) | Δπ, C_B = 10 | 15 | 20 | 30 |
|----|----------|--------------|----|----|----|
| 4   | 0.0407 | 0 | 0.20 | 0.41 | 0.81 |
| 2   | 0.2215 | 0 | 1.11 | 2.22 | 4.43 |
| 0.5 | 0.4400 | 0 | 2.20 | 4.40 | 8.80 |

- Within a row or a column the ordering of Δπ holds for every β > 0.
- Across cells that differ in both Δv and ΔC, the ordering depends on β: at β = 1,
  Δπ(Δv = 4, C_B = 30) = 0.81 < Δπ(Δv = 0.5, C_B = 15) = 2.20; at β = 4 the
  ranking reverses (≈ 9.99 vs. ≈ 4.80).
- With Δv = 4 and A recommended, P(A|A) = Λ(4 + β) > Λ(4) ≈ 0.982 for any β > 0.
