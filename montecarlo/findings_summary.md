# Finding 1 — Recommendation Lift

## Question

How much does the probability that the consumer buys B change when the system recommends B instead of A?

We define:

$$
G(\Delta v,\beta)=P(B\mid B)-P(B\mid A)
$$

The theoretical expression is:

$$
\boxed{
G(\Delta v,\beta)=
\frac{1}{1+e^{\Delta v-\beta}}
-
\frac{1}{1+e^{\Delta v+\beta}}
}
$$

## Main results

- The simulation reproduces the theoretical Recommendation Lift.
- The effect of the recommendation increases with $\beta$.
- For $\beta>0$, the effect decreases as $\Delta v$ increases: the stronger the consumer's intrinsic preference for A, the more difficult it is to change the decision.
- When $\beta=0$, Recommendation Lift is exactly zero.

## Economic insight

Recommendations have economic value because they can induce switching between products. The magnitude of this switching depends on how influential the recommendation is and on the strength of intrinsic preferences.

---

# Finding 2 — Monte Carlo Convergence

## Question

How precisely do we estimate Recommendation Lift as the number of simulated consumers $N$ increases?

For the estimator:

$$
\widehat G=\frac{1}{N}\sum_{i=1}^N D_i
$$

where $D_i$ identifies whether consumer $i$ switches from A to B when the recommendation changes.

Under our DGP, with common random numbers (the same shocks under both recommendations) and $\beta\geq0$:

$$
D_i\sim Bernoulli(G)
$$

Therefore:

$$
\boxed{
Var(\widehat G)=\frac{G(1-G)}{N}
}
$$

and:

$$
SD(\widehat G)=\sqrt{\frac{G(1-G)}{N}}
$$

## Main results

- The estimation error decreases at a rate of $N^{-1/2}$; in theory this rate is exact, since $SD(\widehat G)=\sqrt{G(1-G)/N}$.
- Simulations confirm the theoretical relationship between SD and sample size.
- The estimator converges to $G$.
- Relative precision depends on the magnitude of $G$: estimating very small lifts requires relatively more observations.

## Methodological insight

The simulation allows us to quantify how much Monte Carlo uncertainty is introduced by sample size and distinguish it from systematic differences that we may eventually find between LLMs.

This will be important when designing the actual experiment.

---

# Finding 3 — Incremental Platform Profit

## Question

How much additional profit does the platform earn by recommending B instead of A?

We define:

$$
\Delta C=C_B-C_A
$$

And obtain:

$$
\boxed{\Delta\pi=\Delta C\cdot G(\Delta v,\beta)}
$$

In Monte Carlo:

$$
\boxed{\widehat{\Delta\pi}=\Delta C\cdot\widehat G}
$$

## Main results

- The profit simulation reproduces the theoretical benchmark.
- The identity holds exactly at the consumer and sample levels (apart from floating-point numerical precision).
- A higher commission differential $\Delta C$ proportionally increases incremental profit.
- For $\Delta C>0$, a higher $\beta$ increases potential profit.
- For $\Delta C>0$ and $\beta>0$, a higher $\Delta v$ reduces potential profit.
- If $\beta=0$, incremental profit is exactly zero.

## Economic insight

The commission alone does not generate incremental profit through the recommendation. The platform needs the recommendation to change purchasing decisions.

Profit results from combining:

$$
\underbrace{\text{Additional margin per purchase of B}}_{\Delta C}
\times
\underbrace{\text{Additional probability of selling B}}_{G}
$$

---

# Synthesis — Theoretical Mechanism Validated Computationally

## 1. Consumer response

$$
\beta,\Delta v\longrightarrow G(\Delta v,\beta)
$$

The recommendation changes consumer choice according to its influence and intrinsic preferences.

## 2. Statistical precision

$$
N\longrightarrow \widehat G\xrightarrow{p}G
$$

The estimator's precision improves with the number of consumers.

## 3. Economic consequences

$$
\Delta C\times G\longrightarrow\Delta\pi
$$

The switching induced by the recommendation translates into incremental platform profit.

## Overall conclusion

So far, we have not found a new empirical result about LLM behavior. We have validated that:

1. Our DGP correctly generates the consumer behavior predicted by the Logit model.
2. The Monte Carlo estimator behaves as expected statistically.
3. The translation from consumer choices into platform profits is mathematically and computationally consistent.

This gives us confidence in the simulator. The next step is to use it to explore economic questions that go beyond validating known identities, and then determine which insights motivate and help design the experiment with LLMs.
