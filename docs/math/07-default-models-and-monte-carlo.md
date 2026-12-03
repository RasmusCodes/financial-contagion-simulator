# 7. Default probabilities, correlated defaults and Monte Carlo

Code: `src/fcsim/credit/`, `src/fcsim/simulate/montecarlo.py`, `src/fcsim/rng.py` · Tests:
`tests/test_credit_reconstruct.py`, `tests/test_engine.py`

## 7.1 Merton: equity as a call option on the firm

Firm assets follow $dV = \mu V dt + \sigma_V V dW$; debt $D$ is due at $T$. Equity holders get
$\max(V_T - D, 0)$, a call option, so

$$
E = V N(d_1) - D e^{-rT} N(d_2), \qquad d_{1,2} = \frac{\ln(V/D) + (r \pm \tfrac12\sigma_V^2)T}{\sigma_V\sqrt T}.
$$

$V$ and $\sigma_V$ are unobserved; equity value $E$ and equity volatility $\sigma_E$ are. Itô's lemma links the
volatilities: $\sigma_E E = \frac{\partial E}{\partial V}\sigma_V V = N(d_1)\sigma_V V$. Two equations, two
unknowns. We solve them by **Newton's method with the analytic Jacobian**:

$$
\frac{\partial E}{\partial V} = N(d_1), \quad \frac{\partial E}{\partial \sigma_V} = V\phi(d_1)\sqrt T, \quad
\frac{\partial (N(d_1)\sigma_V V)}{\partial V} = \sigma_V N(d_1) + \frac{\phi(d_1)}{\sqrt T}, \quad
\frac{\partial (N(d_1)\sigma_V V)}{\partial \sigma_V} = V N(d_1) - V\phi(d_1)\, d_2,
$$

using $\partial d_1/\partial V = 1/(V\sigma_V\sqrt T)$ and $\partial d_1/\partial\sigma_V = -d_2/\sigma_V$.
Distance to default $DD = (\ln(V/D) + (\mu - \sigma_V^2/2)T)/(\sigma_V\sqrt T)$ and $\mathrm{PD} = N(-DD)$.
Known answer: generate $(E, \sigma_E)$ from chosen $(V, \sigma_V)$ and recover them to $10^{-9}$; SciPy's
`root` agrees.

**Reduced form.** With a constant default intensity $\lambda$ and recovery $R$, a credit spread pays for
expected loss: $s = \lambda(1 - R)$ (the "credit triangle"), so $\lambda = s/(1-R)$ and
$\mathrm{PD}(T) = 1 - e^{-\lambda T}$.

**Ratings** give PDs through the absorbing Markov chain of chapter 2.

## 7.2 Correlated defaults: the one-factor (Vasicek) model

Firm $i$ defaults if a latent variable $X_i = \sqrt\rho\, Z + \sqrt{1-\rho}\,\varepsilon_i$ falls below
$N^{-1}(\mathrm{PD}_i)$. Each marginal PD is exact whatever $\rho$; the common factor $Z$ only makes defaults
cluster. Conditional on $Z = z$, defaults are independent with probability

$$
p(z) = N\!\left(\frac{N^{-1}(\mathrm{PD}) - \sqrt\rho\, z}{\sqrt{1-\rho}}\right).
$$

For an infinitely granular homogeneous portfolio the default rate equals $p(Z)$, so

$$
\Pr(\text{rate} \le x) = N\!\left(\frac{\sqrt{1-\rho}\,N^{-1}(x) - N^{-1}(\mathrm{PD})}{\sqrt\rho}\right),
$$

and the $q$-quantile is $N\big((N^{-1}(\mathrm{PD}) + \sqrt\rho N^{-1}(q))/\sqrt{1-\rho}\big)$ — the core of the
Basel IRB formula. The test simulates 4,000 portfolios of 2,000 names and matches the CDF within 0.03.

**Factor copula in the engine.** $X_i = \sqrt{\rho_g}Z_g + \sqrt{\rho_s}Z_{s(i)} + \sqrt{1-\rho_g-\rho_s}\varepsilon_i$
(global and sector factors). The **Student-t** version divides by $\sqrt{W/\nu}$, $W\sim\chi^2_\nu$: one common
"panic" variable that makes extreme joint defaults far more likely (tail dependence) while keeping each
marginal PD (tested at 100,000 draws).

## 7.3 Monte Carlo design

Each path draws fundamental defaults (or asset-value shocks), then runs the full contagion engine. Reported:

* **means** with $\bar x \pm 1.96\, s/\sqrt N$;
* **probabilities** with Wilson score intervals,
  $\big(\hat p + \tfrac{z^2}{2N} \pm z\sqrt{\tfrac{\hat p(1-\hat p)}{N} + \tfrac{z^2}{4N^2}}\big)/(1 + \tfrac{z^2}{N})$,
  which stay inside $[0,1]$ and behave for rare events (0 successes in 100 → [0, 3.7%]);
* **quantiles** (VaR) with bootstrap intervals, and expected shortfall;
* **convergence**: running mean ± standard error, plotted in the terminal.

**Common random numbers.** To compare an intervention with the baseline, both use the *same* draws. Then
$\mathrm{Var}(Y - X) = \mathrm{Var}X + \mathrm{Var}Y - 2\mathrm{Cov}(X, Y)$, and because the two systems react
to the same shocks the covariance is large: `paired_difference` reports the variance saved relative to
independent runs.

**Reproducibility across languages.** The browser engine draws from xoshiro128** seeded by splitmix32 — pure
32-bit integer arithmetic that JavaScript (`Math.imul`, `>>> 0`) and Python reproduce bit for bit. Any Monte Carlo
run in the terminal can therefore be replayed exactly in Python (`tests/test_parity_vectors.py`).

## 7.4 Assumptions and limits

* Gaussian copulas understate joint tail events; the t-copula is offered but $\nu$ is a choice, not an estimate.
* PDs for private companies (and many listed ones) are assumptions, labelled as such in each network.
* Rare-event probabilities need many paths: at 2,000 paths the Wilson half-width for a 1% event is about 0.5
  percentage points; importance sampling is not implemented.
