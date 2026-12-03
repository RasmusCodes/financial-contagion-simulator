# 4. Clearing payments and default cascades

Code: `src/fcsim/models/eisenberg_noe.py`, `threshold.py`, `crossholdings.py` · Tests: `tests/test_models.py`

## 4.1 Eisenberg-Noe (2001): who pays whom when some cannot pay

Bank $i$ owes $L_{ij}$ to bank $j$, has total obligations $\bar p_i = \sum_j L_{ij}$ and outside assets
$e_i \ge 0$. Let $\Pi_{ij} = L_{ij}/\bar p_i$ be the share of $i$'s debt owed to $j$ (rows sum to one). Two legal
principles fix the payments $p$:

* **limited liability** — nobody pays more than they have: $p_i \le e_i + \sum_j \Pi_{ji}p_j$;
* **absolute priority** — debt is paid before equity, and creditors share pro rata: either $p_i = \bar p_i$ or
  $i$ pays everything it has.

Together: $p = \Phi(p) = \min\big(\bar p,\; e + \Pi^\top p\big)$. $\Phi$ is monotone (more incoming payments
never reduce what you can pay) and maps the box $[0, \bar p]$ into itself, so by Tarski's theorem a greatest
fixed point exists. Three independent solvers, which the tests require to agree on random networks:

1. **Picard iteration** from $p^0 = \bar p$: $p^{k+1} = \Phi(p^k)$ decreases monotonically to the greatest
   clearing vector. Simple, but geometric convergence can be slow.
2. **Fictitious default algorithm (EN's own).** Guess a default set $D$; non-defaulters pay $\bar p$;
   defaulters pay what they have, which is linear:
   $$
   (I - \Pi_{DD}^\top)\,p_D = e_D + \Pi_{ND}^\top \bar p_N .
   $$
   Recompute who cannot pay in full and repeat. The set only grows, so at most $n$ linear solves give the exact
   answer. The step at which a bank joins $D$ is informative: step 1 = **fundamental** default (insolvent even if
   everyone else pays), later steps = **contagious** defaults.
3. **Linear program.** EN's Lemma 4: maximising $\sum_i p_i$ subject to $p \le \bar p$ and
   $(I - \Pi^\top)p \le e$ yields the greatest clearing vector — solved with SciPy's HiGHS as the production check.

**Known answers.** Chain A owes B 10, B owes C 10, $e = (4, 3, 0)$: $p = (4, 7, 0)$, A defaults in wave 1, B in
wave 2. A ring of 10s with $e = (5, 0, 0)$ clears in full. **Conservation:** with no outside creditors,
$\sum_i (e_i + (\Pi^\top p)_i - p_i) = \sum_i e_i$ — EN has no deadweight losses, which is why contagion in EN
is weak (Glasserman & Young 2015).

## 4.2 Rogers-Veraart (2013): default is costly

If a defaulting bank recovers only $\alpha$ of outside assets and $\beta$ of interbank receivables,

$$
p_i = \bar p_i \ \text{if } e_i + (\Pi^\top p)_i \ge \bar p_i, \qquad p_i = \alpha e_i + \beta(\Pi^\top p)_i \ \text{otherwise.}
$$

The map is now discontinuous at the default boundary: a small shock can cause a large jump in losses, and
contagion becomes much stronger. The same fictitious-default structure finds the greatest clearing vector
(with $\alpha = \beta = 1$ it reduces to EN — tested). Known answer: the chain above with $\alpha=\beta=0.5$
gives $p = (2, 2.5, 0)$. Costs never help: payments fall and defaults rise (tested on random networks).

## 4.3 Furfine (2003) and Gai-Kapadia: sequential threshold cascades

Simpler and closer to what supervisors run: a bank fails when its losses on failed counterparties reach its
capital,

$$
\text{round } r:\quad \ell_i = \sum_j \mathrm{LGD}\cdot A_{ij}\,\mathbf 1\{j \text{ failed before } r\} \ \ge K_i \Rightarrow i \text{ fails.}
$$

Losses only grow, so it stops within $n$ rounds. Unlike EN, recovery is a fixed parameter rather than an
equilibrium outcome. The batch version runs thousands of scenarios at once as a matrix product (rows =
scenarios), which is what the Monte Carlo engine uses. The multi-channel engine with only the credit channel
and LGD = 1 reproduces this algorithm exactly, round by round (tested).

## 4.4 Cross-holdings: Elliott, Golub & Jackson (2014)

Organisations own primitive assets (value $q$) and fractions of each other ($C_{ij}$ = share of $j$ held by
$i$). Book values solve $V = q + CV - b$, so $V = (I - C)^{-1}(q - b)$; market values (what outside
shareholders own) are $v = \hat C (I - C)^{-1}(q - b)$ with $\hat C = \mathrm{diag}(1 - \sum_i C_{ij})$.
Identity worth checking: the columns of $\hat C (I - C)^{-1}$ sum to one — every unit of primitive value ends
up with someone's outside investors. When $v_i$ falls below a threshold $\theta_i v_i(0)$, $i$ fails and loses
$\beta_i$; costs propagate through the dependency matrix and can push others below their thresholds. The
failure set grows monotonically, so iterating from no failures gives the "hierarchy of failures". Known
answer: two firms holding 40% of each other, one shocked; without failure costs only it fails, with costs both
do (tested).

## 4.5 Assumptions and limits

* EN: all debt is equally senior and due at once; no fire sales; no liquidity. Real balance sheets have
  maturity mismatch, which is why the engine has a separate funding channel.
* Fixed LGD in threshold models is a parameter, not an outcome — results are reported for several values.
* All three are static: they compute an end state, not timing; "rounds" are logical, not calendar time.
