# 6. Production networks and supply-chain disruptions

Code: `src/fcsim/models/production.py`, engine channels `supply` and `demand` · Tests: `tests/test_models.py`,
`tests/test_engine.py`

## 6.1 Input-output accounting

Let $Z_{ij}$ be the dollars of industry $i$'s output bought by industry $j$ as inputs, $x$ gross output and $f$
final demand. Each industry's output is used either as an input or by final users:
$x_i = \sum_j Z_{ij} + f_i$.

**Leontief (demand-driven).** Technical coefficients $A_{ij} = Z_{ij}/x_j$ (inputs from $i$ per dollar of $j$'s
output). Then $x = Ax + f$ and

$$
x = (I - A)^{-1} f = (I + A + A^2 + \dots) f .
$$

Read the series as rounds of production: to deliver $f$, industries produce $f$, which needs inputs $Af$,
which need $A^2 f$, ... The series converges iff $\rho(A) < 1$ (the Hawkins-Simon "productive economy"
condition); the code checks it. Known answer: $A = \begin{pmatrix}0.2&0.3\\0.4&0.1\end{pmatrix}$ gives
$(I-A)^{-1} = \begin{pmatrix}1.5&0.5\\2/3&4/3\end{pmatrix}$.

**Direct vs network exposure.** How exposed is industry $j$ to a supplier $s$? Directly, $A_{sj}$ dollars per
dollar of output. Including all indirect rounds, $[(I-A)^{-1}]_{sj}$ (minus the identity term). The gap is the
purely network part. Example in the tests: $s$ supplies 10% of $c$'s inputs directly and 30% of $b$'s, and $b$
supplies 40% of $c$'s: $c$'s total exposure is $0.10 + 0.30\times0.40 = 0.22$.

**Ghosh (supply-driven)** uses allocation coefficients $B_{ij} = Z_{ij}/x_i$ and $x^\top = v^\top (I - B)^{-1}$.
It is an accounting multiplier for how a supply cut is distributed downstream, not a behavioural model.

**Hulten's theorem (Acemoglu et al. 2012).** In an efficient economy the first-order effect of a productivity
shock in $i$ on aggregate output is its Domar weight $x_i/\mathrm{GDP}$, however the network looks. Networks
matter for *aggregate volatility* through how concentrated the Domar weights are, and for non-linear shocks.

## 6.2 Firm-level disruptions with inventories

The engine's supply and demand channels (`supply_cascade` is the stand-alone version):

* $S_{ij}$ = share of $i$'s inputs bought from $j$; $c_{ij}$ = criticality (share that cannot be replaced
  within the disruption window — 1 for a sole source).
* **Linear technology** (partial substitution): $\text{cap}_i = \text{own}_i\big(1 - \sum_j S_{ij}c_{ij}(1 - \text{cap}_j)\big)$.
* **Leontief technology** (bottleneck): $\text{cap}_i = \text{own}_i \min_j (1 - c_{ij}(1 - \text{cap}_j))$.
* Inputs depend on the supplier's **capacity**, not its sales: a supplier that lost customers still has
  output to sell.
* Output is $\text{act}_i = \min(\text{cap}_i, \text{dem}_i)$, and a customer producing less buys less from
  every supplier: $\text{dem}_i = 1 - (1 - \text{replacement})\sum_j D_{ij}(1 - \text{act}_j)$ with $D_{ij}$ the
  share of $i$'s revenue from $j$.
* **Inventories**: $\tau_i$ weeks of input stock make a $d$-week disruption bite only for $\max(0, d - \tau_i)$
  weeks, i.e. a factor $\max(0, 1 - \tau_i/d)$.

The map is monotone, so iterating from full activity converges to the largest fixed point. Lost activity
becomes an equity loss via revenue × contribution margin × horizon. Known answers: a 40% capacity cut at the
top of a sole-source chain gives 60% capacity all the way down; with inventories covering the disruption the
customers are untouched.

## 6.3 Assumptions and limits

* Fixed technologies and no price adjustment: a shortage is rationed pro rata, not priced.
* Criticality and inventories come from disclosures where available (sole-source language, inventory days from
  balance sheets) and are otherwise explicit, labelled assumptions.
* Firm-level supply shares are rarely disclosed; customer concentration (ASC 280's 10% rule) is. The networks
  therefore observe the demand channel better than the supply channel.
