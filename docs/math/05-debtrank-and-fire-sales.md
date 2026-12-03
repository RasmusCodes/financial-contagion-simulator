# 5. DebtRank, fire sales and liquidity

Code: `src/fcsim/models/debtrank.py`, `firesales.py`, `src/fcsim/simulate/engine.py` · Tests: `tests/test_models.py`

## 5.1 DebtRank: distress before default

Default cascades only count banks that fail. But equity losses short of default also reduce what a bank's
creditors can expect to recover — **distress** propagates. Let $h_i \in [0,1]$ be the relative equity loss of
$i$ and $\Lambda_{ij} = A_{ij}/E_i$ the leverage matrix. If $j$'s equity value drops by a fraction $\Delta h_j$,
a mark-to-market creditor $i$ loses $\Lambda_{ij}\Delta h_j$ of its equity (to first order).

**Original DebtRank (Battiston et al. 2012):** a distressed node propagates exactly once,

$$
h_i(t) = \min\Big(1,\; h_i(t-1) + \sum_{j \in \mathcal D(t-1)} \min(1, \Lambda_{ij})\, h_j(t-1)\Big),
$$

with states undistressed → distressed → inactive. This rules out reverberation around cycles.

**Differential DebtRank (Bardoscia et al. 2015):** every *increment* propagates,
$h(t+1) = \min\big(1, h(t) + \Lambda (h(t) - h(t-1))\big)$. Without the cap the dynamics are linear and

$$
h(\infty) = (I - \Lambda)^{-1} h(0) \qquad \text{iff } \rho(\Lambda) < 1 .
$$

So the **spectral radius of the leverage matrix is the stability threshold of the network**: below one, a
small shock is amplified by a bounded factor; above one, small shocks grow until equity caps bind. The tests
check convergence to the closed form, and a two-node example where the original algorithm stops at
$h = (0.82, 0.4)$ while the differential one echoes until $h = (1, 0.8)$.

**DebtRank of a scenario:** $R = \sum_i v_i\,(h_i(T) - h_i(1))$, the value-weighted loss beyond the initial
shock; "DebtRank of node $i$" sets $h_i(0) = 1$ alone.

## 5.2 Fire sales: Greenwood, Landier & Thesmar (2015)

Banks hit by losses sell assets to restore leverage; sales depress prices; every holder of those assets loses
— a network without any direct exposure between banks, through **overlapping portfolios**.

Notation: $a_i$ total assets ($A = \mathrm{diag}(a)$), $M$ the $N\times K$ matrix of portfolio weights, leverage
$b_i = d_i/e_i$, asset return shock $F$, price impact $L = \mathrm{diag}(\ell_k)$ (return per dollar sold).

1. Bank $i$ loses $a_i R_i$ with $R = MF$.
2. **Leverage targeting.** After the loss, debt $d$ and equity $e + aR$; selling $x$ of assets and repaying $x$
   of debt keeps $(d - x)/(e + aR) = b$ iff $x = d - b(e + aR) = -b\,a\,R$ (using $d = be$).
3. Sales are pro rata: dollars of each asset sold $= M^\top B A M F$ (sign flipped so that losses give sales).
4. Price impact $L M^\top B A M F$; dollar losses of all holders $A M L M^\top B A M F$.

Closed forms (one round, losses positive):

$$
\mathrm{AV} = \frac{\mathbf 1^\top A M L M^\top B A M F}{E}, \qquad
S_i = \frac{(\mathbf 1^\top A M L M^\top)\, m_i\, b_i a_i (m_i^\top F)}{E}, \qquad
\mathrm{IV}_i = \frac{(A M L M^\top B A M F)_i}{e_i}.
$$

Aggregate vulnerability AV is the share of system equity lost to deleveraging spillovers; systemicness $S_i$
is bank $i$'s contribution ($\sum_i S_i = \mathrm{AV}$, tested); indirect vulnerability $\mathrm{IV}_i$ is how
much bank $i$ loses from *everyone else's* deleveraging. Known answer: one bank, one asset, $a = 100$,
$e = 10$, $F = -1\%$, $\ell = 10^{-4}$ → sales 9, AV = 0.9% of equity.

**Real-data note (study B).** IV is roughly leverage × a portfolio-weighted exposure to the classes the system
sells most. In 2008-2011 it improved failure prediction (test AUC 0.892 → 0.938), but a non-network term with the
same form — own losses divided by equity — delivers almost all of that gain; the spillover itself adds 0.006.

## 5.3 Liquidity: runs and forced sales in the engine

The engine's funding channel: when a lender fails, borrowers must replace that funding
(`rollover_loss` × funding); when equity losses cross `run_trigger`, a share `run_rate` of runnable funding
(uninsured deposits, wholesale) is withdrawn. Needs are met from liquid assets first, then by selling holdings.
An unmet need is an **illiquid default** (equity may still be positive) — the engine records which channel
caused each default.

**Which assets are sold: a pecking order.** A node that must raise $x_i$ sells its most liquid holdings first:
asset classes are ordered by market depth $D_k$ (deepest first, ties by index) and the node sells
$s_{ik} = \min(h_{ik}, x_i - \sum_{k' \prec k} s_{ik'})$ down the list until the need is covered or it runs out.
Pro-rata selling (the GLT assumption in §5.2) would make a bank sell loans — a market with a tenth of the depth
of securities in this calibration — as soon as it needs any cash, which no treasurer does. An earlier version of
the engine (pro-rata sales, much shallower markets, rate losses booked straight against equity) collapsed almost
the whole 2022 US bank network under the rate-rise preset; this version changed all three. Both selling rules
are stylised.

**Price impact.** Aggregate sales $S_k = \sum_i s_{ik}$ move the price by
$\Delta p_k / p_k = -\min\big(S_k / (\lambda D_k),\ 0.95\big)$, where $\lambda$ is the parameter `depth_scale`
(default 1; larger means deeper markets) and the cap keeps prices positive. Every remaining holder marks its
position to the new price, which can push it into insolvency or into its own sales. Depths in the 2022 US bank
network: securities \$10tn, which is GLT's price impact of $10^{-13}$ per dollar (\$10bn of sales move the price
0.1%), and loans \$1tn (ten times the impact). Both are labelled assumptions, and `depth_scale` exists so their
effect can be varied.

**Interest-rate shock.** A parallel rise of $\Delta r$ percentage points reprices each asset class with a stated
rate duration $d_k$ by $-d_k \Delta r$ (securities: the 2022 observed loss divided by the change in the 5-year
yield; loans carried at cost: 0), and every holder marks down through the same mechanism as fire-sale losses.
Companies with floating-rate debt pay extra interest $\text{debt} \times \Delta r \times$ horizon.

**Who can default.** Two flags are kept apart. `no_default` marks nodes whose equity is unknown (private
companies) or unlimited: losses still reach them, but they never default *endogenously*. `immune` marks nodes
that can never be in default at all (governments): a scenario cannot force them into default either. A private
company with unknown equity can therefore still be the *trigger* of a scenario ("OpenAI stops paying its
compute commitments"), which a single flag could not express.

## 5.4 Assumptions and limits

* Linear price impact with a fixed depth: real impact is concave and depends on who is buying.
* Leverage targeting (GLT) vs capital-ratio constraints (Cifuentes, Ferrucci & Shin 2005) give different
  amplification; both are stylised.
* Mark-to-market DebtRank assumes losses on a counterparty's equity are passed to creditors immediately;
  hold-to-maturity accounting delays (or hides) this — exactly the 2023 story.
