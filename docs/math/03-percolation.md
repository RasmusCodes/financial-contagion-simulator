# 3. Percolation and the contagion window

Code: `src/fcsim/percolation.py` · Tests: `tests/test_percolation.py` · Experiment: `results/FCS-S1-gai-kapadia-window`

## 3.1 Percolation in one paragraph

Keep each edge of a network with probability $\phi$ (bond percolation) or each node (site percolation). Below
a critical $\phi_c$ the network falls apart into small clusters; above it a **giant component** containing a
finite share $S$ of all nodes appears. Contagion is percolation on the subgraph of "vulnerable" links: a
cascade can go global exactly when vulnerable links percolate.

## 3.2 Newman-Ziff: the whole curve in one pass

Occupy the $M$ edges one at a time in random order, merging clusters with union-find (path halving + union by
size, nearly $O(1)$ per merge), and record the largest cluster $S_m$ after $m$ edges. That gives the curve for
*exactly* $m$ occupied edges (canonical ensemble) for all $m$ at once in $O(M)$. The grand-canonical value at
probability $\phi$ is a binomial average

$$
S(\phi) = \sum_{m=0}^{M} \binom{M}{m}\phi^m(1-\phi)^{M-m}\, S_m ,
$$

with the binomial weights computed in log space ($\log\Gamma$) so that $M$ in the hundreds of thousands is fine.

## 3.3 Generating functions (configuration-model networks)

Let $p_k$ be the degree distribution and

$$
G_0(x) = \sum_k p_k x^k, \qquad G_1(x) = \frac{G_0'(x)}{G_0'(1)} = \frac{1}{\langle k\rangle}\sum_k k\,p_k x^{k-1}.
$$

$G_1$ generates the *excess degree* of a node reached by following an edge — reached nodes are picked in
proportion to their degree (the friendship paradox). Let $u$ be the probability that the node at the end of a
random edge is *not* in the giant component through that edge. With bond occupation $\phi$, either the edge is
absent, or present and leading to a node none of whose other edges lead to the giant component:

$$
u = 1 - \phi + \phi\, G_1(u), \qquad S_{\text{bond}} = 1 - G_0(u), \qquad S_{\text{site}} = \phi\,(1 - G_0(u)).
$$

$u = 1$ always solves the first equation; a second root $u<1$ (a giant component) appears when the slope at
$u=1$ exceeds one, $\phi G_1'(1) > 1$. This is the **Molloy-Reed threshold**

$$
\phi_c = \frac{1}{G_1'(1)} = \frac{\langle k\rangle}{\langle k^2\rangle - \langle k\rangle}.
$$

Heavy-tailed networks have large $\langle k^2\rangle$, hence tiny thresholds: hubs keep them connected.
For Erdős-Rényi graphs (Poisson degrees, $G_0 = G_1 = e^{z(x-1)}$) everything collapses to
$S = 1 - e^{-zS}$ with $\phi_c = 1/z$ — the known answer used in the tests (Newman-Ziff on $n = 4000$ nodes
matches theory within 0.02).

## 3.4 Gai-Kapadia (2010): contagion as percolation on vulnerable banks

Each bank has interbank assets $A$ (share of total assets) spread equally over its $j$ debtors and capital $K$.
With zero recovery a bank fails after **one** counterparty default iff $A/j \ge K$: banks with few debtors are
*vulnerable*. Contagion travels from a failed borrower to its creditors; following an edge reaches a creditor
with $j$ debtors with probability $j p_j / z$. With independent Poisson in- and out-degrees (directed ER graph)
the branching factor of the vulnerable cluster is

$$
G'(1) = \sum_j j\, v_j\, p_j, \qquad v_j = \mathbf 1\{A/j \ge K\},
$$

and global cascades are possible iff $G'(1) > 1$. The probability that one random initial default triggers a
global cascade solves

$$
u = 1 - w + w\, e^{-z(1-u)}, \quad w = \tfrac{1}{z}\sum_j j\,v_j\,p_j, \qquad \Pr(\text{global}) = 1 - e^{-z(1-u)} .
$$

The **contagion window** follows: for small $z$ the network is too sparse for anything to spread; for large $z$
each exposure is small (diversification) so few banks are vulnerable. In between, a single default can bring
down most of the system.

**What we find (A = 20%, K = 4%, $n = 1000$, 300 simulations per $z$):** analytic and simulated probabilities
agree inside the window (e.g. $z = 3$: 0.885 vs 0.890 ± 0.018). At the upper edge ($z = 8$) the first-order
analytic result is zero but the simulation still shows 11% of shocks wiping out essentially *all* banks: when
enough banks fail at once, banks with many debtors fail too because they are hit more than once — a
higher-order effect the single-hit branching process ignores. Rare but total: the "robust-yet-fragile"
property.

## 3.5 Assumptions and limits

* Locally tree-like random graphs: generating functions ignore short cycles and degree correlations; real
  interbank networks are core-periphery and disassortative.
* Equal exposures and zero recovery make vulnerability a pure degree property; with heterogeneous exposures
  the "vulnerable link" is an exposure larger than the creditor's capital.
* Single-hit vulnerability only — the simulation is the ground truth beyond the window.
