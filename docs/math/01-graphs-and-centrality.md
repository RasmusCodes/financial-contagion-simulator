# 1. Graphs, adjacency matrices and centrality

Code: `src/fcsim/graph/` · Tests against networkx: `tests/test_graph.py`

## 1.1 The objects

A financial network is a **directed, weighted graph** $G = (V, E, w)$ with $n = |V|$ nodes. We store it as an
adjacency (weight) matrix

$$
W_{ij} = \text{amount of the relationship } i \to j, \qquad W_{ij} = 0 \text{ if there is no edge.}
$$

The direction is the natural sentence of the relationship ("$i$ lends to $j$", "$i$ supplies $j$"). For the
credit channel this gives the **exposure matrix** $A_{ij}$ = what creditor $i$ loses if obligor $j$ defaults,
and losses travel *against* the arrow, from $j$ back to $i$. Writing the convention down once matters: half
the confusion in this literature comes from papers that use $A^\top$ without saying so.

Basic statistics, all one line of linear algebra:

| quantity | formula | meaning in a credit network |
|---|---|---|
| out-strength | $s^{out}_i = \sum_j W_{ij}$ | total interbank assets of $i$ |
| in-strength | $s^{in}_j = \sum_i W_{ij}$ | total interbank liabilities of $j$ |
| density | $\#\{W_{ij} > 0\} / n(n-1)$ | share of possible links present |
| reciprocity | $\#\{W_{ij}>0, W_{ji}>0\} / \#\{W_{ij}>0\}$ | mutual lending |

## 1.2 Components: who can reach whom

**Strongly connected components** (SCCs) are maximal sets where every node reaches every other along directed
paths. Tarjan's algorithm finds them in one depth-first search: each node gets a discovery index and a
*low-link* (the smallest index reachable through its DFS subtree plus one back edge to a node still on the
stack). When a node's low-link equals its own index it is the root of an SCC, and popping the stack down to it
returns the component. Cost $O(n + m)$. Our implementation is iterative, so a 5,000-node chain does not hit
Python's recursion limit (tested).

**Bow-tie.** Around the largest SCC (the core) the rest of the graph splits into IN (can reach the core),
OUT (reachable from the core) and the rest. Because losses travel against the lending arrow, a default in
OUT can still hit the core's creditors; a default in IN cannot reach the core through credit losses.

**Weak components** ignore direction and use union-find with path halving and union by size — the same data
structure that makes percolation fast (chapter 4).

## 1.3 Paths and exposure through intermediaries

Let $\Lambda_{ij} = A_{ij}/E_i$ be the fraction of $i$'s equity lost if $j$ loses everything (the *leverage
matrix*). A chain $i \to k \to j$ transmits $\Lambda_{ik}\Lambda_{kj}$ to first order, so the **strongest path**
maximises a product:

$$
\max_{\text{paths}} \prod_{(a,b)} \Lambda_{ab} \iff \min_{\text{paths}} \sum_{(a,b)} -\log \Lambda_{ab},
$$

a shortest-path problem with non-negative costs when $\Lambda \le 1$, solved by Dijkstra's algorithm.

Summing over *all* walks instead of the best one gives the Neumann series

$$
\sum_{k\ge 1} \Lambda^k = (I - \Lambda)^{-1} - I \qquad \text{if } \rho(\Lambda) < 1,
$$

where $\rho$ is the spectral radius. The first term is direct exposure, the rest is indirect.
`walk_decomposition` returns the partial sums so you can watch the series converge — or explode when
$\rho(\Lambda) \ge 1$, which is exactly the instability condition of linear DebtRank (chapter 6). On a DAG every
walk is a simple path, so path enumeration must reproduce the closed form exactly (a test).

## 1.4 Centrality

Each measure answers a different question, so it matters which way importance flows.

**Degree / strength** — the local answer: how much does the network owe this node, or this node owe the network.

**Eigenvector centrality.** A node is important if important nodes point to it:
$x_i = \frac{1}{\lambda}\sum_j W_{ji}\, x_j$, i.e. $W^\top x = \lambda x$. By Perron-Frobenius, a non-negative
irreducible matrix has a unique positive eigenvector for its largest eigenvalue. We find it by power iteration
on $W^\top + I$: power iteration converges at rate $|\lambda_2/\lambda_1|$, and a periodic graph (a directed
cycle) has several eigenvalues on the circle $|\lambda| = \lambda_1$, so plain iteration oscillates forever.
Adding $I$ shifts every eigenvalue by one, separating the Perron root without changing eigenvectors.

**Katz-Bonacich.** Count walks of every length ending at $i$, discounted by $\alpha$ per step:

$$
x = \beta \mathbf{1} + \alpha W^\top \beta\mathbf{1} + \alpha^2 (W^\top)^2 \beta \mathbf{1} + \dots = (I - \alpha W^\top)^{-1}\beta\mathbf{1}.
$$

The series converges only for $\alpha < 1/\rho(W)$; beyond it the "centrality" is meaningless, so the code
refuses. Katz is the linear-algebra cousin of DebtRank: both sum discounted walks.

**PageRank.** A random surfer follows out-edges in proportion to weight and teleports with probability $1-d$.
Rather than iterate, we solve the stationary condition exactly: $(I - dP^\top)x = (1-d)v$, which is strictly
diagonally dominant for $d < 1$ (hence invertible). Dangling nodes (no out-edges) teleport.

**HITS.** Authorities are pointed to by good hubs, hubs point to good authorities: $a \propto W^\top h$,
$h \propto W a$, so $a$ is the top eigenvector of $W^\top W$ — the top right singular vector of $W$. One SVD.

**Betweenness (Brandes 2001).** The share of shortest paths between other pairs that pass through a node.
For each source $s$: count shortest paths $\sigma_{st}$ with BFS (or Dijkstra), then accumulate dependencies
backwards, $\delta_s(v) = \sum_{w: v \in P_s(w)} \frac{\sigma_{sv}}{\sigma_{sw}}(1 + \delta_s(w))$. Cost $O(nm)$
instead of the naive $O(n^3)$.

**Closeness** uses inward distances (how easily others reach the node) with the Wasserman-Faust correction for
disconnected graphs.

All of these match networkx to $10^{-8}$ or better on random graphs (`tests/test_graph.py`).

## 1.5 Assumptions and limits

* A weighted adjacency matrix assumes relationships are additive and independent. Netting agreements,
  collateral and seniority break additivity; the engine handles some of these explicitly (LGD, compression).
* Centrality is descriptive. Whether it *predicts* contagion is an empirical question — answered in
  `docs/REPORT.md` (synthetic study S3 and pre-registered studies A-B), with a mostly negative answer
  beyond the simplest measure (in-strength).
