# 8. Reconstructing networks from partial data

Code: `src/fcsim/reconstruct.py` · Tests: `tests/test_credit_reconstruct.py` · Study: `results/FCS-D-bis-reconstruction`

## 8.1 The problem

Supervisors and researchers usually see each institution's **total** interbank assets $a_i$ (row sums) and
liabilities $l_j$ (column sums), not the bilateral matrix $X$. Contagion depends on the bilateral detail, so
the matrix must be guessed. How wrong can the guess be?

## 8.2 Maximum entropy (RAS / iterative proportional fitting)

Among all matrices with the right margins (and zero diagonal), pick the one closest to the "uninformed" prior
$X^0_{ij} = a_i l_j / W$ in Kullback-Leibler divergence. The solution has the form $X_{ij} = r_i X^0_{ij} c_j$
(Lagrange multipliers for the row and column constraints), and RAS finds $r, c$ by alternately rescaling rows to
match $a$ and columns to match $l$. Each step is a projection that reduces the divergence, so it converges
whenever a solution with the required zeros exists.

Maximum entropy spreads every bank's lending over everyone: the most diversified network compatible with the
data. Diversification dilutes single-name losses, so the literature expected it to **understate** contagion.

## 8.3 Minimum density

The opposite extreme: as few links as possible. Our greedy version books the smaller of the largest remaining
lender's assets and the largest remaining borrower's liabilities, repeatedly (at most $2n - 1$ links). When the
only unallocated mass would be a bank lending to itself, it is re-routed through an existing link
$k \to m$: $k\to m$ loses $x$, $i \to m$ and $k \to i$ gain $x$ — all margins still hold (a case the tests
cover after it showed up on random inputs). Concentrated exposures: expected to **overstate** contagion.

## 8.4 Fitness / degree-corrected gravity ensemble (Cimini et al. 2015)

Links appear with probability $p_{ij} = \frac{z\,x_i y_j}{1 + z\,x_i y_j}$, where the "fitnesses" are the
margin shares $x_i = a_i/W$, $y_j = l_j/W$ and $z$ is set (by bisection on $\log z$) so that the expected number
of links matches a target. Present links carry $w_{ij} = W x_i y_j / p_{ij}$, which keeps the *expected* weight
equal to the gravity value $W x_i y_j$. Sampling many networks gives an ensemble, and contagion statistics are
averaged over it.

## 8.5 What the real data say (BIS, 86 quarters, pre-registered)

The BIS consolidated banking statistics give the *true* bilateral claims among reporting banking systems, so
we can hide them, reconstruct from margins, and compare:

* maximum entropy understates the number of defaults per single-node trigger in **86 of 86** quarters;
* minimum density overstates it in **86 of 86** — by far more (+4.4 defaults on average vs −0.2);
* the fitness ensemble, contrary to the hypothesis, is **worse** than maximum entropy at DebtRank in every quarter
  (sparse random draws put large exposures in the wrong places, and averaging does not undo that);
* rankings are robust: maximum-entropy DebtRank matches the true ranking with median Spearman 0.99.

Practical reading: if you only have margins, maximum entropy gets the *ranking* of systemic importance right and
the *level* of contagion slightly too low; minimum density is a severe upper bound, not an estimate.

## 8.6 Limits

* Country-level banking systems are large and diversified; bank-level networks are sparser, where reconstruction
  errors are known to be larger.
* The density target of the fitness model uses the true link count (an oracle); with last year's count instead
  the results are similar (reported in the study's table).
