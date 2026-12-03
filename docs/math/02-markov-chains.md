# 2. Markov chains, absorbing chains and rating migration

Code: `src/fcsim/markov.py`, `src/fcsim/models/infectious.py` · Tests: `tests/test_markov.py`,
`tests/test_models.py`, `tests/test_credit_reconstruct.py`

## 2.1 Discrete-time chains

A row-stochastic matrix $P$ ($P_{ij} \ge 0$, $\sum_j P_{ij} = 1$) gives $\Pr(X_{t+1} = j \mid X_t = i)$. The
distribution after $n$ steps is $\pi_n = \pi_0 P^n$; we compute $P^n$ by binary exponentiation
($O(\log n)$ products).

**Stationary distribution.** $\pi P = \pi$, $\sum_i \pi_i = 1$. The system $(P^\top - I)\pi = 0$ has rank
$n-1$ for an irreducible chain, so we replace one equation with the normalisation and solve. Cross-checks:
the left eigenvector for eigenvalue 1, and power iteration (which converges at rate $|\lambda_2|$).
Known answer used in the tests: the two-state chain with switching probabilities $p, q$ has
$\pi = (q, p)/(p + q)$.

**Communicating classes** are the strongly connected components of the support graph; a class is closed if no
probability leaves it. In a finite chain closed classes are recurrent, the rest transient.

## 2.2 Absorbing chains: where does the process end up, and when?

Order states so that the absorbing ones come last:

$$
P = \begin{pmatrix} Q & R \\ 0 & I \end{pmatrix}.
$$

Starting in transient state $i$, the expected number of visits to transient $j$ is
$\sum_{k\ge0} (Q^k)_{ij}$. Every transient state eventually leaks into an absorbing one, so $Q^k \to 0$ and the
series is the **fundamental matrix**

$$
N = (I - Q)^{-1}.
$$

Everything follows from $N$:

* expected steps to absorption $t = N\mathbf 1$,
* variance of that time $(2N - I)t - t \circ t$,
* absorption probabilities $B = NR$ (condition on the last transient state visited).

Numerically we never form the inverse to get $t$ and $B$: we solve $(I - Q)t = \mathbf 1$ and $(I-Q)B = R$,
which is better conditioned.

**Known answer: gambler's ruin.** On $\{0, \dots, N\}$ with step up probability $p$ and $r = q/p$:
$\Pr(\text{reach } N \mid i) = (1 - r^i)/(1 - r^N)$ and $E[T_i] = \frac{i}{q-p} - \frac{N}{q-p}\frac{1-r^i}{1-r^N}$
($i(N-i)$ when $p = 1/2$). The tests check both, plus the variance against 20,000 simulated walks.

## 2.3 Continuous time: generators and the matrix exponential

A generator $G$ has non-negative off-diagonals and zero row sums; $P(t) = e^{Gt}$. We compute
$e^{A}$ by **scaling and squaring with a Padé approximant**: choose $s$ so that $\|A/2^s\|_1 \le 0.5$,
approximate $e^{X} \approx D(X)^{-1}N(X)$ with the diagonal $[8/8]$ Padé pair
$N(X) = \sum_k c_k X^k$, $D(X) = \sum_k c_k (-X)^k$, $c_k = \frac{(2q-k)!\,q!}{(2q)!\,k!\,(q-k)!}$, then square
$s$ times. We avoid eigen-decomposition on purpose: rating generators are non-normal, and
$V e^{\Lambda} V^{-1}$ loses accuracy when $V$ is ill-conditioned. Matches `scipy.linalg.expm` to $10^{-10}$
relative error from tiny to large norms.

**The logarithm and the embedding problem.** Given an observed one-year matrix $P$, is there a valid generator
$G$ with $e^{G} = P$? Near the identity, the Mercator series $\log(I + X) = X - X^2/2 + X^3/3 - \dots$ with
$X = P - I$ converges. For multi-year matrices (diagonal far from 1) we use **inverse scaling and squaring**:
take Denman-Beavers square roots ($Y_{k+1} = (Y_k + Z_k^{-1})/2$, $Z_{k+1} = (Z_k + Y_k^{-1})/2$) until the
matrix is close to $I$, apply the series, and multiply by $2^s$. The result may have negative off-diagonals
(not a valid generator). Israel, Rosenthal & Wei (2001) zero them and restore zero row sums.

**What the real data show (S&P Form NRSRO Exhibit 1, the public filing).**

1. In the 2025 one-year cohort all four AAA issuers stayed AAA, so AAA looks absorbing: the empirical
   one-year matrix has *two* closed classes and the fundamental-matrix analysis is ill-posed. One year of data
   is not enough to estimate rare transitions.
2. The ten-year cohort (2015-2025) has a **negative eigenvalue** (no CCC/C issuer was still CCC/C after ten
   years). A matrix with a negative real eigenvalue has no real logarithm, so *no* valid one-year generator
   reproduces it — the embedding problem in its plainest form. It also breaks the square-root step: the
   Denman-Beavers iteration has no real principal root to converge to and wanders (in an early version its last
   iterate was returned, which gave different answers on different machines; it now raises an error). The fix
   is to take the real part of the principal logarithm, $\mathrm{Re}\log P = V\,\mathrm{diag}(\ln|\lambda_k|)\,V^{-1}$
   for real eigenvectors: reflect the negative eigenvalue to $|\lambda|$, then take the logarithm as above and
   apply the IRW fix (`fcsim.markov.reflect_negative_eigenvalues`, `annualise_transition`). The regularised
   generator reproduces the cohort's ten-year default rates to within 2.6 percentage points (largest gap: BB),
   the same as `scipy.linalg.logm` followed by the real part.

## 2.4 An exactly solvable contagion chain

Let node $i$ default at intensity $\lambda_i(S) = \lambda_i^0 + \sum_{j\in S}\beta_{ji}$ while the set $S$ of
defaulted nodes holds (infectious defaults, Davis & Lo 2001). Defaults are permanent, so the process is a
continuous-time Markov chain on the $2^n$ subsets of nodes, with the full set absorbing. For $n \le 10$ we can
build the $2^n \times 2^n$ generator and get the **exact** distribution at $T$ from $e^{GT}$. This is the
known answer against which we check:

* **Gillespie simulation** — wait $\text{Exp}(\sum_i \lambda_i(S))$, pick the next defaulter in proportion to
  its intensity (agrees with the exact distribution within Monte Carlo error);
* **mean-field approximation** — $\dot p_i = (1 - p_i)(\lambda^0_i + \sum_j \beta_{ji}p_j)$, which treats
  defaults as independent. It is exact without contagion and visibly biased with it, because contagion makes
  defaults cluster.

## 2.5 Assumptions and limits

* Markov: the future depends only on the current state. Rating data show momentum (downgrades follow
  downgrades), which a first-order chain cannot capture.
* Time-homogeneity: one matrix for all years; default rates are strongly cyclical.
* Cohort noise: small cohorts give zero cells, which become structural zeros in $P^n$.
