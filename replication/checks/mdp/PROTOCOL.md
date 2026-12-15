# Does feedback help beyond a best fixed allocation?

The target is V3's known-dynamics comparison for a fixed reflected pair. The three questions are whether between-episode feedback improves on the exact best allocation, how much is lost by myopic selection, and whether ignoring the observed intermediate state changes the answer. The main descriptive comparison uses eight resets, the largest common horizon. All smaller horizons and cap 1 up to twelve resets are retained. The shared-minimizer diagnostic below was developed after seeing the pattern across horizons.

## Reproduce

Run Python 3.10 or later with the standard library. No accelerator, internet or local input is needed.

~~~sh
python exact_mdp.py --out results
python feedback_test.py --out results
~~~

The first command writes all transition probabilities as integer counts in design.json. It writes risk numerators over a common denominator in risks.csv, numerical group summaries in summary.csv, and file digests, exclusions and checks in checks.json. Use Python integers to read the numerators. Spreadsheet programs can round these values. A smoke run adds --smoke and uses a different directory. The second command independently tests a structural prediction directly from the transition tables.

## Model and experimental units

An unknown sign persists over independent resets. A first action $a$ is followed by an observed state $s \sim \mathrm{Bernoulli}(q_a/12)$. A second action $b_s$ selects a probability vector $w_{a,s,b_s}/48$ over four observed terminal rows $j=0,\ldots,3$. The state retains the first action. A legal plan $(a,b_0,b_1)$ satisfies $a+\max(b_0,b_1)\le k$. There are five such plans at cap one and eight at cap two. Both fixed and adaptive designs can condition on the observed state inside each reset.

Under the positive hypothesis a terminal bit has success probability $p_j=u^{2j}/(u^{2j}+v^{2j})$, reflected to $1-p_j$ under the negative hypothesis. The three ratios $u/v$ are 5/4, 3/2 and 2. No row reveals the sign perfectly. The contrast is the mean under always taking action one minus that under always taking zero. Its sign under the positive hypothesis is known from the model, so recovering the hypothesis recovers the ranking, including when the contrast is negative. A zero gap would be excluded and logged. None occurred. The all-one policy remains the estimand even when it cannot be deployed under cap one.

The 32 simplex trees use random positive integer compositions of 48. The 32 tradeoff trees explicitly contrast frequent weak measurements and rare strong measurements, randomly swapping the action labels at each branch. All states and rows have positive probability. The two families answer different questions. The latter overrepresents information tradeoffs by construction. Signal levels and horizons reuse the same trees. Error probabilities are exact for each specified environment. Summaries have no trajectory sampling uncertainty but depend on the finite tree selection. Treat each tree as the independent unit for any further resampling.

## Exact estimator and baselines

Write $r=u/v$, let $d_{ej}$ be the row probability of plan $e$ and measure the log likelihood ratio in units of $2\log r$. Define the positive linear operator

$$
(T_e F)(s)=\sum_{j=0}^3 d_{ej}\sqrt{p_j(1-p_j)}[F(s+j)+F(s-j)].
$$

At the terminal decision $F_0(s)=r^{-|s|}$. Recursing $F_h=\min_e T_e F_{h-1}$ gives the optimal equal-prior error $F_n(0)/2$. This follows from $\min(A,B)=\sqrt{AB}\exp(-|\log(A/B)|/2)$ for path likelihoods. Reflection and fair decision ties equalize the two sign errors, giving the minimax risk. For bounded rewards with the same conditional means, a private uniform threshold converts a reward to a bit. Bernoulli rewards provide the matching lower bound.

The implementation uses integer kernel entries after clearing a shared denominator and stores nonnegative scores by even symmetry. Products of fixed operators commute because they are sums of translations. Enumerating every plan multiset therefore includes every fixed design. Randomization independent of outcomes cannot improve the best Bayes risk. The single-plan baseline minimizes risk over repeated plans. The affinity baseline repeats the plan with the smallest Hellinger affinity. Myopic selection minimizes one-step terminal error at the current score, breaking ties by affinity then plan index. Two open-loop controls constrain $b_0=b_1$ and optimize across resets either adaptively or in advance.

Every row is checked for allocation counts and risk inequalities. Both caps are checked for monotonicity at shared horizons. At two resets the program independently enumerates prefix, row and bit likelihoods for the first tree of each family, signal and cap, giving 12 checks of both optimal risks.

## Why the strict-gain count is constant after two resets

**Lemma for this support pattern.** Suppose every plan has positive mass at the neutral row and at every magnitude $1,\ldots,J$ on the same reflected log-likelihood lattice. Between-episode feedback strictly improves on every fixed design for every $n\ge2$ if and only if the one-step optimal plan sets at scores $0,\ldots,J-1$ have empty intersection.

For score $s\ge0$, posterior odds are $\rho=r^{2s}$. The conditional one-step Bayes error of plan $e$ is

$$
\frac{1-\sum_{j>s} d_{ej}\{p_j-\rho(1-p_j)\}}{1+\rho}.
$$

All plans tie for $s\ge J$. Negative scores mirror positive ones. If $e^*$ minimizes at all tested scores, then $T_{e^*}F_0\le T_e F_0$ pointwise. Applying $(T_{e^*})^{h-1}$ preserves the inequality and commutes with $T_e$. Bellman induction thus proves that repeating $e^*$ is optimal at every horizon. Conversely, the last plan of an optimal fixed sequence is strictly suboptimal at some tested score if the intersection is empty. That score has positive probability after $n-1$ observations by taking $n-2$ neutral steps followed by the desired score. Improving the final choice there and at its reflected score strictly reduces the error. This proof requires the stated support assumption for reachability.

## Local run and interpretation

Across 384 tree, signal and cap combinations, the structural check agreed with all 3,840 exact risks, including 1,847 strict inequalities. No best-affinity ties occurred at the shared eight-reset horizon. The table pools the three signal settings within each of 64 trees.

| Eight resets | Strict vs fixed | Mean relative reduction | Median relative reduction | Mean absolute reduction |
|---|---:|---:|---:|---:|
| Cap 1 | 103/192 | 2.475% | 0.151% | 0.0663 percentage points |
| Cap 2 | 102/192 | 2.105% | 0.114% | 0.0325 percentage points |

At cap one the mean relative reduction was 0.662% in simplex trees and 4.289% in tradeoff trees. The optimum fixed mixture beat every repeated plan in 34/192 cap-one cases and 27/192 cap-two cases. Comparing only with repeated plans would overstate the value of feedback. The small medians also matter. A strict improvement can have little practical value. These results concern a known reflected pair, conditional on the chosen trees. They do not establish a new asymptotic exponent, arbitrary unknown-dynamics performance or real-world intervention effects.

