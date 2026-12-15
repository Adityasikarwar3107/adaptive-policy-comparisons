# Finite-horizon check of Theorem 7

This study asks whether an explicit adaptive rule beats **every randomized
fixed schedule** at finite horizons. It compares four classes that share the
same least favourable pair for the leading exponent. The computations are
deterministic and use only Python, NumPy and SciPy.

    python modulus.py --smoke
    python modulus.py --run --out fresh_directory

The second command includes the small tests. Choose a new output directory
for each run. The manifest records versions and SHA-256 hashes.

The local **verified** directory contains the run for this script.
**local_01** is a preliminary run using the weaker fixed lower bound.
Use **verified** for reporting. The local sensitivity.csv repeats the
56 selected-rule envelopes with `bracket(..., rtol=.0002)`. The largest
ratio of original to refined upper bounds was 1.001800.

## Design

Use the reflected experiment in Supplementary Note 9 with \(A=.8\) and
\(t_0=.3\). Under the positive sign, N produces a bit with probability
\(.5+x\) of success. E reveals the correct sign with probability \(1-A\)
and otherwise produces a flagged weak bit with success probability
\(.5+\tau\). The negative sign complements all bits. Each episode is
independent given the parameters and chosen plan. Take
\(0\le\tau\le.1\) and \(t_0-\omega(\tau)\le x\le t_0\).
With \(u=\tau/.1\), use \(\omega=.09u^\gamma\) for
\(\gamma=1,1/2,1/4\) and \(\omega=.18/(2-\log u)\) extended by zero at
the origin. All four functions are increasing and concave. The smallest
ranking margin is \(.21-.1-.8(.1)=.03\).

Run \(n=2^{12},2^{14},\ldots,2^{24}\). Solve
\(B^2\omega(\sqrt{B/n})=1\) by bisection and set \(w=\omega(n^{-1/2})\).
These quantities determine the candidate schedules. No rates are fitted.
Report all risks divided by \(A^n\) to avoid underflow. Add the natural log
of a scaled risk to the column **log_A_to_n** to recover its log probability.

## Feasible rules and continuous uncertainty

Every reveal overrides the vote. Ties are fair. Reflection gives equal
errors at paired signs. Let \(r=n-m\) and \(L\sim\mathrm{Bin}(r,.5+\tau)\).

* **Fixed.** Use \(m=\max(1,\lfloor c/w\rfloor)\) N episodes and \(r\) E
  episodes. Weight N votes by \(M=\mathrm{round}(\log(2)\sqrt n/K)\) and
  weak votes by one. Given \(i\) N successes, average the strict and weak
  binomial tails at \(2L=r-M(2i-m)\). Average over the N count and multiply
  by \(A^{-m}\). Search \(c\in\{.04,.10,.18,.30\}\) and
  \(K\in\{.25,.50,.80,1.20\}\).
* **Adaptive.** Reserve \(m=\max(1,\lfloor cB^3\rfloor)\) episodes after
  an E pilot of length \(r\). If \(|L/r-.5|\ge d=k\sqrt{B/n}\), continue
  E and keep the pilot vote. Otherwise discard the weak pilot bits and
  use the reference stopping rule. Search \(c\in\{.008,.025,.05,.09\}\)
  and \(k\in\{.20,.35,.50,.75,1\}\).

Write \(\rho(z)=\sqrt{1-4z^2}\) and \(h(z)=\operatorname{atanh}(2z)\).
In units of \(h(t_0)=\log 2\), the reference stopping payoff is
\(V_0(j)=2^{-|j|}\). Compare it at each step with the average of the two
neighbouring previous values, taking the smaller and stopping on ties.
Stopping switches all remaining episodes to E and ignores their weak bits.
A forward pass gives the joint law of stop time \(T\) and absolute score
\(|W_T|\) under fair N bits. The grid checks the neighbour of its outer
edge at every step. Beyond this point the stopping payoff is convex and
the stop region persists by induction.

The scaled continuation error is
\[
C_m(x)=\tfrac12 E\left[(\rho(x)/A)^T e^{-h(x)|W_T|}\right].
\]
Symmetry pairs opposite terminal scores. The full scaled error is
\(\Pr(L/r\le .5-d)+\Pr(|L/r-.5|<d)C_m(x)\).
Both probabilities decrease with \(\tau\) by the binomial tail derivative
and symmetry of the central interval. The continuation error decreases
with \(x\). For the fixed vote, coupling each bit proves both monotonicities.

Select the smallest sampled maximum per family over the deterministic
grid in the script. Record every candidate in **modulus_rule_grid.csv**.
For each selected rule, bound the error throughout \([a,b]\) by evaluating
at \((\tau,x)=(a,t_0-\omega(b))\). The corner can be infeasible but dominates
the whole interval. Bisect active intervals until the largest upper bound
is within 0.2% of a feasible boundary witness. This covers the entire class
even if the coarse grid selected a suboptimal schedule.

## Lower bounds against unrestricted policies

For each candidate pair use \(x=t_0-\omega(\tau)\) and an equal sign prior.
For any fixed count \(m\) the scaled Bayes error is
\[
\tfrac12 \rho(\tau)^n e^{m\lambda}
 E e^{-|h(x) W_m+h(\tau) W'_{n-m}|},
\quad \lambda=\log\{\rho(x)/(A\rho(\tau))\},
\]
where the walks are fair and independent. Conditional on \(W_m=j\),
Jensen's inequality and the second moment bound give the lower factor
\(\exp[-\sqrt{h(x)^2j^2+(n-m)h(\tau)^2}]\).
Retain the exact probabilities for \(|j|\le31\), discarding positive
terms outside. For each parity, a retained atom has mass ratio
\[
\frac{p_{m+2}(j)}{p_m(j)}
=\frac{(m+1)(m+2)}{(m+2)^2-j^2}\ge\frac{m+1}{m+2}.
\]
The conditional lower factor increases with \(m\). Thus once
\(m+1\ge1/(e^{2\lambda}-1)\) each parity is nondecreasing. Scan both
parities through that point, then maximize the minimum over 49 logarithmically
spaced \(\tau\sqrt n\in[.05,.8]\). Each pair is common to all counts, so
the bound survives arbitrary mixtures over schedules. **fixed_crude_lb**
also records the weaker check obtained by keeping the central mass bound
\(1/\sqrt{2(m+1)}\) and applying Jensen separately to the weak sum.

For any adaptive policy the fair tilted step is symmetric, of magnitude
\(h(x)\) or \(h(\tau)\). Use the potential
\(\cos(\pi s/(2D))\) on \(|s|\le D\), zero elsewhere, with \(D\ge1\).
The steps are smaller than \(D\), so truncation at the boundary can only
increase the average cosine inside the support. Outside it the comparison
is immediate. The terminal loss dominates this potential times \(e^{-D}\).
Iteration gives a scaled lower bound
\[
\tfrac12 e^{-D}\min\left\{
\tfrac{\rho(x)}{A}\cos(\pi h(x)/(2D)),
\rho(\tau)\cos(\pi h(\tau)/(2D))\right\}^n.
\]
Maximizing over the finite grid of radii and pairs preserves validity.

## Reading the output

In **modulus_bounds.csv**, the **lb** and **ub** columns bracket each minimax
risk. A **witness** bounds only the selected rule's worst error from below.
The two upper bounds describe feasible rules. To establish a minimax
separation use **guaranteed_ratio_lower**, the larger of one and the fixed
lower bound divided by the adaptive upper bound. An entry of one leaves the
question open. **ratio_upper** bounds the other direction. The quotient
**fixed_ub_over_adaptive_ub** compares the selected upper bounds only.

The tests compare both rule formulas to explicit trees at 108 settings
and check the parity cutoff and Jensen inequality at 18 settings. The
calculations use double precision without directed rounding. The 0.2%
tolerance concerns the continuum search alone. These finite examples
cannot establish the asymptotic orders or external validity.
