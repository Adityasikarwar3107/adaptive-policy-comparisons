# Production protocol

## Analysis plan for A and B

These are finite-horizon, known-model experiments with independent resets. Each episode has an observed row and a terminal binary reward. A single hidden sign persists across resets. The decision is which policy has higher mean. Reflection gives equal directional risk for the likelihood decision with fair ties. The primary quantity is
\[
G_n=n^{-1/3}\log(R^{\rm fixed}_n/R^{\rm adaptive}_n).
\]
Report log risks, the unscaled log ratio and the relative reduction as well. For tiny absolute risks, a large ratio alone can mislead.

**A.** Channel 1 gives a sign bit with half log-likelihood increment of magnitude \(h\). Channel 2 flags with probability \(q_2\), otherwise gives no information. A flag is exact at \(L=0\), a sentinel for a disjoint observation. For finite \(L>0\), it flips with probability \(1/(1+\exp(2Lh))\). Compare equal affinity, frozen flag probability \(1-\operatorname{sech}h\), and relative perturbations to the flag probability needed for equality. The frozen and retuned finite-error controls distinguish imperfect evidence from loss of equal affinity. The main panel has 184 configurations, eight step sizes including \(\log 2\), six confirmation strengths including exact, and relative perturbations of ±1% plus the two controls where distinct. The supplemental grid adds 2,819 configurations including offsets down to ±0.001%. Predictions concern each fixed model as \(n\) grows. A finite nonzero gain for an imperfect channel alone does not refute the asymptotic claim. The primary V3 replication uses \(h=\log 2\), perfect flags and equal affinity. Its limiting reference is \((3\pi^2h^2/8)^{1/3}\).

**B.** Set \(q_1\) to 0.1, 0.3 or 0.48 in the core panel. Match channel 2's affinity to channel 1's. Add a third action revealing the sign with probability \(1-A\), otherwise neutral. Compare the full set, both imperfect actions alone, short plus perfect, and long plus perfect. All have the same leading affinity. Use each action set's own best fixed design. The core has 144 configurations and the supplemental grid adds 4,014. Compare scaled log gains to the variance prediction for that set, \( (3\pi^2\max_i \sigma_i^2/8)^{1/3}\) when a tied perfect action is present, with \(\sigma_i^2=p_i(k_i h)^2\). The two-imperfect-action control has zero predicted limiting scaled gain. Sweep cells and multiple horizons are related deterministic evaluations.

**Coverage rule.** The core runs to 131,072 resets before a longer check to 524,288. The supplemental sweep targets 262,144 resets. Later depth checks, including up to 2,097,152 resets on the core, are conditional on time. The supplemental order is fixed by seed 404241. Count each configuration and horizon once. A repeat at greater spatial width assesses numerical stability. The code retains a last partial batch only at saved horizons. Present coverage by stage and compare like-for-like panels. Do not extrapolate a partial sweep to the whole grid. Every elapsed-time cutoff is recorded as *time_budget*. It can coexist with a successful Kaggle commit. A forced platform abort can still prevent export.

### Bellman recursion and truncation

Write \(a_i=1-q_i+q_i\operatorname{sech}(k_i h)\), \(A=\min_i a_i\) and \(p_i=q_i\operatorname{sech}(k_i h)/a_i\). At a perfect flag use \(a_i=1-q_i,\ p_i=0\). The tilted evidence steps are zero or symmetric \(\pm k_i\). Divide risk by \(A^n/2\) and initialize \(V_0(j)=e^{-h|j|}\). Recurse by
\[
V_{m+1}(j)=\min_i\frac{a_i}{A}
\left[(1-p_i)V_m(j)+\frac{p_i}{2}\{V_m(j+k_i)+V_m(|j-k_i|)\}\right].
\]
A tied perfect reveal gives the identity operator. All update coefficients are nonnegative. In every action set a unit-row-sum action exists, giving the invariant \(0\le V\le1\). Assign outer-grid values zero and one in parallel to bracket spatial truncation. This controls missing states, not floating point roundoff. Exclude relative width above \(10^{-7}\) from claims. Inspect dominance failures above \(10^{-7}\) and repeat log differences above \(2\times10^{-7}\). Report numerical ties as such. There are no Monte Carlo standard errors for deterministic recursions.

### Why the fixed benchmark searches all allocations

The fixed kernels commute. For a schedule with \(k\) uses of the first action and \(n-k\) of the second, the normalized error is the product of affinity ratios times the expectation of \(e^{-h|S|}\) under their independent symmetric tilted increments. Randomizing independent of observations cannot lower the minimum. The Poisson kernel
\[
K_h(\theta)=\frac{\sinh h}{\cosh h-\cos\theta}
\]
has Fourier coefficients \(e^{-h|j|}\). Averaging it against powers of \(\phi_i(\theta)=1-p_i+p_i\cos(k_i\theta)\) computes that expectation. For B both symbols are nonnegative and at most one. Replacing a tied perfect action by either remaining action can only decrease the integral. The two-action optimization thus covers the full three-action fixed design. With just one informative action and an exact action, use only the informative one. For A, \(k_2\) is even or the second symbol is one. Folding at \(\pi/2\) replaces \(K_h\) by \(K_h(\theta)+(-1)^k K_h(\pi-\theta)\), nonnegative on the folded interval. In each parity the result is a positive mixture of exponentials in the count. Log convexity permits a binary search among neighboring counts per parity. Compare both parities including endpoints. Equal minima need not have a unique optimizer.

A periodic grid with \(P\) points adds aliases. For \(|S|<P/2\) the absolute excess is at most \(2e^{-hP/2}/(1-e^{-hP})\). On the complement use the bound \(1+2e^{-hP}/(1-e^{-hP})\) on the periodized kernel. The selected radius uses Bernstein's inequality for the sum of independent centered increments, with variance at most \(n\max_i p_i k_i^2\) and magnitude at most \(\max_i k_i\). Its tail probability is at most \(2e^{-44}\). These bounds concern the expectation before restoring affinity ratios. Direct observation-law convolution on short horizons and a doubled Fourier grid on selected cells test implementation and numerical precision. All values labeled *log_fixed* are normalized by the same \(A^n/2\) as the corresponding dynamic program.

### Budget stress test

The independent budget program evaluates 492 combinations of gap, interaction tolerance, episode count and exceptional-visit budget. It includes allocations straddling the transition in Theorem 4 and 24 additional rare-exception cases. For each main setting it calculates error for eight named worlds, the proposed design and five controls. The controls are equal votes on the proposed design, restricted-only, matched endpoints, endpoint sample means and uniformly randomized ordinary visits. All respect the same ceiling. Some use fewer exceptions or abstain from using excess samples. Compare at equal permitted cost and report actual sample use.

After conditioning on one binomial count, the other contributes a binomial tail plus half the tie mass. The code sums in log space. The stress search fixes \(x_a\) and takes \(x_d=x_a+g,\ x_b=x_c=x_a+2t\). These choices simultaneously minimize both correct-oriented vote probabilities at that baseline because \(x_d-x_a\ge g\) and \(x_b+x_c-2x_a\ge4t\). It scans the feasible interval then refines the best sampled bracket. This produces a numerical lower estimate of the proposed design's worst risk. It does not certify a global maximum. The original hard pair and all named perturbations remain separately visible. Compare the hard risk and stress result with the exponent and prefactor, retaining logarithms for rare events.
