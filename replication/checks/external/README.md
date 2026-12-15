# Can four observed offers predict a fifth?

A secondary empirical check of the V3 policy comparison uses actual response counts from a different randomized field experiment. It isolates one question. If we know the baseline and the three single-factor changes, how close is the proxy to the response change measured when all three factors change together?

The three factors appeared **simultaneously in one mailing**. The experiment can test extrapolation across combinations, including failure of the proposed structural equalities. It supplies no evidence about temporal ordering, feedback, adaptive assignment, long-horizon dynamics or identification in arbitrary MDPs. This analysis is exploratory and has no external preregistration.

## Reproduce

Run in this directory with Python and NumPy. Each output directory must be new. The default run needs neither a network nor donor-level data. The smoke run uses the same observed counts and fewer resamples. Use the production run for reporting.

```sh
python -B external.py --mode smoke --out check_run
python -B external.py --mode production --out full_run
```

To check the extraction independently, add pandas and use one of these commands. The first downloads a SHA-256-pinned public copy in memory. The second reads a local copy of the identical file. An unrecognized digest, an unexpected assignment code, a missing value, a mismatch in cohort totals or a discrepancy in **any** of the 36 cells aborts the analysis.

```sh
python -B external.py --mode production --verify-source --out verified_run
python -B external.py --mode production --input /path/to/karlan_list_2007.dta --out verified_local
```

The optional `python -B check_external.py` also requires SciPy. It compares marginal responses against Tables 2A and 2B in the published paper, checks the 72 confidence endpoints against independent beta quantiles and verifies all 162 mask and ordering combinations by direct array indexing.

## Source, provenance and data minimization

Dean Karlan and John A. List (2007), [Does Price Matter in Charitable Giving? Evidence from a Large-Scale Natural Field Experiment](https://doi.org/10.1257/aer.97.5.1774), *American Economic Review* 97, 1774–1793. See [the published paper, pp. 1777–1782](https://www.povertyactionlab.org/sites/default/files/research-paper/49%20Does%20Price%20Matter%20in%20Charitable%20Giving%20Project.pdf) for randomization, intervention levels, the endpoint and marginal rates.

- [Author's publication list](https://deankarlan.com/) links to [Harvard Dataverse](https://doi.org/10.7910/DVN/27853). Its [DataCite record](https://api.datacite.org/dois/10.7910/DVN/27853) lists CC0 1.0 and open access. The journal links to [openICPSR 113224, version 1](https://doi.org/10.3886/E113224V1). Credit to Karlan and List and the American Economic Association, 2007.
- The Harvard file requested a guestbook response. No guestbook entry was submitted. The **actual numeric extraction** used a [public third-party Stata replication copy](https://raw.githubusercontent.com/rsm-kvootla/ABTest-DonationStrategy-KarlanList/c0e2e8211a57d18239c7017dd57f7f57ef73becd/karlan_list_2007.dta), version `c0e2e8211a57d18239c7017dd57f7f57ef73becd`, 5,367,918 bytes. SHA-256 `7d13b9c4394c567a663c9eed27e1212204b65fe284f64edc772d7f61bdb330b5`. The hash pins this copy alone. The source archive and mirror were not compared byte for byte. No separate licence is inferred for the mirror or its code. The original publication's sample totals and all reported Panel A marginal response rates match this extraction at published precision.
- Only the aggregate counts are embedded. Optional verification selects `treatment`, `ratio`, `size`, `ask` and `gave` and groups the match arm. No donor-level file, covariates, identifiers, affiliations or individual predictions are written. The counts are a transformation of the published study data. The SHA-256 of the 36 × 2 array in little-endian signed 64-bit row order is `09608354db04c3d1b187796f6e16ec3d5c7c5f8551f53350472e165148b1912b`.

## Design and masking

The study mailed 50,083 prior donors. The 16,687 no-match controls lack the three offer factors and are excluded. The remaining 33,396 recipients were randomly assigned matching offers with equal-probability levels on three dimensions. The binary endpoint is giving within one month. The aggregate table has 736 gifts and 925–929 mailings per arm.

| Factor | Assigned levels | Main contrast |
|---|---|---|
| Match ratio | 1:1, 2:1, 3:1 | 1:1 to 3:1 |
| Advertised total grant cap | $25,000, $50,000, $100,000, unstated | $25,000 to $100,000 |
| Example used to explain the match | 1, 1.25, 1.50 times highest prior gift, rounded | 1 to 1.50 |

The example changes the illustration in the match language. All three suggested amounts remain printed on the reply card. An unstated cap is a separate message condition. Its table position has no quantitative meaning.

The main contrast spans the extreme numeric levels in each factor. We also enumerate every pair of levels per factor, producing 3 × 6 × 3 = **54 overlapping cubes** on 36 distinct arms. Bit 0 selects the first level in each chosen pair. Bit 1 selects the second. The main bit order is ratio, cap, example. Each factor takes a turn as the third, privileged coordinate, preserving the other two in table order. This tests sensitivity to the asymmetric formula. There are 162 configurations sharing observations, never 162 independent replications.

For arm response probabilities write a = F000, b = (F100 + F010)/2, c = F001 and d = F111. Within each configuration the four predictions use only 000, 100, 010 and 001. The other four arms are masked. Coefficients are fixed before scoring. The measured target d − a reuses a, so the variance calculation combines coefficients before squaring them.

| Quantity | Probability contrast |
|---|---|
| V3 proxy | b + c − 2a |
| Additive or first order | 2b + c − 3a |
| Privileged factor alone | c − a |
| No change | 0 |
| Direct comparison | d − a |
| Proxy discrepancy | b + c − a − d |

The audit also measures the four candidate equalities F010 = F100, F110 = b, F011 = d and F101 = d. Define I3 = d − F011 − F101 − F110 + F001 + F010 + F100 − a. Substitution gives

> Proxy discrepancy = I3 + (F110 − b) + (F011 − d) + (F101 − d).

This identity holds for arbitrary arm means. The software checks equality coefficient by coefficient. Its success is an algebra check. Empirical support for restrictive dynamics would require more than a small discrepancy.

## Uncertainty and risk

Condition on observed cell sizes. Interpret responses using an independent Bernoulli superpopulation model within each assigned arm, with stable intervention definitions and no interference. Exact arm bounds below rely on the binomial sampling assumption. Randomization alone does not justify that assumption. Unmeasured dependence among recipients or interference through a common grant budget could invalidate the intervals.

1. **Pointwise intervals.** Draw one binomial count per physical cell using its observed response proportion and sample size. Reuse each vector across all configurations and methods. This equals the empirical within-arm bootstrap for a binary outcome. Take the 2.5% and 97.5% quantiles of 19,999 draws with NumPy seed 793747. These approximate intervals do not adjust for multiplicity.
2. **Simultaneous bounds.** Invert binomial tails at 0.05/(2 × 36) for each rate. A union bound gives a joint box covering every rate with probability at least 95% under the stated model. For any linear contrast, minimize and maximize over this box by the signs of the coefficients. This protects the entire contrast family, often conservatively. Mapping each interval through the square and averaging the endpoints gives conservative bounds for the true mean squared discrepancy over all 54 masks.
3. **Noise correction.** For a discrepancy with arm weights w, the empirical square has expectation (wᵀp)² + Σᵢ wᵢ² pᵢ(1−pᵢ)/nᵢ. Since E[p̂ᵢ(1−p̂ᵢ)] = (1−1/nᵢ)pᵢ(1−pᵢ), subtracting Σᵢ wᵢ² p̂ᵢ(1−p̂ᵢ)/(nᵢ−1) removes this bias under the model. Linearity permits averaging over the dependent masks. This estimates squared discrepancies of the underlying means, not finite-sample prediction risk. It may be negative in a noisy sample. We leave negative estimates unchanged. Observed MAE and MSE also include noise from estimated direct contrasts.

## Local production result

The production run reverified the source file. It used Python 3.13, NumPy 2.5.1 and pandas 3.1.0. Here are the main cube's estimates in **percentage points**. CSVs use probabilities.

| Main contrast | Estimate | Pointwise 95% bootstrap interval |
|---|---:|---:|
| Proxy | +0.326 | −1.829 to +2.374 |
| Direct | +0.108 | −1.185 to +1.401 |
| Proxy minus direct | +0.218 | −1.506 to +1.889 |

The simultaneous bounds for the discrepancy span −6.021 to +6.453 percentage points. The small number of gifts in each cell leaves substantial uncertainty. With the example as privileged coordinate, the observed MAE across 54 masks is 0.653 pp for the proxy, 0.999 pp for first order, 0.469 pp for the example alone and 0.525 pp for no change. All four noise-corrected MSE estimates in that ordering fall below zero. These data do not establish equivalence, a reliable ranking, an improvement over the simple baselines or a sequential mechanism.

## Files

- `arms.csv` contains 36 physical arms, sample sizes, gift counts, rates and joint bounds.
- `primary.csv` lists the 14 main-cube contrasts and their uncertainties. `contrasts.csv` covers all 2,268 rows. The primary configuration has `cube_id=23` and `privileged=example`.
- `risk.csv` summarizes each method in each ordering. MSE uses squared probabilities. The `simultaneous_exclusions` column counts masks whose joint discrepancy interval excludes zero.
- `manifest.json` records versions, verification status, source and output hashes. The checked local production run is in `production/`. Smoke output is for software checking only.

