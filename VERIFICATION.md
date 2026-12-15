# Experiment verification | 15 December 2026

**When adaptive experiments improve policy comparisons**

## Returned files

The five Kaggle version 1 archives below were downloaded again and compared against the files used to prepare the manuscript. All five archive digests matched. The two long GPU jobs were not run again. The rows they produced are numerical evaluations of models, not participant observations.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| reliability.zip | 9,070,827 | `cd32988770554e58f1c963f7a04d9c5d3bcd01058de64867a7c7a0be1aa11564` |
| ablation.zip | 36,547,429 | `5769b085cb8a12d6e871f9fcbe787839f1f831e1f989864972248115762c416e` |
| frontier.zip | 10,615,049 | `ae78dda1a6c3bc82296a9d4b54b0cb5c64ad7cc6ce1f2b3a1bff18c48fd926d6` |
| validation.zip | 844,614 | `081e305d88b8b783a01b46d905999b84a60c2df3a3d01578bf0e5cc8c5f1d7e0` |
| V3_complete_v3_gff2u0ut.zip | 411,003 | `bad890f88c6a80cb242022e556380aa82abe6411cd1e33a5b4e30bad260fa120` |

## Two fresh analyses of existing data

Both scripts were run against their checksum-verified source files. No new participants were recruited. Intervals below are pointwise 95% bootstrap intervals.

* Drink Less, 349 participants. The direct estimate is 6.58296 percentage points and the prediction is 10.14804 points. Prediction minus direct is 3.56508 points, with interval [-5.45540, 12.45374]. All 18 point estimates and both primary interval endpoints match exactly. The largest difference across secondary interval endpoints is 2.776e-17 in probability units, consistent with numerical rounding. All support counts match. [OSF source](https://osf.io/mtcfa/).
* Karlan and List, 33,396 matching offers from 36 arms. The discrepancy is 0.21808 points, interval [-1.50595, 1.88886]. All four regenerated CSV files match the release byte for byte. We rechecked the pinned [replication copy](https://github.com/rsm-kvootla/ABTest-DonationStrategy-KarlanList/tree/c0e2e8211a57d18239c7017dd57f7f57ef73becd). Its byte identity with the [original deposit](https://doi.org/10.7910/DVN/27853) remains unverified.

Both intervals include zero. These comparisons test extrapolation. They do not establish the real-world benefit of adaptive decision-making.

## Numerical spot checks

* Eight episodes at cap 1. Median relative reduction across 192 settings is 0.150871%. Adaptive risk is strictly lower in 103 settings.
* Eight episodes at cap 2. Median relative reduction across 192 settings is 0.113623%. Adaptive risk is strictly lower in 102 settings.
* In the ideal two-plan example with affinity 0.8, fixed error is 2.667520% and adaptive error is 2.228224% at eight episodes.
* At 1,048,576 episodes the same comparison gives natural log risks -233990.535193 and -234102.107447, with scaled log gain 1.09822055. Both absolute errors are negligible.

Both long runs stopped at their scheduled time budgets. Each completed every core configuration through 524,288 episodes. At 1,048,576 episodes the reliability study covers 184 of 184 settings and the ablation study covers 96 of 144. Across both studies the saved data contain 772,645 unique configuration, policy and horizon evaluations after excluding 140,800 repeated computations. These are dependent comparisons. File hashes establish consistency of the stored results. They cannot certify a proof, a statistical assumption or external validity.
