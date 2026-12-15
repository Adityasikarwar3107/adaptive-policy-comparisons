# When adaptive experiments improve policy comparisons

Can choosing the next experiment after seeing earlier outcomes reduce the chance of ranking two policies incorrectly? This repository compares adaptive decisions with the best fixed schedule at the same intervention budget. It contains the Kaggle notebooks, solver outputs, aggregate field analyses and code used to reproduce the numerical results.

[Download the replication archive](https://github.com/Adityasikarwar3107/adaptive-policy-comparisons/releases/download/v5.0.0/NMI_V5_Data_and_Code.zip) · [Kaggle notebooks](kaggle) · [Reproduction guide](replication/README.md) · [Verification record](VERIFICATION.md)

## What changes when confirmation is imperfect?

In the two-plan example, one plan always returns a noisy vote. The other sometimes reveals the correct sign and otherwise adds no evidence. At eight episodes, the best fixed schedule has an error probability of **2.66752%**. An adaptive schedule reduces it to **2.228224%**. A small chance of a misleading confirmation can change the long-run comparison even when the two designs look similar at short horizons.

![Evidence, stopping rule, rescaled error and gain for perfect and imperfect confirmation](replication/artwork/fig9.svg)

The scaled gain is the natural log of the fixed-to-adaptive error ratio divided by the cube root of the episode count. Both absolute risks can be negligible even when the ratio is large. The [tables](replication/output/nmi_v5/numerics) retain log risks and the corresponding fixed allocations.

## Results and scope

| Study | Main comparison | Results |
|---|---|---|
| Confirmation reliability | Vary the flag rate and reliability, including equal-affinity controls | [184 settings](replication/output/nmi_v5/numerics/A_panel.csv) · [Plot](replication/artwork/fig11.svg) |
| Removal of one plan | Compare all three plans with each two-plan subset | [144 configurations](replication/output/nmi_v5/numerics/B_panel.csv) · [Plot](replication/artwork/fig12.svg) |
| Transition trees | Two caps and three signal strengths across 64 trees | [Exact errors](replication/checks/mdp/risks.csv) · [Summary](replication/checks/mdp/summary.csv) |
| Exceptions to a cap | Compare feasible allocations and decision rules | [Budget calculations](replication/checks/budget) |
| Composite alternatives | Four local uncertainty functions over seven horizons | [Numerical bounds](replication/checks/modulus/modulus_bounds.csv) |
| Notification schedules | Exploratory analysis of the Drink Less randomised trial | [Contrasts](replication/measured/results_audit/audit.csv) · [Support counts](replication/measured/results_audit/support.csv) |
| Matching offers | Exploratory factorial comparison across 36 treatment arms | [Aggregate counts and estimates](replication/checks/external) |

Both main panels were complete through **524,288 episodes**. At 1,048,576 episodes the reliability run covered 184 of 184 settings and the ablation run covered 96 of 144. Both production jobs exported checkpoints at the scheduled time limit. The [coverage report](replication/output/nmi_v5/numerics/audit.json) records unfinished extensions.

The two main runs contain 913,445 saved rows. Removing 140,800 numerical repeats leaves **772,645 distinct configuration, policy and horizon comparisons**. They are deterministic evaluations of specified models. For the two analyses of existing interventions, the discrepancy intervals include zero. Neither field analysis establishes a benefit of adaptive sampling.

## Verify without a GPU

Use Python 3.13 for the closest match to the stored numbers. The basic verification uses the standard library. Run these commands from a fresh clone.

~~~sh
python verify.py
python replication/research/v5_verify.py --rejoin
~~~

The first command verifies the six notebook and output pairs and all 96 files in the replication archive. The optional second command rebuilds both fixed versus adaptive joins using temporary storage. It compares the decompressed CSV contents and can take several minutes. No Kaggle account is required to inspect or verify the saved results.

For new experiments, see the [notebook settings](kaggle/README.md), the [computational protocol](replication/PROTOCOL.md) and the [figure and table guide](replication/README.md). The V3 and V4 labels identify the original computations. Release v5.0.0 collects their results and the subsequent analysis.

## Data access

The public files contain model outputs and aggregate empirical results. Individual participant and donor records are excluded. Consult the original [Drink Less project](https://osf.io/w3szp/) and [Karlan–List deposit](https://doi.org/10.7910/DVN/27853) for access terms. The [mailing data notes](replication/checks/external/README.md) identify the replication copy actually used. Its byte identity with the original deposit has not been established.

For reproducible citations, use the [versioned release](https://github.com/Adityasikarwar3107/adaptive-policy-comparisons/releases/tag/v5.0.0) and the commit shown there.

