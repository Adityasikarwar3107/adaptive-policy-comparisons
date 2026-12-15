# When adaptive experiments improve policy comparisons

## Data and code for the V5 manuscript

Start in the directory containing this README after extracting the outer archive. Leave the three production ZIPs and the two compressed CSV files in place. The calculations for the new figures work offline. The production records contain aggregate numerical outputs and the executed Python files. Participant and donor records are excluded.

### Check the release

Run the first command before regenerating anything. It checks SHA-256 hashes of the files in the release, the three input archives' own inventories, the shared solver identity and the exit codes. The second command also rebuilds both joins in temporary storage and checks the decompressed CSV files byte for byte. This step can take a few minutes. Decompressed digests are independent of gzip timestamps. Floating-point strings can vary across Python and system math libraries.

~~~sh
python research/v5_verify.py
python research/v5_verify.py --rejoin
~~~

The inventory in SHA256.json excludes itself. The verification, joins, analysis and diagonal slices use the Python standard library. Run the Python commands with assertions enabled. The release was assembled with Python 3.13. The numerical manifests record the production environments.

### Recreate the current figures and numerical summaries

Use a fresh working copy for regeneration because the analysis rewrites the supplied derived files. The saved figures and tables can also be inspected directly. Install NumPy, SciPy and Matplotlib for plotting. The pinned requirements file covers the additional analyses. Install a compatible build of PyTorch separately for a new solver run.

~~~sh
python research/v5_analysis.py
python research/v5_paths.py
python research/v5_plots.py
~~~

The first command builds A_panel.csv, B_panel.csv, audit.json and summary.json in output/nmi_v5/numerics. It independently checks the adaptive risk at 1, 7 and 9 episodes in the original probability model. The second writes diagonals.csv for the exploratory fixed-flag-probability slices. The last writes fig9, fig11 and fig12 as PDF and SVG under output/nmi_v5/author. Their published numbers are Fig. 5 and Supplementary Figs. S6 and S7. The editable versions of the figures are collected in artwork. The earlier three-panel drawing of Fig. 5 is retained in artwork/legacy for provenance.

| Display | Source |
|---|---|
| Fig. 1 | author/figures.py, intervention cap and signed vote |
| Fig. 2 | author/figures.py and source_data/fig4*.csv |
| Fig. 3 | author/frontiers.py and source_data/fig7.csv |
| Fig. 4 | author/validation_plots.py, source_data/fig8.csv and checks/mdp/risks.csv |
| Fig. 5a–c | research/v5_plots.py, the stopping recursion in author/frontiers.py and source_data/fig9.csv |
| Fig. 5d | A_panel.csv, h = log(2), L = 0 at equal affinity and L = 16 at frozen flag probability |
| Table 1 | measured/results_extended/summary.csv and measured/results_audit/audit.csv |
| Supplementary Figs. S1–S3 | author/figures.py and the fig2, fig3 and fig5 tables in source_data |
| Supplementary Fig. S4 | author/figures.py and the three-day schedules in Supplementary Note 5 |
| Supplementary Fig. S5 | author/validation_plots.py and checks/modulus/modulus_bounds.csv |
| Supplementary Fig. S6 | A_panel.csv and diagonals.csv |
| Supplementary Fig. S7 | B_panel.csv, all four policy sets at the common horizon of 524,288 episodes |
| Other supplementary results | measured/results_shared, measured/results_heterogeneity, checks/budget and checks/external |

### Production runs and the meaning of coverage

The input root is output/kaggle_v4/runs. Its name records the computation version. The V5 analysis reads the production files directly.

| Folder | Input | Derived file |
|---|---|---|
| reliability | reliability.zip, family A | A_matched.csv.gz |
| ablation | ablation.zip, family B | B_matched.csv.gz |
| frontier | frontier.zip, fixed comparator and budget checks | fixed/fixed.csv within the ZIP |

Both GPU jobs exited normally on reaching a wall-clock budget of 30,900 seconds each. The internal report status is time_budget. Both completed their core and long grids, covering 184 A and 144 B configurations through 524,288 episodes. At 1,048,576 episodes, A covers 184 of 184 and B covers 96 of 144. The latter is a partial grid. The stage counts in audit.json are ordered as planned configurations, configurations at the last scheduled horizon, saved rows and newly accepted comparisons. The B counts at the last horizon divide policy rows by four. No missing configuration was imputed.

| Family | Saved rows | Unique accepted comparisons | Repeats for numerical checks | Independent short checks |
|---|---:|---:|---:|---:|
| A | 220,573 | 122,077 | 98,496 | 552 |
| B | 692,872 | 650,568 | 42,304 | 1,728 |

A comparison is identified by family, h, L, setting, horizon n and policy set. The joins retain all saved rows. Use status = accepted for the first eligible comparison and width_repeat to assess numerical stability. Panels include the accepted core, long and tail rows. The diagonal analysis can also draw on the supplemental sweep. The rows are deterministic evaluations of shared grids. Counts of rows or horizons have no interpretation as independent replicates.

The quantity scaled_log_gain_lower is the lower truncation estimate of log(fixed risk / adaptive risk) divided by the cube root of n. The corresponding upper column uses the other truncation boundary. Logarithms are natural. The normalisation for v_lo, v_hi and exp(log_fixed_normalized) divides each risk by A^n/2. log_risk_hi and log_risk_fixed include this common factor on the log scale. Smaller absolute risk is preferable. The truncation endpoints do not bound floating-point roundoff.

In family A, L = 0 denotes a perfect flag. At positive L the flip probability is 1/(1 + exp(2Lh)). A setting of zero matches affinity. The frozen setting holds flag probability constant as reliability changes. Other numeric settings give the relative flag-probability displacement from equal affinity. In family B the setting is the short channel's flag probability. Full uses three channels. The no_reveal, short_reveal and long_reveal sets omit the perfect, long and short channel respectively. Each is paired with its own best fixed allocation. See PROTOCOL.md for the likelihood recursion and fixed-design search.

### Rerun production solvers if needed

Use separate new directories. Each nested archive contains batch.json with the original commands. Extract only its Python files into the new directory and run the matching commands there. The fixed solver imports the Bellman file in the same directory. With a compatible CUDA environment, examples are

~~~sh
python v4_bellman.py --family A --seconds 30900 --out new_A
python v4_bellman.py --family B --seconds 30900 --out new_B
python v4_fixed.py --out new_fixed
python budget.py --out new_budget
~~~

The two Bellman runs require a GPU by default. Timed runs can reach different optional stages on different hardware. The original design.json, assignments.json and report.json record the planned order and saved coverage. A quick fixed-solver test is available with --smoke. The offline analysis above uses the supplied measured results and requires no retraining.

### Earlier calculations

These independent commands recover the component drawings, analytic data and validation figures. The last command restores the current Fig. 5 as well as Figs. S6 and S7 in output/nmi_v5/author. The earlier drawing scripts write to author and source_data.

~~~sh
python author/figures.py
python author/source_data.py
python author/frontiers.py
python author/validation_plots.py
python research/v5_plots.py
~~~

The following checks and simulations use separate output directories. The run_gpu entry point concerns the three earlier simulations. Use a CUDA-enabled installation for the full GPU command.

~~~sh
python checks/exact_mdp.py --out new_mdp
python checks/feedback_test.py --out new_mdp
python checks/modulus.py --run --out new_modulus
python checks/budget.py --out new_budget
python checks/external.py --mode production --out new_external
python checks/check_external.py
python run_gpu.py --smoke --device cpu
python run_gpu.py --run --device cuda
~~~

The [notification data](https://osf.io/w3szp/) are held separately by the source repository. Review access and secondary-use conditions before an optional trial reanalysis. Run python experiments/audit.py --help for the required input and checksums. The factorial counts are already aggregated. The extraction source, checksum and archival source are distinguished in checks/external/README.md. Standalone protocol notes in the checks folders describe the original runs. Their associated Python files are in checks.
