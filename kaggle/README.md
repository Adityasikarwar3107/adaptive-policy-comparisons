# Kaggle notebooks and recorded outputs

Each notebook contains its own code. To rerun one, import it as a new Kaggle notebook, select the hardware and Internet settings below, and run all cells in order. These are copies of the submitted source notebooks. Results are in the linked output archives. The notebooks run independently of one another.

| Notebook | Hardware used | Internet | Saved output |
|---|---|---|---|
| [Baseline simulations and notification audit](baseline.ipynb) | T4 GPU | On, for the original trial file and reader | [Original output](outputs/V3_complete_v3_gff2u0ut.zip) |
| [Fixed allocations and cap budgets](frontier.ipynb) | CPU | Off | [Frontier](../replication/output/kaggle_v4/runs/frontier/frontier.zip) |
| [Finite trees, composite uncertainty and mailing study](validation.ipynb) | CPU | Off | [Validation](outputs/validation.zip) |
| [Reliability](reliability.ipynb) | T4 GPU | Off | [Study A](../replication/output/kaggle_v4/runs/reliability/reliability.zip) |
| [Action ablations](ablation.ipynb) | T4 GPU | Off | [Study B](../replication/output/kaggle_v4/runs/ablation/ablation.zip) |
| [Timing pilot](pilot.ipynb) | T4 GPU | Off | [Excluded pilot](outputs/pilot.zip) |

The baseline audit downloads an existing public data file. Check the source terms before rerunning it. The saved aggregate results can be inspected offline. The original job settings and output digests are in [jobs.json](jobs.json). The two standalone [solver scripts](solvers) are the versions embedded in the fixed-design job.

Both long GPU runs used a time budget of 30,900 seconds each. A new run may reach a different checkpoint on different hardware. Compare like-for-like settings at complete horizons. Use rows marked **accepted** in the [reliability](../replication/output/kaggle_v4/runs/reliability/A_matched.csv.gz) and [ablation](../replication/output/kaggle_v4/runs/ablation/B_matched.csv.gz) tables. The **width_repeat** rows are numerical diagnostics. The pilot is excluded from all production comparisons.

The [verification guide](../replication/README.md) shows how to rebuild the matched tables and figures using the saved inputs. The full-resolution outputs are compressed. Download the files if the GitHub preview is unavailable.

