# Round-two reference results

Positive gain denotes a reduction in test RMSE from direct to residual prediction. Each CSV is a machine-readable reference output. The manuscript uses rounded values.

| Directory | Contents |
|---|---|
| [selection](selection/selection.csv) | Four candidates per split, validation scores, selected test errors and gains. There are 241 feasible runs, including 180 matched development subsets. Three learner seeds share each spatial fold. |
| [terrain](terrain/means.csv) | Mean errors for five nested predictor sets. The directory also includes the 44 fits and an audit of the join between the original survey and the terrain archive. |
| [neural](neural/by_split.csv) | Direct and OH-residual MLP errors averaged over two initializations in each split, together with all 16 fits, checkpoint scores and settings. |
| [inference](inference/corrected_tests.csv) | Split-level tests with tile and reception count corrections, disjoint-fold averages, a training-only semivariogram and decisions at a 145-dB loss threshold. |
| [censoring](censoring/ensemble_split_results.csv) | Measured proximity to sensitivity thresholds, effective sample sizes, weighted ensembles and a separate likelihood model conditional on detection. |

[Split index](splits.csv) records source-row counts and fingerprints for 242 runs, including the infeasible receiver holdout. Each SHA-256 fingerprint covers training, validation and test row IDs concatenated in that order as 64-bit little-endian integers. The recorded counts determine their boundaries. The archive of actual v1 assignments is linked in the [historical reference documentation](../README.md).

The offline check verifies the reference-file hashes. It also rechecks validation selection, aggregation, matched split sizes, the 500-m MLP checkpoints and agreement between the selection and inference tables.

```bash
python run_round2.py --check-only
```

After running the current analyses, the following command also checks the source IDs and disjoint roles of every regenerated assignment, and compares every new numerical table to its reference. Small floating-point differences are allowed (relative tolerance 0.00001, absolute tolerance 0.000001).

```bash
python reference/round2/verify.py --v1 results/revision_v1 --results results/round2
```
