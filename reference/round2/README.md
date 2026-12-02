# Numerical reference for the revised Bonn study

The reported gain is direct minus residual test RMSE in dB. Positive values favor residual learning. Use the per-split records for unrounded estimates.

| Analysis | Records and scope |
|---|---|
| [Selection](selection/selection.csv) | Candidate validation and test errors, selected configurations and paired gains for 241 feasible runs. These include 180 size and composition controls. The three model seeds within each spatial fold share one assignment. |
| [Full-campaign geometry](geometry/means.csv) | Matched direct and fixed OH-residual ensembles, both given OH as a feature. Three predictor sets are evaluated on four spatial splits and eight strict receiver holdouts. The [individual pairs](geometry/paired.csv) support spatial and receiver-level means. |
| [Terrain and obstructions](terrain/means.csv) | Matched-input contrasts on the 64,308 receptions that could be joined to the terrain release. Includes the 44 fits, join audit and three-way comparison of direct, OH and ITWOM targets. |
| [Neural networks](neural/by_split.csv) | Validation selects a network and epoch separately for each target and initialization. Two architectures, 120 checkpoints, two initializations, two targets and four spatial splits give 3,840 validation scores. A sensitivity table repeats selection within the original architecture on two epoch grids. |
| [Inference and the fifth split](inference/exploratory_500m.csv) | Reference and tuned tree comparisons using the four common 500-m splits and all five feasible splits. These are nominal two-sided intervals. The [four-radius primary tests](inference/corrected_tests.csv) retain their own Holm adjustment. The same directory records the training-only semivariogram, disjoint-fold means and decisions at a 145-dB loss threshold. |
| [Receiver detection](censoring/ensemble_split_results.csv) | Threshold proximity, weighted ensemble fits, effective sample sizes and a separate likelihood model conditional on successful detection. |

The [original split index](splits.csv) gives row counts and fingerprints for 242 runs, including an infeasible receiver holdout. Each fingerprint covers train, validation and test source-row IDs in that order as 64-bit little-endian integers. The count for each role sets its boundary in the byte sequence. The [additional split audit](inference/seed2_split_audit.json) records the fifth spatial split at 500 and 1,000 m. Its test rows match at both radii. At 1,000 m only 87 validation rows remain. The [public releases](https://github.com/LorenzoDonatti/LoRa-Residual-Learning/releases) provide the numerical and assignment archives.

From the repository root, verify the reference tables offline after installing the pinned requirements:

```bash
python run_round2.py --check-only
```

The verifier checks file hashes, validation winners and paired aggregations. It reproduces the uncertainty intervals from the split-level gains and checks the neural selections against all eligible checkpoints. After reproducing the six analyses, this command also checks the source IDs and disjoint roles of the original partitions and compares all numerical outputs against the reference (relative tolerance 0.00001, absolute tolerance 0.000001):

```bash
python reference/round2/verify.py --v1 results/revision_v1 --results results/round2
```
