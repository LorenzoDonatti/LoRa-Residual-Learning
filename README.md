# When Does Residual Learning Improve LoRa Path-Loss Prediction?

Companion code for the IEEE Access manuscript by [Lorenzo Moreira Donatti](https://orcid.org/0009-0001-7563-3422), [Tiago Bandeira Marchesan](https://orcid.org/0000-0002-5804-9531) and [Carlos Henrique Barriquello](https://orcid.org/0000-0003-4454-6809), Federal University of Santa Maria, Brazil.

The experiments ask whether predicting a correction to a propagation model reduces held-out path-loss error when a direct model receives comparable information. All measurements come from successful LoRa receptions in Bonn.

## Current results

The direct and residual ensembles each have two candidate configurations. Validation RMSE selects a configuration in each family before test scoring. Gain is direct minus residual test RMSE in dB. Positive values favor the residual family.

| Evaluation | Direct | Residual | Gain |
|---|---:|---:|---:|
| Four spatial splits, 500-m exclusion | 8.936 | 8.796 | +0.141 |
| Same splits, validation-selected tree settings | 8.958 | 8.657 | +0.301 |
| Five disjoint spatial test folds, 500-m exclusion | 8.684 | 8.475 | +0.209 |
| Eight held-out gateways, shared packets removed, 500-m exclusion | 8.881 | 9.178 | −0.297 |

For the four split estimates at 500 m, the approximate dependence-adjusted 95% interval is −0.045 to +0.326 dB, with Holm-adjusted *p* = 0.380 across four radii. Separate paired checks examine receiver geometry, terrain and obstruction information, a multilayer perceptron, and sensitivity to recording successful receptions. [Round-two reference tables](reference/round2/README.md)

## Reproduce the manuscript analyses

The reference environment uses Python 3.12. From the repository root, install the pinned dependencies and run the complete analysis.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_round2.py
```

The runner downloads and checks the Bonn survey. On a fresh clone it first trains the original ensembles that supply the frozen partitions, candidate scores and paired predictions (`controls`, `tuning`, `spatial`, `gateways` and `counts`). This first pass fits 604 ensembles and writes about 450 MB under `results/revision_v1/`. Completed stages in that directory can be reused. The new results go to `results/round2/`.

| Stage | Analysis |
|---|---|
| `selection` | Select each family by validation error and fit the two missing candidates on each of the 180 count- and composition-matched development subsets. |
| `terrain` | Compare identical inputs in both families as receiver coordinates, link angles, obstruction descriptors and the ITWOM prediction are added. The runner downloads two additional fingerprinted inputs. |
| `neural` | Compare direct and OH-residual networks with paired initializations and spatial validation for epoch selection. |
| `inference` | Compute dependence-adjusted intervals, Holm-adjusted tests, a training-only empirical semivariogram and a link-margin decision on received test links. |
| `censoring` | Examine sensitivity to an assumed detection curve using weighted ensembles and a conditional detection likelihood. |

For a single stage, run `python run_round2.py --stages neural` (or use another stage name). The neural and terrain stages can recreate their four split assignments directly. If the previous ensembles already exist elsewhere, supply `--v1 /path/to/revision_v1`.

To inspect or verify the saved results without training, run the offline check below. It verifies the reference files, selection rules and the links between splits and analyses. The reference guide describes how to compare a new run against these files. [Round-two reference guide](reference/round2/README.md)

```bash
python run_round2.py --check-only
```

## Data and earlier analyses

The original survey records receptions and propagation-model predictions. The separately prepared terrain descriptors cover eight of the nine gateways. The round-two code verifies both source revisions and uses the original reception targets. [Bonn campaign](https://doi.org/10.1109/VTC2021-Fall52928.2021.9625531) · [Survey archive](https://github.com/mclab-hbrs/lora-bonn/tree/74d9e29a55eae6ba0909738e9f623f6e7219e902/survey) · [Terrain feature archive](https://github.com/mclab-hbrs/lora-bonn-ml-pathloss/tree/adf73d6adb1d2cd7af5af25be230ba33edf2be5e)

The historical v1 analysis compared specific fixed configurations. For example, its 500-m reference result was 8.928 dB for the direct ensemble with height and OH and 8.642 dB for the OH residual ensemble with height. The current comparison at the top of this page uses per-split validation selection in both families. Historical table numbers and labels are preserved with the v1 release. [Historical v1 tables and their provenance](reference/README.md) · [Historical v1 release](https://github.com/LorenzoDonatti/LoRa-Residual-Learning/releases/tag/reproducibility-v1)

Use `python run_revision.py --check-only` to verify the historical sources and downloaded survey data, or `python run_revision.py --jobs 4` to reproduce all v1 stages. The compact original experiment runner remains available for individual baseline studies. [Original experiment guide](docs/original_experiments.md)
