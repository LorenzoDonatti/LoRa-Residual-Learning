"""Check the round-two numerical record and optionally verify a full rerun."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
SEEDS = {0, 1, 3, 4}
RTOL = 1e-5
ATOL = 1e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL)


def verify_selection(splits):
    fits = pd.read_csv(HERE / "selection/selection.csv").set_index("run").sort_index()
    require(fits.index.is_unique and len(fits) == 241, "Missing or duplicate selected run")
    expected = splits.loc[splits.feasible.eq(1)].sort_index()
    pd.testing.assert_index_equal(fits.index, expected.index)
    for role in ("train", "validation", "test"):
        close(expected[role], fits[role])
    for side, names in (("direct", ["direct_height", "direct_height_anchor"]),
                        ("residual", ["oh_height", "ldpl_height"])):
        for _, row in fits.iterrows():
            winner = min(names, key=lambda name: row[name + "_validation"])
            require(winner == row[side], f"Wrong {side} validation winner in {row.name}")
            close(row[winner + "_test"], row[side + "_rmse"])
    close(fits.direct_rmse - fits.residual_rmse, fits.gain_db)
    counts = fits.loc[fits.stage.eq("counts")].groupby(["radius_m", "matching", "split_seed"]).repetition
    require(len(counts) == 36 and counts.nunique().eq(5).all(), "Incomplete set of repeated controls")
    inf = pd.read_csv(HERE / "inference/balanced_splits.csv").set_index("partition")
    require(len(inf) == 16 and set(inf.seed) == SEEDS, "Unexpected inference splits")
    close(inf.gain_db, fits.loc[inf.index, "gain_db"])
    folds = pd.read_csv(HERE / "inference/disjoint_fold_means.csv").set_index("fold")
    close(folds.gain_db.sort_index(), fits.loc[fits.stage.eq("spatial")].groupby("fold").gain_db.mean().sort_index())
    for fold in range(5):
        digests = splits.loc[[f"spatial/fold{fold}_model{model}" for model in range(3)], "source_ids_sha256"]
        require(digests.nunique() == 1, f"Unmatched seed replicates for fold {fold}")


def verify_neural(splits):
    protocol = json.loads((HERE / "neural/protocol.json").read_text())
    keys = ["split_seed", "initialization", "form"]
    architecture_order = list(protocol["architectures"])
    require(architecture_order == ["32x16", "32"] and protocol["max_epoch"] == 120, "Unexpected neural search space")
    curve = pd.read_csv(HERE / "neural/validation.csv")
    full_grid = pd.MultiIndex.from_product(
        [sorted(SEEDS), protocol["initializations"], ["direct", "oh_residual"], architecture_order, range(1, 121)],
        names=keys + ["architecture", "epoch"])
    pd.testing.assert_index_equal(curve.set_index(full_grid.names).sort_index().index, full_grid.sort_values())
    curve["architecture_order"] = curve.architecture.map({name: i for i, name in enumerate(architecture_order)})
    runs = pd.read_csv(HERE / "neural/runs.csv")
    sensitivity = pd.read_csv(HERE / "neural/sensitivity.csv")
    original = curve.loc[curve.architecture.eq("32x16")]
    rules = {"original_every_epoch": original, "original_every_ten_epochs": original.loc[original.epoch.mod(10).eq(0)]}
    require(set(sensitivity.rule) == set(rules), "Unexpected neural sensitivity rules")
    for name, eligible in {"two_architectures": curve, **rules}.items():
        actual = runs if name == "two_architectures" else sensitivity.loc[sensitivity.rule.eq(name)]
        actual = actual.set_index(keys).sort_index()
        best = eligible.sort_values(["validation_rmse_db", "architecture_order", "epoch"]).drop_duplicates(keys)
        best = best.set_index(keys).sort_index()
        pd.testing.assert_index_equal(actual.index, best.index)
        require(actual.architecture.equals(best.architecture), f"Wrong validation-selected architecture for {name}")
        close(actual.selected_epoch, best.epoch)
        close(actual.validation_rmse_db, best.validation_rmse_db)
    means = runs.groupby(["split_seed", "form"]).rmse_db.mean().unstack()
    observed = pd.read_csv(HERE / "neural/by_split.csv").set_index("split_seed").sort_index()
    close(means[["direct", "oh_residual"]], observed[["direct", "oh_residual"]])
    close(means.direct - means.oh_residual, observed.gain_db)
    for seed in SEEDS:
        key = f"controls/r500_s{seed}"
        require(protocol["split_digests"][str(seed)] == splits.loc[key, "source_ids_sha256"], f"Wrong MLP split {seed}")


def verify_500m():
    folder = HERE / "inference"
    candidates = pd.read_csv(folder / "seed2_candidates.csv")
    pairs = pd.read_csv(folder / "five_split_pairs.csv").set_index(["stage", "seed"]).sort_index()
    summary = pd.read_csv(folder / "exploratory_500m.csv").set_index(["stage", "split_set", "unit"])
    stages = ["controls", "tuning"]
    require(len(candidates) == 8 and candidates.seed.eq(2).all() and candidates.groupby("stage").config.nunique().eq(4).all(),
            "Incomplete candidate fits on the additional split")
    expected = pd.MultiIndex.from_product([stages, range(5)], names=pairs.index.names)
    pd.testing.assert_index_equal(pairs.index, expected)
    audit = json.loads((folder / "seed2_split_audit.json").read_text())
    require(audit["500"]["feasible"] and not audit["1000"]["feasible"]
            and audit["500"]["test_source_ids_sha256"] == audit["1000"]["test_source_ids_sha256"],
            "Inconsistent eligibility or test rows for the additional split")
    selected = pd.read_csv(HERE / "selection/selection.csv").set_index("run")
    for stage in stages:
        split = pairs.loc[(stage, 2)]
        extra = candidates[candidates.stage.eq(stage)].set_index("config")
        for side, names in (("direct", ["direct_height", "direct_height_anchor"]), ("residual", ["oh_height", "ldpl_height"])):
            winner = extra.loc[names, "validation_rmse_db"].idxmin()
            require(winner == split[side], f"Wrong validation selection for {stage}/seed2")
            close(extra.at[winner, "test_rmse_db"], split[side + "_rmse_db"])
        common = pairs.loc[stage].loc[sorted(SEEDS)]
        close(common.gain_db, selected.loc[common.partition, "gain_db"])
        for name, subset in (("common_four", common), ("all_five", pairs.loc[stage])):
            close(subset.direct_rmse_db - subset.residual_rmse_db, subset.gain_db)
            for unit in ("tile", "row"):
                row = summary.loc[(stage, name, unit)]
                n = len(subset)
                mean = subset.gain_db.mean()
                ratio = subset[unit + "_ratio"].mean()
                se = subset.gain_db.std() * np.sqrt(1/n + ratio)
                radius = t.ppf(0.975, n - 1) * se
                close([row.mean_direct_rmse_db, row.mean_residual_rmse_db], [subset.direct_rmse_db.mean(), subset.residual_rmse_db.mean()])
                close([row.splits, row.df, row.mean_db, row.mean_test_train_ratio, row.se_db], [n, n-1, mean, ratio, se])
                close([row.ci_low_db, row.ci_high_db, row.p_two_sided], [mean-radius, mean+radius, 2*t.sf(abs(mean/se), n-1)])


def verify_geometry(splits):
    folder = HERE / "geometry"
    protocol = json.loads((folder / "protocol.json").read_text())
    roles = ["train", "validation", "test"]
    runs = pd.read_csv(folder / "runs.csv")
    features = list(protocol["inputs_added_to_mobile_and_distance"])
    require(protocol["campaign_rows"] == 131057 and protocol["campaign_gateways"] == 9 and len(features) == 3,
            "Unexpected complete-campaign geometry study")
    spatial = [f"controls/r500_s{s}" for s in sorted(SEEDS)]
    strict = [k for k in splits.index if k.startswith("gateways/") and k.endswith("_r500") and splits.at[k, "feasible"]]
    expected = pd.MultiIndex.from_product([spatial + strict, features, ["direct", "oh_residual"]],
                                          names=["run", "features", "form"])
    pd.testing.assert_index_equal(runs.set_index(expected.names).sort_index().index, expected.sort_values())
    require(protocol["source_row_assignments"] == splits.loc[spatial + strict, "source_ids_sha256"].to_dict(),
            "Changed geometry assignment fingerprint")
    close(runs[roles], splits.loc[runs.run, roles])
    expected_protocol = np.where(runs.run.isin(spatial), "spatial", "strict_receiver")
    require((runs.protocol == expected_protocol).all(), "Mislabelled geometry protocol")
    grouping = ["protocol", "run", "features"]
    paired = runs.pivot(index=grouping, columns="form", values="rmse_db").sort_index()
    paired["gain_db"] = paired.direct - paired.oh_residual
    observed = pd.read_csv(folder / "paired.csv").set_index(grouping).sort_index()
    pd.testing.assert_index_equal(paired.index, observed.index)
    close(paired, observed[paired.columns])
    mean = paired.groupby(["protocol", "features"]).mean().sort_index()
    recorded = pd.read_csv(folder / "means.csv").set_index(["protocol", "features"]).sort_index()
    pd.testing.assert_index_equal(mean.index, recorded.index)
    close(mean, recorded[mean.columns])
    old = pd.read_csv(HERE / "selection/selection.csv").set_index("run")
    reference = runs.loc[runs.form.eq("direct") & runs.features.eq("height_oh")].set_index("run")
    close(reference.rmse_db, old.loc[reference.index, "direct_height_anchor_test"])


def verify_terrain(splits):
    terrain = pd.read_csv(HERE / "terrain/runs.csv")
    sizes = ["train", "validation", "test"]
    require(len(terrain) == 44 and set(terrain.seed) == SEEDS and terrain.groupby("seed")[sizes].nunique().eq(1).all().all(),
            "Unpaired or incomplete terrain comparison")
    for seed, group in terrain.groupby("seed"):
        full = splits.loc[f"controls/r500_s{seed}", sizes].to_numpy(dtype=int)
        small = group.iloc[0][sizes].to_numpy(dtype=int)
        require(((0 < small) & (small <= full)).all(), f"Invalid terrain subset for seed {seed}")
    wanted = terrain.groupby(["features", "anchor"])[["rmse_db", "mae_db"]].mean().sort_index()
    observed = pd.read_csv(HERE / "terrain/means.csv").set_index(["features", "anchor"]).sort_index()
    pd.testing.assert_frame_equal(wanted, observed, rtol=RTOL, atol=ATOL)


def verify_assignments(base, splits):
    for run, row in splits.iterrows():
        with np.load(base / run / "assignments.npz", allow_pickle=False) as archive:
            parts = [np.asarray(archive[role], dtype="<i8") for role in ("train", "validation", "test")]
        sizes = tuple(map(len, parts))
        require(sizes == (row.train, row.validation, row.test), f"Changed role sizes in {run}")
        require(len(np.unique(np.concatenate(parts))) == sum(sizes), f"Duplicate row ID in {run}")
        digest = sha256()
        for part in parts:
            digest.update(part.tobytes())
        require(digest.hexdigest() == row.source_ids_sha256, f"Row assignments differ in {run}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, help="Verify the role arrays from a local v1 run")
    parser.add_argument("--results", type=Path, help="Compare the regenerated round-two stages to the reference")
    args = parser.parse_args()
    manifest = json.loads((HERE / "sha256.json").read_text())
    for name, expected in manifest.items():
        path = HERE / name
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Reference fingerprint mismatch in {name}")
        if args.results and name != "splits.csv":
            repeated = args.results / name
            if path.suffix == ".csv":
                a, b = pd.read_csv(path), pd.read_csv(repeated)
                pd.testing.assert_frame_equal(a, b, check_exact=False, check_dtype=False, rtol=RTOL, atol=ATOL, obj=name)
            else:
                require(json.loads(path.read_text()) == json.loads(repeated.read_text()), f"Different metadata in {name}")
    splits = pd.read_csv(HERE / "splits.csv").set_index("run")
    require(len(splits) == 242 and splits.index.is_unique, "Incomplete split record")
    verify_selection(splits)
    verify_neural(splits)
    verify_geometry(splits)
    verify_500m()
    verify_terrain(splits)
    if args.v1:
        verify_assignments(args.v1, splits)
    print(f"Verified {len(manifest)} reference files, 242 split records and 241 selected ensemble pairs.")
    if args.v1:
        print("Verified all original role assignments.")
    if args.results:
        print("Verified the regenerated six-stage output against the reference.")


if __name__ == "__main__":
    main()
