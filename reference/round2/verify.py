"""Check the round-two numerical record and optionally verify a full rerun."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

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


def verify_paired_checks(splits):
    protocol = json.loads((HERE / "neural/protocol.json").read_text())
    keys = ["split_seed", "initialization", "form"]
    runs = pd.read_csv(HERE / "neural/runs.csv").set_index(keys).sort_index()
    curve = pd.read_csv(HERE / "neural/validation.csv")
    best = curve.loc[curve.groupby(keys).validation_rmse_db.idxmin()].set_index(keys).sort_index()
    require(len(runs) == 16 and len(curve) == 192, "Incomplete MLP checkpoint record")
    close(runs.selected_epoch, best.epoch)
    close(runs.validation_rmse_db, best.validation_rmse_db)
    nmean = runs.groupby(level=["split_seed", "form"]).rmse_db.mean().unstack()
    by_split = pd.read_csv(HERE / "neural/by_split.csv").set_index("split_seed").sort_index()
    close(nmean.direct - nmean.oh_residual, by_split.gain_db)
    for seed in SEEDS:
        key = f"controls/r500_s{seed}"
        require(protocol["split_digests"][str(seed)] == splits.loc[key, "source_ids_sha256"], f"Wrong MLP split {seed}")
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
    parser.add_argument("--results", type=Path, help="Compare the five regenerated round-two stages to the reference")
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
    verify_paired_checks(splits)
    if args.v1:
        verify_assignments(args.v1, splits)
    print(f"Verified {len(manifest)} reference files, 242 split records and 241 selected ensemble pairs.")
    if args.v1:
        print("Verified all original role assignments.")
    if args.results:
        print("Verified the regenerated five-stage output against the reference.")


if __name__ == "__main__":
    main()
