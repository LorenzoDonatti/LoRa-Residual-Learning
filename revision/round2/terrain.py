"""Matched geometry and terrain contrasts on the four frozen 500-m Bonn splits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
import pandas as pd
from geographiclib.geodesic import Geodesic
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

REVISION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REVISION))
from ieee_access_resubmit.experiments import PLAN, exclude_nearby, score, write_json
from hybrid_pathloss import SENSOR_HEIGHT_M, load_measurements, make_model, rmse, split_rows

BONN = "https://raw.githubusercontent.com/mclab-hbrs/lora-bonn/74d9e29a55eae6ba0909738e9f623f6e7219e902/survey"
FEATURE_REPO = "https://raw.githubusercontent.com/mclab-hbrs/lora-bonn-ml-pathloss/adf73d6adb1d2cd7af5af25be230ba33edf2be5e"
SOURCES = {
    "samples.csv": (f"{BONN}/samples.csv", "0332836a044d8ca2b9b04eb18f48924a5e39724c9fbcea33ec9807e891687841"),
    "gateways.csv": (f"{BONN}/gateways.csv", "c7b2e2e25ab0e43aab511630579de4adf61cb36cbfd6279129b5bccbab1cd3cc"),
    "signalserver.csv": (f"{BONN}/signalserver.csv", "174ff9a0f3c347aae271d52520870b5351237bcd7324f0c073c25a74cf6a587d"),
    "reduced.csv": (f"{FEATURE_REPO}/src/data/preparation/lora_data_dbscan_reduced_x_y_pl.csv",
                    "e43c307f3ff780f470471015d42d1eff6f10f689a1137a93a69d34f1c3bc3add"),
}
# Hash the contents of the three source-row arrays in order, independent of ZIP timestamps.
SPLITS = {
    0: "76ce16d8d10bdc0bd8aa103d7ed02b7b620121b40e072ed338695bd115ca084e",
    1: "713fec23e7bcb631678061eacdf19e7577ab72db86cdc9ab196f6324b3638c0d",
    3: "610aa6a27d687b5c3c888fa7afbec9c5e7a55722290c1fae1e145b55edb39334",
    4: "94ffe871c8ab16aaca6d076cd2f32027c6a3d2af5b028f27bcd83b29d044b1a7",
}
LINK = ["latitude", "longitude", "gw_latitude", "gw_longitude"]
GROUND = ["height_above_sea_level_x", "height_above_sea_level_y"]
OBSTRUCTION = ["nlos_pixel_ratio", "longest_nlos_sequence", "Rx Antenna height to clear 60% of the first Fresnel zone"]
BASE = ["antenna_height", "okumura_hata"]
SITE = BASE + ["gw_latitude", "gw_longitude"]
ANGLES = SITE + ["sin_bearing", "cos_bearing", "elevation_deg"]
TERRAIN = ANGLES + OBSTRUCTION
FEATURES = {"height": BASE, "site": SITE, "angles": ANGLES, "obstructions": TERRAIN, "both_anchors": TERRAIN + ["itwom"]}


def source_file(name, folder):
    url, expected = SOURCES[name]
    path = folder / name
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(url, timeout=180) as response:
            payload = response.read()
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"Fingerprint mismatch for {name}")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(payload)
        temp.replace(path)
    return path


def matched_frame(df, signal, prepared):
    # The survey's analyze.ipynb joins these two pinned files by original row index.
    propagation = pd.read_csv(signal, usecols=["itwom", "itm", "egli"])
    if len(propagation) != 131057 or not propagation.itm.equals(propagation.egli):
        raise ValueError("Unexpected propagation table")
    left = df.assign(itwom=propagation.itwom.loc[df.index])
    source_keys = ["latitude_x", "longitude_x", "latitude_y", "longitude_y"]
    columns = GROUND + OBSTRUCTION
    # Load physical descriptors only. Exclude the prepared targets and measured fields.
    external = pd.read_csv(prepared, usecols=source_keys + columns).rename(columns=dict(zip(source_keys, LINK)))
    if external.groupby(LINK)[columns].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting predictors for the same link")
    unique = external.drop_duplicates(LINK).set_index(LINK)
    frame = left.join(unique, on=LINK, how="inner", validate="many_to_one")
    if not frame.index.is_unique or not np.isfinite(frame[columns + ["itwom"]]).all().all():
        raise ValueError("Incomplete physical predictors or ambiguous original row IDs")
    radians = np.radians([Geodesic.WGS84.Inverse(*link, Geodesic.AZIMUTH)["azi1"]
                          for link in frame[LINK].itertuples(index=False, name=None)])
    frame["sin_bearing"] = np.sin(radians)
    frame["cos_bearing"] = np.cos(radians)
    height_difference = frame.height_above_sea_level_y + frame.antenna_height - frame.height_above_sea_level_x - SENSOR_HEIGHT_M
    frame["elevation_deg"] = np.degrees(np.arctan2(height_difference, frame.gw_distance_m))
    audit = {
        "campaign_rows": len(df), "external_rows": len(external), "external_unique_links": len(unique),
        "matched_receptions": len(frame), "matched_unique_links": len(frame.drop_duplicates(LINK)),
        "gateway_rows": frame.gw.value_counts().to_dict(), "missing_gateways": sorted(set(df.gw) - set(frame.gw)),
        "source_row_itm_equals_egli": int(propagation.itm.eq(propagation.egli).sum()),
        "source_row_itwom_differs_from_itm": int(propagation.itwom.ne(propagation.itm).sum()),
        "data_sources": SOURCES, "features": FEATURES, "nlos_features_source_imputation": "upstream fillna(0)",
    }
    return frame, audit


def get_parts(df, frame, seed, archive):
    keys = ["train", "validation", "test"]
    if archive:
        with np.load(archive / f"r500_s{seed}" / "assignments.npz") as stored:
            ids = [stored[k] for k in keys]
    else:
        parts = exclude_nearby(df, split_rows(df, "spatial_500m", seed), 500)
        ids = [df.index.to_numpy()[part] for part in parts]
    fingerprint = sha256()
    for part in ids:
        fingerprint.update(np.asarray(part, dtype="<i8").tobytes())
    if fingerprint.hexdigest() != SPLITS[seed]:
        raise ValueError(f"Unexpected split for seed {seed}")
    mapped = [frame.index.get_indexer(part) for part in ids]
    return tuple(part[part >= 0] for part in mapped)


def fit(frame, columns, anchor, parts, seed, jobs):
    train, val, test = parts
    y = frame.path_loss.to_numpy()
    base = np.zeros(len(frame)) if anchor == "direct" else frame[anchor].to_numpy()
    x_tree = frame[["latitude", "longitude", "gw_distance_rounded_km"] + columns].to_numpy()
    x_knn = frame[["latitude", "longitude", "log_distance_km"] + columns].to_numpy()
    target = y[train] - base[train]
    val_predictions, test_predictions = [], []
    for algo in ["rf", "xgboost", "knn"]:
        if algo == "knn":
            candidates = []
            for k in PLAN["knn_candidates"]:
                model = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k, weights="distance", n_jobs=jobs))
                model.fit(x_knn[train], target)
                pred = model.predict(x_knn[val])
                candidates.append((rmse(y[val], base[val] + pred), k, model, pred))
            _, best_k, model, pred = min(candidates, key=lambda item: (item[0], item[1]))
            x = x_knn
        else:
            x = x_tree
            model = make_model(algo, seed, jobs)
            model.fit(x[train], target)
            pred = model.predict(x[val])
        val_predictions.append(base[val] + pred)
        test_predictions.append(base[test] + model.predict(x[test]))
    val_pred = np.mean(val_predictions, axis=0)
    test_pred = np.mean(test_predictions, axis=0)
    return {"validation_rmse_db": rmse(y[val], val_pred), **score(y[test], test_pred), "k": best_k}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REVISION / "data", help="Pinned survey samples and gateway files")
    parser.add_argument("--external", type=Path, default=REVISION / "data/terrain", help="Download and verify the physical predictors here")
    parser.add_argument("--assignments", type=Path, help="Optional controls/ directory. Otherwise rebuild and hash the same splits.")
    parser.add_argument("--output", type=Path, default=REVISION.parent / "results/round2/terrain")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    samples, gateways = [source_file(name, args.data) for name in ("samples.csv", "gateways.csv")]
    signal, prepared = [source_file(name, args.external) for name in ("signalserver.csv", "reduced.csv")]
    df, _ = load_measurements(samples, gateways)
    frame, audit = matched_frame(df, signal, prepared)
    write_json(args.output / "audit.json", audit)
    rows = []
    for seed in SPLITS:
        parts = get_parts(df, frame, seed, args.assignments)
        sizes = dict(zip(["train", "validation", "test"], map(len, parts)))
        for setting, columns in FEATURES.items():
            anchors = ("direct", "okumura_hata", "itwom") if "itwom" in columns else ("direct", "okumura_hata")
            for anchor in anchors:
                with threadpool_limits(limits=args.jobs):
                    result = fit(frame, columns, anchor, parts, seed, args.jobs)
                rows.append({"seed": seed, "features": setting, "anchor": anchor, **sizes, **result})
            print(f"Finished {setting}, seed {seed}", flush=True)
    runs = pd.DataFrame(rows)
    for name, table in (("runs", runs), ("means", runs.groupby(["features", "anchor"], sort=False, as_index=False)[["rmse_db", "mae_db"]].mean())):
        tmp = args.output / (name + ".tmp")
        table.to_csv(tmp, index=False)
        tmp.replace(args.output / (name + ".csv"))


if __name__ == "__main__":
    main()
