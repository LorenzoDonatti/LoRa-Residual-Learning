"""Validate two candidates per family on the same splits, then score the selected pair."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REVISION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REVISION))
from ieee_access_resubmit.experiments import fit, load_measurements, write_json

DIRECT = ("direct_height", "direct_height_anchor")
RESIDUAL = ("oh_height", "ldpl_height")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_worker(data_path):
    global frame
    frame, _ = load_measurements(data_path / "samples.csv", data_path / "gateways.csv")


def fill_missing(args):
    folder, destination = args
    split = json.loads((folder / "split.json").read_text())
    assignments = folder / "assignments.npz"
    fingerprint = sha(assignments)
    if fingerprint != split["assignments_sha256"]:
        raise ValueError(f"Changed split {folder}")
    if destination.exists():
        saved = json.loads(destination.read_text())
        if saved["assignments_sha256"] != fingerprint:
            raise ValueError(f"Cached result for different split: {destination}")
        return
    with np.load(assignments) as archive:
        parts = tuple(frame.index.get_indexer(archive[k]) for k in ("train", "validation", "test"))
    if any(np.any(part < 0) for part in parts):
        raise ValueError("Cannot resolve archived source rows")
    missing = {}
    for name in ("direct_height_anchor", "ldpl_height"):
        result, _ = fit(frame, parts, name, split["model_seed"], 1)
        missing[name] = {key: result[key] for key in ("validation_rmse_db", "test", "selected", "anchor")}
    write_json(destination, {"assignments_sha256": fingerprint, "fits": missing})


def selected_rows(base, output):
    records = []
    for stage in ("controls", "tuning", "spatial", "gateways", "counts"):
        for path in sorted((base / stage).glob("*/split.json")):
            folder = path.parent
            split = json.loads(path.read_text())
            if not split["feasible"]:
                continue
            extra = {}
            if stage == "counts":
                extra = json.loads((output / "fits" / (folder.name + ".json")).read_text())["fits"]
            candidates = {n: extra[n] if n in extra else json.loads((folder / (n + ".json")).read_text())
                          for n in DIRECT + RESIDUAL}
            d, r = [min(family, key=lambda n: candidates[n]["validation_rmse_db"]) for family in (DIRECT, RESIDUAL)]
            row = dict(stage=stage, run=split["name"], **split["metadata"], **split["sizes"])
            row.update(model_seed=split["model_seed"], direct=d, residual=r,
                       direct_rmse=candidates[d]["test"]["rmse_db"], residual_rmse=candidates[r]["test"]["rmse_db"])
            row["gain_db"] = row["direct_rmse"] - row["residual_rmse"]
            row["fixed_oh_gain_db"] = row["direct_rmse"] - candidates["oh_height"]["test"]["rmse_db"]
            for name, result in candidates.items():
                row[name + "_validation"] = result["validation_rmse_db"]
                row[name + "_test"] = result["test"]["rmse_db"]
            records.append(row)
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True, help="Output of run_revision.py, all stages")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=REVISION / "data")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    folders = sorted((args.base / "counts").glob("*/split.json"))
    if len(folders) != 180:
        raise ValueError(f"Expected 180 count-control splits, found {len(folders)}")
    tasks = [(s.parent, args.output / "fits" / (s.parent.name + ".json")) for s in folders]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=load_worker, initargs=(args.data,)) as pool:
        for i, _ in enumerate(pool.map(fill_missing, tasks), start=1):
            if i % 15 == 0:
                print(f"Verified or completed {i}/180 control splits", flush=True)
    rows = selected_rows(args.base, args.output)
    expected = {"controls":16, "tuning":4, "spatial":15, "gateways":26, "counts":180}
    if rows.groupby("stage").size().to_dict() != expected:
        raise ValueError(f"Incomplete results: {rows.groupby('stage').size().to_dict()}")
    rows.to_csv(args.output / "selection.csv", index=False)


if __name__ == "__main__":
    main()
