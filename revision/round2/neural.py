"""Compare direct and OH-residual neural networks on four fixed 500-m spatial splits."""
import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from terrain import REVISION, SPLITS, get_parts, load_measurements, rmse, score, source_file, write_json

FEATURES = ["latitude", "longitude", "log_distance_km", "antenna_height", "okumura_hata"]
ARCHITECTURES = {"32x16": (32, 16), "32": (32,)}
INITIALIZATIONS = (9001, 9002)
MAX_EPOCH = 120
SETTINGS = dict(activation="relu", solver="adam", learning_rate_init=0.001,
                alpha=0.0001, batch_size=256, shuffle=True, early_stopping=False)


@dataclass
class Checkpoint:
    architecture: str
    epoch: int
    error: float
    model: MLPRegressor


def path_loss(model, target_scaler, x, base):
    scaled_prediction = model.predict(x).reshape(-1, 1)
    return target_scaler.inverse_transform(scaled_prediction).ravel() + base


def fit_form(x, y, base, initialization):
    target = (y[0] - base[0]).reshape(-1, 1)
    target_scaler = StandardScaler().fit(target)
    scaled = target_scaler.transform(target).ravel()
    best_by_arch = []
    original_grid = None
    curve = []
    for architecture, layers in ARCHITECTURES.items():
        # Reset the RNG for a paired initialization across targets within each architecture.
        model = MLPRegressor(hidden_layer_sizes=layers, **SETTINGS, random_state=np.random.RandomState(initialization))
        best = None
        for epoch in range(1, MAX_EPOCH + 1):
            model.partial_fit(x[0], scaled)
            pred = path_loss(model, target_scaler, x[1], base[1])
            error = rmse(y[1], pred)
            curve.append({"architecture": architecture, "epoch": epoch, "validation_rmse_db": error})
            if best is None or error < best.error:
                best = Checkpoint(architecture, epoch, error, deepcopy(model))
            if architecture == "32x16" and epoch % 10 == 0:
                if original_grid is None or error < original_grid.error:
                    original_grid = Checkpoint(architecture, epoch, error, deepcopy(model))
        best_by_arch.append(best)
    # The fits above only inspect the training and validation partitions. Each
    # of the three specified rules now evaluates its selected model on the same test rows.
    selected = min(best_by_arch, key=lambda candidate: candidate.error)
    rules = {"two_architectures": selected, "original_every_epoch": best_by_arch[0],
             "original_every_ten_epochs": original_grid}
    results = {}
    for name, checkpoint in rules.items():
        pred = path_loss(checkpoint.model, target_scaler, x[2], base[2])
        results[name] = {"architecture": checkpoint.architecture, "selected_epoch": checkpoint.epoch,
                         "validation_rmse_db": checkpoint.error, **score(y[2], pred)}
    return results, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REVISION / "data")
    parser.add_argument("--assignments", type=Path, help="Use archived controls/. Without it, identical assignments are regenerated.")
    parser.add_argument("--output", type=Path, default=REVISION.parent / "results/round2/neural")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = [source_file(name, args.data) for name in ("samples.csv", "gateways.csv")]
    frame, _ = load_measurements(*source)
    rows, sensitivity, curves = [], [], []
    for seed in SPLITS:
        parts = get_parts(frame, frame, seed, args.assignments)
        scaler = StandardScaler().fit(frame.iloc[parts[0]][FEATURES])
        x = [scaler.transform(frame.iloc[part][FEATURES]) for part in parts]
        y = [frame.iloc[part].path_loss.to_numpy() for part in parts]
        oh = [frame.iloc[part].okumura_hata.to_numpy() for part in parts]
        for initialization in INITIALIZATIONS:
            for form in ["direct", "oh_residual"]:
                base = oh if form == "oh_residual" else [np.zeros_like(a) for a in oh]
                with threadpool_limits(limits=1):
                    results, curve = fit_form(x, y, base, initialization)
                labels = {"split_seed": seed, "initialization": initialization, "form": form}
                rows.append({**labels, **results["two_architectures"]})
                sensitivity.extend({**labels, "rule": name, **result} for name, result in results.items()
                                   if name != "two_architectures")
                curves.extend([{**labels, **entry} for entry in curve])
        print(f"Finished MLP split {seed}", flush=True)
    results = pd.DataFrame(rows)
    by_split = results.groupby(["split_seed", "form"], sort=False).rmse_db.mean().unstack()
    by_split["gain_db"] = by_split.direct - by_split.oh_residual
    for name, table in (("runs", results), ("by_split", by_split.reset_index()),
                        ("validation", pd.DataFrame(curves)), ("sensitivity", pd.DataFrame(sensitivity))):
        temp = args.output / (name + ".tmp")
        table.to_csv(temp, index=False)
        temp.replace(args.output / (name + ".csv"))
    write_json(args.output / "protocol.json", {"features": FEATURES, "settings": SETTINGS, "architectures": ARCHITECTURES,
               "initializations": INITIALIZATIONS, "max_epoch": MAX_EPOCH, "checkpoint_every": 1, "split_digests": SPLITS,
               "selection": "Minimum spatial validation RMSE across both architectures and epochs 1 through 120. "
                            "Ties prefer the listed architecture order, then the earliest epoch.",
               "sensitivity": "Use the 32x16 architecture alone, with either every epoch or every tenth epoch eligible.",
               "aggregation": "Mean test RMSE over initializations within split, then arithmetic mean across splits"})


if __name__ == "__main__":
    main()
