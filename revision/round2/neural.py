"""Compare direct and OH-residual MLPs on the four original 500-m spatial splits."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from terrain import REVISION, SPLITS, get_parts, load_measurements, rmse, score, source_file, write_json

FEATURES = ["latitude", "longitude", "log_distance_km", "antenna_height", "okumura_hata"]
INITIALIZATIONS = (9001, 9002)
MAX_EPOCH = 120
CHECKPOINT = 10
SETTINGS = dict(hidden_layer_sizes=(32, 16), activation="relu", solver="adam", learning_rate_init=0.001,
                alpha=0.0001, batch_size=256, shuffle=True, early_stopping=False)


def fit_form(x, y, base, initialization):
    # Each form has a separate training-only target transformation.
    target_scaler = StandardScaler().fit((y[0] - base[0]).reshape(-1, 1))
    target = target_scaler.transform((y[0] - base[0]).reshape(-1, 1)).ravel()
    # Separate equivalent RandomState objects yield paired weights and minibatch permutations.
    model = MLPRegressor(**SETTINGS, random_state=np.random.RandomState(initialization))
    best = None
    curve = []
    for epoch in range(1, MAX_EPOCH + 1):
        model.partial_fit(x[0], target)
        if epoch % CHECKPOINT == 0:
            pred = target_scaler.inverse_transform(model.predict(x[1]).reshape(-1, 1)).ravel() + base[1]
            error = rmse(y[1], pred)
            curve.append({"epoch": epoch, "validation_rmse_db": error})
            if best is None or error < best[0]:
                best = error, epoch, deepcopy(model)
    error, epoch, selected = best
    pred = target_scaler.inverse_transform(selected.predict(x[2]).reshape(-1, 1)).ravel() + base[2]
    return {"selected_epoch": epoch, "validation_rmse_db": error, **score(y[2], pred)}, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REVISION / "data")
    parser.add_argument("--assignments", type=Path, help="Use archived controls/. Without it, identical assignments are regenerated.")
    parser.add_argument("--output", type=Path, default=REVISION.parent / "results/round2/neural")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = [source_file(name, args.data) for name in ("samples.csv", "gateways.csv")]
    frame, _ = load_measurements(*source)
    write_json(args.output / "protocol.json", {"features": FEATURES, "settings": SETTINGS, "initializations": INITIALIZATIONS,
               "max_epoch": MAX_EPOCH, "checkpoint_every": CHECKPOINT, "split_digests": SPLITS,
               "selection": "Lowest full spatial validation RMSE, earliest epoch on ties",
               "aggregation": "Mean test RMSE over initializations within split, then arithmetic mean across splits"})
    rows, curves = [], []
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
                    result, curve = fit_form(x, y, base, initialization)
                labels = {"split_seed": seed, "initialization": initialization, "form": form}
                rows.append({**labels, **result})
                curves.extend([{**labels, **entry} for entry in curve])
        print(f"Finished MLP split {seed}", flush=True)
    results = pd.DataFrame(rows)
    by_split = results.groupby(["split_seed", "form"], sort=False).rmse_db.mean().unstack()
    by_split["gain_db"] = by_split.direct - by_split.oh_residual
    for name, table in (("runs", results), ("by_split", by_split.reset_index()), ("validation", pd.DataFrame(curves))):
        temp = args.output / (name + ".tmp")
        table.to_csv(temp, index=False)
        temp.replace(args.output / (name + ".csv"))


if __name__ == "__main__":
    main()
