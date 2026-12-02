"""Compare fixed direct and OH-residual ensembles with identical geometry inputs across Bonn."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from geographiclib.geodesic import Geodesic
from threadpoolctl import threadpool_limits

from terrain import BASE, LINK, PLAN, REVISION, SITE, SOURCES, SPLITS, fit, get_parts, load_measurements, source_file, write_json
from ieee_access_resubmit.experiments import gateway_split

PUBLIC = REVISION.parent
ROLES = ("train", "validation", "test")
FEATURES = {"height_oh": BASE, "receiver_position": SITE, "receiver_position_bearing": SITE + ["sin_bearing", "cos_bearing"]}


def link_frame(data):
    inputs = [source_file(name, data) for name in ("samples.csv", "gateways.csv")]
    frame, _ = load_measurements(*inputs)
    # WGS-84 forward azimuth at the mobile, represented continuously across north.
    angles = np.radians([Geodesic.WGS84.Inverse(*coords, Geodesic.AZIMUTH)["azi1"]
                         for coords in frame[LINK].itertuples(index=False, name=None)])
    frame["sin_bearing"], frame["cos_bearing"] = np.sin(angles), np.cos(angles)
    if not frame.index.is_unique or not np.isfinite(frame[FEATURES["receiver_position_bearing"]]).all().all():
        raise ValueError("All released receptions must have complete predictors and uniquely identifiable rows.")
    return frame


def records(frame, archive):
    frozen = pd.read_csv(PUBLIC / "reference/round2/splits.csv").set_index("run")
    cached_controls = archive / "controls" if archive else None
    for seed in SPLITS:
        yield f"controls/r500_s{seed}", "spatial", seed, get_parts(frame, frame, seed, cached_controls)
    for gateway in sorted(frame.gw.unique()):
        run = f"gateways/{gateway}_r500"
        if not frozen.at[run, "feasible"]:
            continue
        if archive:
            with np.load(archive / run / "assignments.npz", allow_pickle=False) as stored:
                parts = [frame.index.get_indexer(stored[role]) for role in ROLES]
            if any(np.any(part < 0) for part in parts):
                raise ValueError(f"Unmatched row in {run}")
        else:
            parts, _ = gateway_split(frame, gateway, radius=500, seed=PLAN["gateway_seed"])
        if not frame.iloc[parts[2]].gw.eq(gateway).all() or frame.iloc[np.r_[parts[0], parts[1]]].gw.eq(gateway).any():
            raise ValueError(f"Held-out receiver is not isolated in {run}")
        yield run, "strict_receiver", PLAN["gateway_seed"], parts


def fit_split(task):
    frame, run, protocol, seed, parts = task
    rows = []
    with threadpool_limits(limits=1):
        for setting, features in FEATURES.items():
            for name, anchor in (("direct", "direct"), ("oh_residual", "okumura_hata")):
                metrics = fit(frame, features, anchor, parts, seed, jobs=1)
                rows.append({"run": run, "protocol": protocol, "features": setting, "form": name,
                             "model_seed": seed, **dict(zip(ROLES, map(len, parts))), **metrics})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REVISION / "data")
    parser.add_argument("--v1", type=Path, help="Load archived assignments from a run_revision.py output directory")
    parser.add_argument("--output", type=Path, default=PUBLIC / "results/round2/geometry")
    parser.add_argument("--workers", type=int, default=2, help="Independent splits to fit concurrently")
    args = parser.parse_args()
    frame = link_frame(args.data)
    frozen = pd.read_csv(PUBLIC / "reference/round2/splits.csv").set_index("run")
    digests, tasks = {}, []
    for run, protocol, seed, parts in records(frame, args.v1):
        recorded = frozen.loc[run]
        fingerprint = sha256()
        for role, part in zip(ROLES, parts):
            if len(part) != recorded[role]:
                raise ValueError(f"Wrong number of {role} rows for {run}")
            fingerprint.update(frame.index.to_numpy()[part].astype("<i8").tobytes())
        digests[run] = fingerprint.hexdigest()
        if digests[run] != recorded.source_ids_sha256:
            raise ValueError(f"Split differs from the archived assignment: {run}")
        tasks.append((frame, run, protocol, seed, parts))
    if len(tasks) != 12 or len(frame) != 131057 or frame.gw.nunique() != 9:
        raise ValueError("Expected four spatial splits and eight strict receiver holdouts from the complete campaign")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "protocol.json", {
        "source": {n: SOURCES[n] for n in ("samples.csv", "gateways.csv")}, "campaign_rows": len(frame),
        "campaign_gateways": int(frame.gw.nunique()), "inputs_added_to_mobile_and_distance": FEATURES,
        "fixed_anchor": "Okumura-Hata; prediction available to both direct and residual learners",
        "bearing": "sine and cosine of mobile-to-receiver WGS-84 forward azimuth",
        "aggregation": "Unweighted arithmetic mean of per-test RMSEs across four spatial splits or eight feasible receivers",
        "source_row_assignments": digests,
    })
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for block in executor.map(fit_split, tasks):
            rows.extend(block)
            print(f"Finished {block[0]['run']}", flush=True)
    fits = pd.DataFrame(rows)
    reference = pd.read_csv(PUBLIC / "reference/round2/selection/selection.csv").set_index("run")
    direct = fits[fits.features.eq("height_oh") & fits.form.eq("direct")].set_index("run")
    for metric, column in (("rmse_db", "direct_height_anchor_test"), ("validation_rmse_db", "direct_height_anchor_validation")):
        np.testing.assert_allclose(direct[metric], reference.loc[direct.index, column], rtol=1e-7, atol=1e-7)
    paired = fits.pivot(index=["protocol", "run", "features"], columns="form", values="rmse_db").reset_index()
    paired["gain_db"] = paired.direct - paired.oh_residual
    summary = paired.groupby(["protocol", "features"], as_index=False)[["direct", "oh_residual", "gain_db"]].mean()
    for name, table in (("runs", fits), ("paired", paired), ("means", summary)):
        temp = args.output / (name + ".tmp")
        table.to_csv(temp, index=False)
        temp.replace(args.output / (name + ".csv"))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
