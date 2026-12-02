"""Dependence-adjusted inference, training-only variogram and a link-margin decision."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics.pairwise import haversine_distances

PUBLIC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PUBLIC))
from data import load_measurements

SEEDS = (0, 1, 3, 4)
RADII = (0, 250, 500, 1000)
DIRECT = ('direct_height', 'direct_height_anchor')
RESIDUAL = ('oh_height', 'ldpl_height')
EARTH_M = 6371000.
EDGES = np.array([0, 50, 125, 250, 500, 1000, 2000, 4000, 8000], dtype=float)
# Example engineering decision: 10 dB reserve against a nominal 155 dB budget.
PLANNING_THRESHOLD_DB = 145.


def select(folder, names):
    candidates = [json.loads((folder / f'{name}.json').read_text()) for name in names]
    return min(candidates, key=lambda candidate: candidate['validation_rmse_db'])


def get_split(folder):
    parts = json.loads((folder / 'split.json').read_text())
    d, r = [select(folder, names) for names in (DIRECT, RESIDUAL)]
    tiles, rows = parts['occupied_tiles'], parts['sizes']
    return {'partition': parts['name'], 'direct': d['config'], 'residual': r['config'],
            'direct_rmse_db': d['test']['rmse_db'], 'residual_rmse_db': r['test']['rmse_db'],
            'gain_db': d['test']['rmse_db'] - r['test']['rmse_db'],
            'tile_ratio': tiles['test'] / tiles['train'], 'row_ratio': rows['test'] / rows['train']}


def planning(folder, split):
    # Both files are generated on identical received test rows. Fail on duplicate/misaligned IDs.
    paths = [folder / (split[key] + '.csv.gz') for key in ('direct', 'residual')]
    frames = [pd.read_csv(path).set_index('source_row') for path in paths]
    a, b = frames
    if not a.index.is_unique or not a.index.equals(b.index) or not a.measured_db.equals(b.measured_db):
        raise ValueError('The paired held-out receptions differ between configurations.')
    truth = a.measured_db.to_numpy() > PLANNING_THRESHOLD_DB
    pred_d = a.ensemble_db.to_numpy() > PLANNING_THRESHOLD_DB
    pred_r = b.ensemble_db.to_numpy() > PLANNING_THRESHOLD_DB
    return {**split, 'n': len(a), 'threshold_db': PLANNING_THRESHOLD_DB,
            'insufficient_margin_fraction': truth.mean(), 'disagreement_fraction': (pred_d != pred_r).mean(),
            'error_fraction_direct': (pred_d != truth).mean(), 'error_fraction_residual': (pred_r != truth).mean(),
            'false_secure_fraction_direct': (truth & ~pred_d).mean(), 'false_secure_fraction_residual': (truth & ~pred_r).mean()}


def corrected(gains, ratios):
    gains = np.asarray(gains)
    k = len(gains)
    mean = gains.mean()
    ratio = np.mean(ratios)
    se = gains.std(ddof=1) * np.sqrt(1 / k + ratio)
    critical = stats.t.ppf(.975, k - 1)
    return {'splits': k, 'df': k - 1, 'mean_db': mean, 'mean_test_train_ratio': ratio,
            'se_db': se, 'ci_low_db': mean - critical * se, 'ci_high_db': mean + critical * se,
            'p_two_sided': 2 * stats.t.sf(abs(mean) / se, k - 1)}


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adjusted = np.empty_like(ps)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(ps[order] * np.arange(len(ps), 0, -1)))
    return adjusted


def variogram(df, folder):
    # Restrict to training of one reference split before touching coordinates or residuals.
    with np.load(folder / 'assignments.npz') as parts:
        train = df.loc[parts['train']]
    train = train.assign(residual=train.path_loss - train.okumura_hata)
    sites = train.groupby(['gw', 'latitude', 'longitude'], as_index=False).residual.median()
    rng = np.random.default_rng(60704)
    out = []
    for gw, site in sites.groupby('gw', sort=True):
        if len(site) > 1000:
            site = site.iloc[np.sort(rng.choice(len(site), 1000, replace=False))]
        n = len(site)
        ij = np.triu_indices(n, 1)
        h = EARTH_M * haversine_distances(np.deg2rad(site[['latitude','longitude']].to_numpy()))[ij]
        residual = site.residual.to_numpy()
        gamma = .5 * np.square(residual[ij[0]] - residual[ij[1]])
        variance = residual.var(ddof=1)
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            keep = (h > lo) & (h <= hi)
            if keep.any():
                val = gamma[keep].mean()
                out.append({'gateway': gw, 'positions': n, 'lag_low_m': lo, 'lag_high_m': hi,
                            'pairs': keep.sum(), 'semivariance_db2': val, 'site_variance_db2': variance,
                            'relative_semivariance': val / variance})
    by_site = pd.DataFrame(out)
    aggregate = by_site.groupby(['lag_low_m','lag_high_m'], as_index=False).agg(
        gateways=('gateway','size'), pairs=('pairs','sum'),
        semivariance_db2=('semivariance_db2','mean'),
        relative_semivariance=('relative_semivariance','mean'))
    return by_site, aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v1', type=Path, default=PUBLIC / 'results/revision_v1')
    parser.add_argument('--data', type=Path, default=PUBLIC / 'revision/data')
    parser.add_argument('--output', type=Path, default=PUBLIC / 'results/round2/inference')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    by_split, margins = [], []
    for radius, seed in itertools.product(RADII, SEEDS):
        folder = args.v1 / 'controls' / f'r{radius}_s{seed}'
        row = {'radius_m': radius, 'seed': seed, **get_split(folder)}
        by_split.append(row)
        if radius == 500:
            margins.append(planning(folder, row))
    runs = pd.DataFrame(by_split)
    runs.to_csv(args.output / 'balanced_splits.csv', index=False)
    pd.DataFrame(margins).to_csv(args.output / 'margin_decisions.csv', index=False)
    infer = []
    for unit in ('tile','row'):
        rows = [{'radius_m': r, 'unit': unit, **corrected(g.gain_db, g[unit+'_ratio'])}
                for r, g in runs.groupby('radius_m')]
        for record, p in zip(rows, holm([row['p_two_sided'] for row in rows])):
            record['p_holm_four_radii'] = p
        infer.extend(rows)
    pd.DataFrame(infer).to_csv(args.output / 'corrected_tests.csv', index=False)
    # Each fold is one split even though three independent learner seeds are used.
    # Fold estimates are descriptive robustness checks outside the four-radius test family.
    folds = []
    for fold in range(5):
        records = pd.DataFrame([get_split(args.v1 / 'spatial' / f'fold{fold}_model{seed}')
                                for seed in range(3)])
        folds.append({'fold': fold, **records[['gain_db','tile_ratio','row_ratio']].mean().to_dict()})
    pd.DataFrame(folds).to_csv(args.output / 'disjoint_fold_means.csv', index=False)
    df, _ = load_measurements(args.data / 'samples.csv', args.data / 'gateways.csv')
    sites, agg = variogram(df, args.v1 / 'controls/r0_s0')
    sites.to_csv(args.output / 'variogram_by_gateway.csv', index=False)
    agg.to_csv(args.output / 'variogram.csv', index=False)
    print(pd.DataFrame(infer).to_string(index=False))
    print(agg.to_string(index=False))
    print(pd.DataFrame(margins).select_dtypes('number').mean())


if __name__ == '__main__':
    main()
