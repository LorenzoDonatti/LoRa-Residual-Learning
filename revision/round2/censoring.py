"""Detection sensitivity of the Bonn 500-m comparison on the four frozen splits.

Requires the pinned campaign data and results of the v1 controls stage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtr
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

PUBLIC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PUBLIC))
from data import FEATURES, load_measurements

REVISION = PUBLIC / 'revision'
sys.path.insert(0, str(REVISION))
from hybrid_pathloss import make_model

DIRECT = ('direct_height', 'direct_height_anchor')
RESIDUAL = ('oh_height', 'ldpl_height')
SEEDS = (0, 1, 3, 4)
MIDPOINT = 155.0  # 15 dBm minus the manufacturer's illustrative -140 dBm SF12/125 kHz sensitivity
WIDTH = 3.0      # assumed transition scale in dB, not a calibration
TREE_INPUTS = [*FEATURES, 'antenna_height']
NEIGHBOR_INPUTS = ['latitude', 'longitude', 'log_distance_km', 'antenna_height']
KS = (5, 10, 20, 50, 100)
SIGMAS = (6.0, 9.0, 12.0)


def weighted_rmse(y, pred, w=None):
    return float(np.sqrt(np.average((y - pred) ** 2, weights=w)))


def load_parts(df, folder):
    with np.load(folder / 'assignments.npz') as archive:
        rows = [df.index.get_indexer(archive[name]) for name in ('train', 'validation', 'test')]
    if any((r < 0).any() for r in rows):
        raise ValueError('Unknown source_row in the archived split.')
    return rows


def ldpl(df, train, weights):
    frame = df.iloc[train].assign(w=weights[train])
    bins = frame.groupby(['gw', 'gw_distance_rounded_km'], sort=True)
    med = bins.agg(height=('antenna_height', 'first'), distance_m=('gw_distance_m', 'median'))
    def weighted_median(group):
        # Center each observation's mass before interpolation. Equal weights then
        # recover the ordinary (including even-bin) median of the reference fit.
        order = np.argsort(group.path_loss.to_numpy(), kind='stable')
        y = group.path_loss.to_numpy()[order]
        w = group.w.to_numpy()[order]
        pos = (np.cumsum(w) - .5 * w) / w.sum()
        return float(np.interp(.5, pos, y))
    med['target'] = bins[['path_loss', 'w']].apply(weighted_median)
    def design(distance_m, height):
        d = np.log10(distance_m / 1000)
        h = np.log10(height)
        return np.column_stack([np.ones(len(d)), d, h, d * h])
    coef = np.linalg.lstsq(design(med.distance_m, med.height), med.target, rcond=None)[0]
    return design(df.gw_distance_m, df.antenna_height) @ coef


def weighted_neighbors(x, response, w, train, query):
    scale = StandardScaler().fit(x[train], sample_weight=w[train])
    knn = NearestNeighbors(n_neighbors=max(KS), n_jobs=1).fit(scale.transform(x[train]))
    dist, pos = knn.kneighbors(scale.transform(x[query]))
    out = {}
    for k in KS:
        d = dist[:, :k]
        exact = d == 0
        kernel = 1 / np.maximum(d, np.finfo(float).tiny)
        kernel = np.where(exact.any(axis=1, keepdims=True), exact, kernel)
        idx = train[pos[:, :k]]
        kernel *= w[idx]
        out[k] = (kernel * response[idx]).sum(axis=1) / kernel.sum(axis=1)
    return out


def ipw_fit(df, parts, config, seed, jobs, weights, ld):
    train, valid, test = parts
    y = df.path_loss.to_numpy()
    oh = df.okumura_hata.to_numpy()
    anchor = {'oh_height': oh, 'ldpl_height': ld}.get(config, np.zeros(len(df)))
    response = y - anchor
    extra = ['okumura_hata'] if config == 'direct_height_anchor' else []
    tree = df[TREE_INPUTS + extra].to_numpy()
    knn = df[NEIGHBOR_INPUTS + extra].to_numpy()
    query = np.concatenate([valid, test])
    pred = []
    # A mean-one scale preserves the interpretation of XGBoost weight regularization.
    w_train = weights[train] / weights[train].mean()
    for name in ('rf', 'xgboost'):
        model = make_model(name, seed, jobs).fit(tree[train], response[train], sample_weight=w_train)
        pred.append(model.predict(tree[query]))
    neighbors = weighted_neighbors(knn, response, weights, train, query)
    k = min(KS, key=lambda k: weighted_rmse(y[valid], anchor[valid] + neighbors[k][:len(valid)],
                                           weights[valid]))
    pred.append(neighbors[k])
    fitted = anchor[query] + np.mean(pred, axis=0)
    out = {'seed': seed, 'config': config, 'knn': k, 'n_train': len(train),
           'train_effective_sample_size': float(weights[train].sum() ** 2 / (weights[train] ** 2).sum())}
    for name, idx, values in [('validation', valid, fitted[:len(valid)]), ('test', test, fitted[len(valid):])]:
        out[name + '_weighted_rmse_db'] = weighted_rmse(y[idx], values, weights[idx])
        out[name + '_received_rmse_db'] = weighted_rmse(y[idx], values)
    return out


def mills(z):
    return np.exp(-.5 * z ** 2 - .5 * np.log(2 * np.pi) - log_ndtr(z))


def observed_mean(mu, sigma, cutoff, width):
    if cutoff is None:
        return mu
    total = np.hypot(sigma, width)
    return mu - sigma ** 2 / total * mills((cutoff - mu) / total)


def observed_nll(y, mu, sigma, cutoff, width):
    ll = -.5 * ((y - mu) / sigma) ** 2 - np.log(sigma * np.sqrt(2 * np.pi))
    if cutoff is not None:
        ll += log_ndtr((cutoff - y) / width) - log_ndtr((cutoff - mu) / np.hypot(sigma, width))
    return float(-ll.mean())


def conditional_boost(df, parts, seed, jobs):
    train, valid, test = parts
    y = df.path_loss.to_numpy()
    shared = df[TREE_INPUTS + ['okumura_hata']].to_numpy()
    rows = []
    for config, base in [('direct', np.zeros(len(df))), ('oh', df.okumura_hata.to_numpy())]:
        initial = base + (y[train] - base[train]).mean()
        dm = [xgb.DMatrix(shared[idx], label=y[idx], base_margin=initial[idx], nthread=jobs)
              for idx in (train, valid, test)]
        for cutoff in (None, MIDPOINT - 3, MIDPOINT, MIDPOINT + 3):
            for sigma in SIGMAS if cutoff is not None else (9.,):
                total = np.hypot(sigma, WIDTH)
                def objective(mu, matrix):
                    # sigma^2-scaled negative conditional log likelihood keeps the ordinary
                    # squared-error objective's curvature and regularization in the no-selection limit.
                    delta = mu.astype(np.float64) - matrix.get_label()
                    if cutoff is None:
                        return delta, np.ones_like(delta)
                    z = (cutoff - mu.astype(np.float64)) / total
                    m = mills(z)
                    return delta - sigma ** 2 / total * m, 1 - (sigma / total) ** 2 * m * (m + z)
                model = xgb.train({'objective': 'reg:squarederror', 'nthread': jobs, 'seed': seed,
                                   'tree_method': 'hist'}, dm[0], 100, obj=objective)
                v, t = [model.predict(d, output_margin=True).astype(float) for d in dm[1:]]
                rows.append({'seed': seed, 'config': config, 'midpoint_db': cutoff,
                             'sigma_db': sigma, 'validation_nll': observed_nll(y[valid], v, sigma, cutoff, WIDTH),
                             'validation_rmse_db': weighted_rmse(y[valid], observed_mean(v, sigma, cutoff, WIDTH)),
                             'test_rmse_db': weighted_rmse(y[test], observed_mean(t, sigma, cutoff, WIDTH))})
    return rows


def weight_audit(parts, weights, seed):
    rows = []
    for role, idx in zip(('train', 'validation', 'test'), parts):
        w = weights[idx]
        effective = w.sum() ** 2 / np.square(w).sum()
        rows.append({'seed': seed, 'role': role, 'n': len(w), 'max_weight': float(w.max()),
                     'effective_n': effective, 'effective_fraction': effective / len(w)})
    return rows


def site_audit(df):
    rows = []
    for name, y in [('ALL', df.path_loss), *[(g, sub.path_loss) for g, sub in df.groupby('gw')]]:
        for midpoint in (152., 155., 158.):
            # Use integer tenths to make membership at the boundaries explicit.
            loss10 = np.rint(y.to_numpy() * 10).astype(int)
            center = int(midpoint * 10)
            close = np.abs(loss10 - center) <= 20
            rows.append({'gateway': name, 'midpoint_db': midpoint, 'rpp_dbm': 15 - midpoint,
                         'n': len(y), 'within_2db': int(close.sum()), 'within_2db_fraction': close.mean(),
                         'above_or_equal': int((loss10 >= center).sum()), 'max_db': y.max()})
    return pd.DataFrame(rows)


def paired(tests, rank_metric, error_metric):
    d = tests.loc[tests.config.isin(DIRECT)].sort_values([rank_metric, 'config']).iloc[0]
    r = tests.loc[tests.config.isin(RESIDUAL)].sort_values([rank_metric, 'config']).iloc[0]
    return {'seed': int(d.seed), 'direct': d.config, 'residual': r.config,
            'direct_rmse_db': float(d[error_metric]), 'residual_rmse_db': float(r[error_metric]),
            'gain_db': float(d[error_metric] - r[error_metric])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v1', type=Path, default=PUBLIC / 'results/revision_v1')
    parser.add_argument('--data', type=Path, default=REVISION / 'data')
    parser.add_argument('--output', type=Path, default=PUBLIC / 'results/round2/censoring')
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    df, _ = load_measurements(args.data / 'samples.csv', args.data / 'gateways.csv')
    site_audit(df).to_csv(args.output / 'near_sensitivity.csv', index=False)
    weights = 1. / ndtr((MIDPOINT - df.path_loss.to_numpy()) / WIDTH)
    ipw, unit_weight, likelihood, original = [], [], [], []
    ones = np.ones(len(df))
    weight_diagnostics = []
    for seed in SEEDS:
        folder = args.v1 / 'controls' / f'r500_s{seed}'
        parts = load_parts(df, folder)
        train, val, test = parts
        weight_diagnostics.extend(weight_audit(parts, weights, seed))
        ld = ldpl(df, train, weights)
        reference_ld = ldpl(df, train, ones)
        for config in DIRECT + RESIDUAL:
            ipw.append(ipw_fit(df, parts, config, seed, args.jobs, weights, ld))
            unit_weight.append(ipw_fit(df, parts, config, seed, args.jobs, ones, reference_ld))
            record = json.loads((folder / f'{config}.json').read_text())
            original.append({'seed': seed, 'config': config, 'validation_rmse_db': record['validation_rmse_db'],
                             'test_rmse_db': record['test']['rmse_db']})
        likelihood.extend(conditional_boost(df, parts, seed, args.jobs))
        print(f'Finished 500-m split {seed}', flush=True)
    pd.DataFrame(weight_diagnostics).to_csv(args.output / 'weight_diagnostics.csv', index=False)
    ipw = pd.DataFrame(ipw)
    ipw.to_csv(args.output / 'weighted_candidates.csv', index=False)
    unit_weight = pd.DataFrame(unit_weight)
    unit_weight.to_csv(args.output / 'unit_weight_candidates.csv', index=False)
    base = pd.DataFrame(original)
    summaries = []
    for setting, data, v, t in [('released', base, 'validation_rmse_db', 'test_rmse_db'),
                                ('unit_weight_pipeline', unit_weight, 'validation_weighted_rmse_db', 'test_weighted_rmse_db'),
                                ('ipw_target', ipw, 'validation_weighted_rmse_db', 'test_weighted_rmse_db'),
                                ('ipw_received_check', ipw, 'validation_weighted_rmse_db', 'test_received_rmse_db')]:
        for _, subset in data.groupby('seed'):
            summaries.append({'setting': setting, **paired(subset, v, t)})
    pd.DataFrame(summaries).to_csv(args.output / 'ensemble_split_results.csv', index=False)
    fits = pd.DataFrame(likelihood)
    fits.to_csv(args.output / 'likelihood_candidates.csv', index=False)
    selected = fits.sort_values(['validation_nll', 'sigma_db']).groupby(
        ['seed', 'config', 'midpoint_db'], dropna=False, as_index=False, sort=True).head(1)
    selected.to_csv(args.output / 'likelihood_selected.csv', index=False)
    print(pd.DataFrame(summaries).groupby('setting')[['direct_rmse_db','residual_rmse_db','gain_db']].mean())
    print(selected.pivot_table(index='midpoint_db', columns='config', values='test_rmse_db', dropna=False))


if __name__ == '__main__':
    main()
