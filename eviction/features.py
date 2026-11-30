import json
import numpy as np
import pandas as pd
from .config import ROOT, DESIGN, REGIONS
from .data import load_panel, load_geometry, neighbor_matrix


def surge_labels(x):
    reference = x.shift(2).rolling(6, min_periods=6).mean()
    label = (x.ge(5) & x.ge(reference * 1.5) & x.ge(reference + 3)).astype(float)
    return label.where(reference.notna()), reference


def feature_columns(frame, group):
    prefixes = {'A_local': ('local_', 'calendar_'),
                'B_regional': ('local_', 'calendar_', 'regional_'),
                'C_neighbors': ('local_', 'calendar_', 'regional_', 'neighbor_')}[group]
    return [c for c in frame.columns if c.startswith(prefixes)]


def build_features(panel, geometries, delay):
    if delay not in (0, 1, 2):
        raise ValueError('Delay must be 0, 1, or 2')
    pieces, graph_audit = [], []
    for region in REGIONS:
        sub = panel[panel.region.eq(region)]
        x = sub.pivot(index='date', columns='GEOID', values='filings').sort_index().sort_index(axis=1)
        ids = list(x.columns)
        label, ref = surge_labels(x)
        weights, degree = neighbor_matrix(ids, geometries)
        graph_audit.append({'region': region, 'tracts': len(ids), 'isolated_tracts': int((degree == 0).sum()),
                            'mean_neighbors': float(degree.mean())})
        k = delay + 1
        recent = x.shift(k)
        mean3 = recent.rolling(3, min_periods=3).mean()
        mean6 = recent.rolling(6, min_periods=6).mean()
        older3 = x.shift(k + 3).rolling(3, min_periods=3).mean()
        vals = {f'local_lag_{j}': x.shift(k + j) for j in range(6)}
        vals.update({'local_mean3': mean3, 'local_mean6': mean6,
                     'local_std6': recent.rolling(6, min_periods=6).std(),
                     'local_max6': recent.rolling(6, min_periods=6).max(),
                     'local_change1': recent - x.shift(k + 1),
                     'local_trend3': mean3 - older3,
                     'local_relative_trend3': (mean3 - older3) / (older3 + 1),
                     'local_recent_ratio': (recent + 1) / (mean6 + 1),
                     'local_zero_fraction6': recent.eq(0).astype(float).rolling(6, min_periods=6).mean(),
                     'local_seasonal_lag12': x.shift(12),
                     'local_previous_surge': label.shift(k)})
        city = x.mean(axis=1).shift(k)
        regional = {'regional_latest_mean': city, 'regional_mean3': city.rolling(3).mean(),
                    'regional_growth3': (city.rolling(3).mean() - city.shift(3).rolling(3).mean()) /
                                         (city.shift(3).rolling(3).mean() + 1)}
        for name, series in regional.items():
            vals[name] = pd.DataFrame(np.repeat(series.to_numpy()[:, None], len(ids), axis=1), index=x.index, columns=ids)
        neighbor_sources = {'neighbor_latest': recent, 'neighbor_mean3': mean3,
                            'neighbor_mean6': mean6, 'neighbor_trend3': mean3 - older3,
                            'neighbor_past_surge_fraction': label.shift(k)}
        for name, value in neighbor_sources.items():
            vals[name] = pd.DataFrame(weights.dot(value.to_numpy().T).T, index=x.index, columns=ids)
        vals['neighbor_degree'] = pd.DataFrame(np.tile(degree, (len(x), 1)), index=x.index, columns=ids)
        idx = pd.MultiIndex.from_product([x.index, ids], names=['date', 'GEOID'])
        d = pd.DataFrame({name: value.to_numpy().reshape(-1) for name, value in vals.items()}, index=idx).reset_index()
        d['region'] = region
        d['filings'] = x.to_numpy().reshape(-1)
        d['reference_mean6'] = ref.to_numpy().reshape(-1)
        d['target'] = label.to_numpy().reshape(-1)
        d['calendar_sin'] = np.sin(2 * np.pi * d.date.dt.month / 12)
        d['calendar_cos'] = np.cos(2 * np.pi * d.date.dt.month / 12)
        d['cutoff_month'] = d.date - pd.offsets.MonthBegin(k)
        d['delay'] = delay
        d = d[d.date.dt.year.between(2023, 2025)].copy()
        cols = feature_columns(d, 'C_neighbors')
        if d[cols + ['target']].isna().any().any() or not np.isfinite(d[cols].to_numpy()).all():
            raise ValueError(f'{region}: feature window incomplete')
        d['target'] = d.target.astype(int)
        prior = x.loc['2022'].mean()
        ranks = prior.rank(method='average', pct=True)
        bands = pd.cut(ranks, bins=[0, .25, .5, .75, 1.0], labels=['Q1_low', 'Q2', 'Q3', 'Q4_high'], include_lowest=True)
        d['prior_volume_band'] = d.GEOID.map(bands)
        pieces.append(d)
    return pd.concat(pieces, ignore_index=True), pd.DataFrame(graph_audit)


def save_features():
    panel, _, _ = load_panel()
    geometry = load_geometry(panel)
    out = ROOT / 'data/processed'
    out.mkdir(exist_ok=True, parents=True)
    for delay in DESIGN['delays']:
        frame, audit = build_features(panel, geometry, delay)
        frame.to_pickle(out / f'features_delay{delay}.pkl')
        audit.to_csv(ROOT / 'results/spatial_audit.csv', index=False)
        if delay == 1:
            quality = frame.groupby(['region', frame.date.dt.year]).target.agg(['size', 'sum', 'mean']).reset_index()
            quality.rename(columns={'size': 'samples', 'sum': 'surges', 'mean': 'surge_fraction'}).to_csv(ROOT / 'results/label_audit.csv', index=False)
        print('Features', delay, frame.shape, 'columns', len(feature_columns(frame, 'C_neighbors')), flush=True)
    (ROOT / 'results/design.json').write_text(json.dumps(DESIGN, indent=2))
