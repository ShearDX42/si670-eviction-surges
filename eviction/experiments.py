import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, f1_score, brier_score_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .config import ROOT, DESIGN, REGIONS, FEATURE_GROUPS, SEED
from .features import feature_columns


def average_precision(y, score):
    return float(average_precision_score(y, score)) if np.sum(y) else float('nan')


def mean_regional_ap(frame, scores):
    return float(np.nanmean([average_precision(frame.loc[g, 'target'], scores[frame.index.get_indexer(g)])
                            for g in frame.groupby('region').groups.values()]))


def top_fraction(frame, scores, fraction=0.1):
    d = frame[['region', 'date', 'GEOID', 'target']].copy()
    d['score'] = scores
    rows = []
    for (region, month), sub in d.groupby(['region', 'date']):
        k = max(1, int(np.ceil(len(sub) * fraction)))
        ranked = sub.sort_values(['score', 'GEOID'], ascending=[False, True], kind='stable').head(k)
        tp = int(ranked.target.sum())
        positives = int(sub.target.sum())
        rows.append({'region': region, 'date': month, 'n': len(sub), 'k': k, 'positives': positives,
                     'true_positives_top10': tp, 'precision_top10': tp / k,
                     'recall_top10': tp / positives if positives else np.nan})
    return pd.DataFrame(rows)


def evaluate(frame, scores, threshold):
    if len(scores) != len(frame) or not np.isfinite(scores).all():
        raise ValueError('Invalid prediction array')
    top = top_fraction(frame, scores)
    rows = []
    for region, sub in frame.groupby('region'):
        s = scores[frame.index.get_indexer(sub.index)]
        y = sub.target.to_numpy()
        t = top[top.region.eq(region)]
        ap = average_precision(y, s)
        rows.append({'region': region, 'samples': len(y), 'positives': int(y.sum()), 'prevalence': float(y.mean()),
                     'AP': ap, 'AP_lift': ap / y.mean() if y.mean() else np.nan,
                     'ROC_AUC': float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan,
                     'F1': float(f1_score(y, s >= threshold, zero_division=0)),
                     'precision_top10': float(t.precision_top10.mean()),
                     'recall_top10': float(t.recall_top10.mean()),
                     'Brier': float(brier_score_loss(y, s)) if (s.min() >= 0 and s.max() <= 1) else np.nan})
    return pd.DataFrame(rows), top


def choose_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if not len(thresholds):
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def parameter_grid(name):
    if name == 'logistic':
        return [{'C': c} for c in DESIGN['tuning']['logistic_C']]
    if name == 'knn':
        return [{'n_neighbors': k} for k in DESIGN['tuning']['knn_neighbors']]
    return DESIGN['tuning']['forest']


def estimator(name, params):
    if name == 'logistic':
        return make_pipeline(StandardScaler(), LogisticRegression(**params, class_weight='balanced', max_iter=1500,
                                                                  random_state=SEED, tol=1e-5))
    if name == 'knn':
        return make_pipeline(StandardScaler(), KNeighborsClassifier(**params, weights='distance', algorithm='brute', n_jobs=4))
    return RandomForestClassifier(**params, n_estimators=200, max_features='sqrt',
                                  class_weight='balanced_subsample', random_state=SEED, n_jobs=4)


def tune(train, validation, name, group):
    cols = feature_columns(train, group)
    best = None
    trials = []
    for params in parameter_grid(name):
        model = estimator(name, params)
        started = time.perf_counter()
        with threadpool_limits(limits=2):
            model.fit(train[cols], train.target)
            scores = model.predict_proba(validation[cols])[:, 1]
        ap = mean_regional_ap(validation, scores)
        trials.append({'parameters': params, 'validation_macro_AP': ap, 'fit_predict_seconds': time.perf_counter() - started})
        if best is None or ap > best['validation_macro_AP']:
            best = {'model': model, 'parameters': params, 'validation_macro_AP': ap, 'validation_scores': scores}
    best['threshold'] = choose_threshold(validation.target, best['validation_scores'])
    best['trials'] = trials
    return best


def split(frame, held_out=None):
    source = frame if held_out is None else frame[~frame.region.eq(held_out)]
    eligible_month = source.date.dt.month.isin(DESIGN['training_validation_months'])
    train = source[source.date.dt.year.eq(2023) & eligible_month].copy().reset_index(drop=True)
    validation = source[source.date.dt.year.eq(2024) & eligible_month].copy().reset_index(drop=True)
    target = frame if held_out is None else frame[frame.region.eq(held_out)]
    test = target[target.date.dt.year.eq(2025)].copy().reset_index(drop=True)
    assert train.date.max() <= validation.date.min() - pd.offsets.MonthBegin(3)
    assert validation.date.max() <= test.date.min() - pd.offsets.MonthBegin(3)
    return train, validation, test


def run_experiments():
    out = ROOT / 'results'
    for d in ['predictions', 'models']:
        (out / d).mkdir(parents=True, exist_ok=True)
    frames = {delay: pd.read_pickle(ROOT / 'data/processed' / f'features_delay{delay}.pkl') for delay in [0, 1, 2]}
    metrics, monthly, trials, selection = [], [], [], {}

    def record(name, model_name, group, delay, context, held_out, fit, test):
        cols = feature_columns(test, group)
        with threadpool_limits(limits=2):
            scores = fit['model'].predict_proba(test[cols])[:, 1]
        by_region, top = evaluate(test, scores, fit['threshold'])
        meta = {'experiment': name, 'algorithm': model_name, 'group': group, 'delay': delay,
                'context': context, 'held_out': held_out or '', 'validation_macro_AP': fit['validation_macro_AP'],
                'threshold_from_validation': fit['threshold'], 'parameters': json.dumps(fit['parameters'])}
        for k, v in meta.items():
            by_region[k] = v
            top[k] = v
        metrics.append(by_region)
        monthly.append(top)
        prediction = test[['region', 'GEOID', 'date', 'target', 'filings', 'reference_mean6', 'prior_volume_band']].copy()
        prediction['score'] = scores
        prediction['predicted'] = (scores >= fit['threshold']).astype(int)
        prediction.to_csv(out / 'predictions' / f'{name}.csv.gz', index=False)
        joblib.dump({'estimator': fit['model'], 'features': cols, 'threshold': fit['threshold']}, out / 'models' / f'{name}.joblib', compress=3)
        for trial in fit['trials']:
            trials.append({**meta, **trial})
        pd.concat(metrics, ignore_index=True).to_csv(out / 'metrics_by_region.csv', index=False)
        pd.concat(monthly, ignore_index=True).to_csv(out / 'monthly_top10.csv', index=False)
        pd.DataFrame(trials).to_json(out / 'validation_trials.json', orient='records', indent=2)
        print(name, 'validation AP', round(fit['validation_macro_AP'], 4), 'test macro AP', round(by_region.AP.mean(), 4), flush=True)

    train, validation, test = split(frames[1])
    for name in DESIGN['algorithms']:
        options = []
        for group in FEATURE_GROUPS:
            fit = tune(train, validation, name, group)
            record(f'main_{name}_{group}', name, group, 1, 'main', None, fit, test)
            options.append((fit['validation_macro_AP'], group, fit['parameters']))
        _, group, params = max(options, key=lambda x: x[0])
        selection[name] = {'group': group, 'parameters': params}
        for delay in [0, 2]:
            tr, va, te = split(frames[delay])
            fit = tune(tr, va, name, group)
            record(f'delay{delay}_{name}', name, group, delay, 'delay', None, fit, te)
    for held_out in REGIONS:
        tr, va, te = split(frames[1], held_out)
        assert held_out not in set(tr.region) | set(va.region)
        for name in DESIGN['algorithms']:
            fit = tune(tr, va, name, 'C_neighbors')
            record(f'holdout_{held_out}_{name}', name, 'C_neighbors', 1, 'external', held_out, fit, te)
    (out / 'selected_models.json').write_text(json.dumps(selection, indent=2))
    split_rows = []
    for held in [None] + list(REGIONS):
        for part, data in zip(['train', 'validation', 'test'], split(frames[1], held)):
            split_rows.append({'held_out': held or 'pooled', 'partition': part, 'samples': len(data),
                               'first_month': str(data.date.min().date()), 'last_month': str(data.date.max().date()),
                               'regions': ','.join(sorted(data.region.unique()))})
    pd.DataFrame(split_rows).to_csv(out / 'split_audit.csv', index=False)

    baseline_metrics = []
    for delay in [0, 1, 2]:
        _, _, te = split(frames[delay])
        scores = {'historical_volume': te.local_mean6.to_numpy(), 'recent_growth': te.local_relative_trend3.to_numpy(),
                  'latest_count': te.local_lag_0.to_numpy(), 'recent_surge': te.local_previous_surge.to_numpy()}
        for name, score in scores.items():
            rows, _ = evaluate(te, score, 0.5)
            rows[['F1', 'Brier']] = np.nan  # Baselines are rankings, without a tuned classification threshold.
            rows['baseline'] = name
            rows['delay'] = delay
            baseline_metrics.append(rows)
    pd.concat(baseline_metrics, ignore_index=True).to_csv(out / 'baselines.csv', index=False)

    # Descriptive subgroups use only 2022 volume for their definitions.
    subgroups = []
    for name, choice in selection.items():
        p = pd.read_csv(out / 'predictions' / f"main_{name}_{choice['group']}.csv.gz")
        for (region, band), sub in p.groupby(['region', 'prior_volume_band']):
            subgroups.append({'algorithm': name, 'region': region, 'prior_volume_band': band,
                              'samples': len(sub), 'positives': int(sub.target.sum()),
                              'AP': average_precision(sub.target, sub.score), 'prevalence': sub.target.mean()})
    pd.DataFrame(subgroups).to_csv(out / 'subgroup_metrics.csv', index=False)
    from importlib.metadata import version
    packages = {p: version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'scipy', 'matplotlib', 'joblib', 'shapely', 'pyshp']}
    (out / 'environment.json').write_text(json.dumps({'python': platform.python_version(), 'packages': packages}, indent=2))
    (out / 'experiment_completion.json').write_text(json.dumps({'finished': True, 'settings': 27, 'test_year': 2025,
                                                               'selection_uses': '2024 only', 'heldout_features': 'C fixed'}, indent=2))
    (out / 'design.json').write_text(json.dumps(DESIGN, indent=2))
    print('All 27 experiment settings completed.', flush=True)
