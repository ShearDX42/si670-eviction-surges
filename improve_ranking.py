"""SI670 follow-up reference implementation. Run after building delay-one features."""
import numpy as np
import pandas as pd
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from eviction.config import ROOT, SEED
from eviction.data import validate_panel
from eviction.experiments import mean_regional_ap, split, top_fraction
from eviction.features import feature_columns


def add_history(frame, panel):
    if not frame.delay.eq(1).all():
        raise ValueError('The threshold features require delay one')
    validate_panel(panel)
    keys = ['region', 'GEOID']
    panel = panel.sort_values(keys + ['date']).copy()
    counts = panel.groupby(keys).filings
    panel['latest'] = counts.shift(2)
    history = panel.groupby(keys).latest
    panel['year_mean'] = history.transform(lambda x: x.rolling(12).mean())
    panel['year_variance'] = history.transform(lambda x: x.rolling(12).var())
    original_rows = len(frame)
    frame = frame.merge(panel[keys + ['date', 'year_mean', 'year_variance']],
                        on=keys + ['date'], validate='one_to_one')
    if len(frame) != original_rows or frame[['year_mean', 'year_variance']].isna().any().any():
        raise ValueError('Incomplete historical panel')
    mean = frame.local_mean6
    # At delay one, all six months used by the label reference are observable.
    frame['required_count'] = np.maximum.reduce([np.full(len(frame), 5),
                                                 np.ceil(mean * 1.5), np.ceil(mean + 3)])
    expected = (frame.year_mean + mean + 0.5) / 2
    variance = np.maximum(frame.year_variance, expected + expected ** 2 / 4)
    size = expected ** 2 / (variance - expected)
    frame['tail_score'] = nbinom.sf(frame.required_count - 1, size, size / (size + expected))
    frame['threshold_gap'] = frame.required_count - expected
    return frame


def metrics(frame, score):
    monthly = top_fraction(frame, score)
    return dict(precision=monthly.precision_top10.mean(),
                recall=monthly.groupby('region').recall_top10.mean().mean(),
                AP=mean_regional_ap(frame, np.asarray(score)))


def budget_metrics(frame, scores, model):
    for percent in (1, 2, 5, 10):
        monthly = top_fraction(frame, scores, percent / 100)
        hits = monthly.true_positives_top10.sum()
        yield dict(model=model, top_percent=percent, flagged=monthly.k.sum(),
                   hits=hits, missed=monthly.positives.sum() - hits,
                   precision=monthly.precision_top10.mean(),
                   recall=monthly.groupby('region').recall_top10.mean().mean(),
                   max_precision=(monthly.positives / monthly.k).clip(upper=1).mean())


@threadpool_limits.wrap(limits=2)
def main():
    data = ROOT / 'data/processed'
    frame = pd.read_pickle(data / 'features_delay1.pkl')
    panel = pd.read_csv(data / 'panel.csv.gz', dtype={'GEOID': str}, parse_dates=['date'])
    train, valid, test = split(add_history(frame, panel))
    cols = feature_columns(train, 'C_neighbors') + [
        'year_mean', 'year_variance', 'required_count', 'tail_score', 'threshold_gap']
    results = []
    candidates = {}
    for leaves in [5, 15]:
        model = HistGradientBoostingClassifier(max_leaf_nodes=leaves, learning_rate=.05,
                                               max_iter=140, min_samples_leaf=60,
                                               l2_regularization=3, early_stopping=False, random_state=SEED)
        model.fit(train[cols], train.target)
        candidates[f'boost_{leaves}'] = lambda d, m=model: m.predict_proba(d[cols])[:, 1]
    candidates['history_tail'] = lambda d: d.tail_score.to_numpy()
    for name, predict in candidates.items():
        results.append(dict(model=name, period='validation', **metrics(valid, predict(valid))))
    winner = max(results, key=lambda row: (row['precision'], row['AP']))['model']
    budgets = []
    test_score = candidates[winner](test)
    for name, score in [(winner, test_score), ('latest_count', test.local_lag_0)]:
        budgets.extend(budget_metrics(test, score, name))
        results.append(dict(model=name, period='2025', **metrics(test, score)))
    out = ROOT / 'results/ranking_followup'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(budgets).to_csv(out / 'budgets.csv', index=False)
    ranked = test[['region', 'GEOID', 'date', 'target']].copy()
    ranked['score'] = test_score
    ranked.sort_values(['region', 'date', 'score', 'GEOID'],
                       ascending=[True, True, False, True]).to_csv(out / 'rankings.csv', index=False)
    pd.DataFrame(results).to_csv(out / 'metrics.csv', index=False)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == '__main__':
    main()
