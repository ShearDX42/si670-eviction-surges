import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon, Patch
from matplotlib.colors import Normalize, ListedColormap, BoundaryNorm, TwoSlopeNorm

from .config import ROOT, REGIONS, DESIGN
from .data import load_panel, load_geometry

NAMES = {'logistic': 'Logistic regression', 'knn': 'KNN', 'random_forest': 'Random forest'}
LABELS = {'philadelphia': 'Philadelphia County', 'milwaukee': 'Milwaukee County',
          'columbus': 'Franklin County (Columbus)', 'minneapolis': 'Hennepin + Ramsey Counties'}


def save(fig, name):
    out = ROOT / 'results/figures'
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / name, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def map_panels(geometry, prediction, field, title, subtitle, output, cmap='YlOrRd', norm=None, legend=None, color_label=''):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    collection = None
    for ax, region in zip(axes.ravel(), REGIONS):
        sub = prediction[prediction.region.eq(region)].set_index('GEOID')
        patches, values = [], []
        for gid, row in sub.iterrows():
            g = geometry[str(gid)]
            parts = [g] if g.geom_type == 'Polygon' else list(g.geoms)
            for poly in parts:
                # Interior rings are rare here; render boundaries separately to retain holes.
                patches.append(Polygon(np.asarray(poly.exterior.coords), closed=True))
                values.append(row[field])
        collection = PatchCollection(patches, cmap=cmap, norm=norm, edgecolor='#777777', linewidth=.18)
        collection.set_array(np.asarray(values, dtype=float))
        ax.add_collection(collection)
        for gid in sub.index:
            g = geometry[str(gid)]
            for poly in ([g] if g.geom_type == 'Polygon' else list(g.geoms)):
                for ring in poly.interiors:
                    ax.add_patch(Polygon(np.asarray(ring.coords), closed=True, facecolor='white', edgecolor='#777777', linewidth=.12))
        ax.autoscale_view()
        latitude = np.mean([geometry[str(gid)].centroid.y for gid in sub.index])
        ax.set_aspect(1 / np.cos(np.radians(latitude)))
        ax.set_axis_off()
        ax.set_title(LABELS[region], fontsize=12)
    fig.suptitle(title, fontsize=17, y=.98)
    fig.text(.08, .94, subtitle, fontsize=10, color='#444444')
    fig.subplots_adjust(top=.9, bottom=.1, wspace=.12, hspace=.15)
    if legend:
        fig.legend(handles=legend, loc='lower center', ncol=2, fontsize=10, bbox_to_anchor=(.5, .025))
    else:
        cax = fig.add_axes([.3, .055, .4, .015])
        fig.colorbar(collection, cax=cax, orientation='horizontal', label=color_label)
    fig.text(.08, .005, 'Sources: Eviction Lab ETS current snapshot; Census 2020 boundaries. Filing events, not completed evictions.', fontsize=8)
    save(fig, output)


def make_plots():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    out = ROOT / 'results'
    metrics = pd.read_csv(out / 'metrics_by_region.csv')
    selection = json.loads((out / 'selected_models.json').read_text())
    selected = pd.concat([metrics[(metrics.algorithm.eq(a)) & metrics.context.eq('main') & metrics.group.eq(s['group'])]
                          for a, s in selection.items()])
    selected.to_csv(out / 'selected_test_metrics.csv', index=False)
    summary = selected.groupby('algorithm')[['AP', 'precision_top10', 'recall_top10', 'F1']].mean()
    summary.to_csv(out / 'selected_macro_metrics.csv')
    baselines = pd.read_csv(out / 'baselines.csv')
    baseline_summary = baselines[baselines.delay.eq(1)].groupby('baseline')[['AP', 'precision_top10', 'recall_top10']].mean()
    baseline_summary.to_csv(out / 'baseline_macro_metrics.csv')

    fig, ax = plt.subplots(figsize=(8, 4.8))
    positions = np.arange(3)
    ax.bar(positions, summary.loc[list(NAMES), 'AP'], color=['#4c78a8', '#f58518', '#54a24b'])
    styles = [('#666666', '--'), ('#9c755f', ':'), ('#b279a2', '-.'), ('#79706e', (0, (5, 2, 1, 2)))]
    for (name, row), (color, style) in zip(baseline_summary.iterrows(), styles):
        ax.axhline(row.AP, color=color, linestyle=style, linewidth=1.2,
                   label=f"{name.replace('_', ' ')} ({row.AP:.3f})")
    for position, value in zip(positions, summary.loc[list(NAMES), 'AP']):
        ax.text(position, value + .002, f'{value:.3f}', ha='center', fontsize=10)
    ax.set_xticks(positions, list(NAMES.values()))
    ax.set_ylabel('Mean of four regional average precision scores')
    ax.set_title('2025 temporal test: feature groups chosen using 2024 only')
    ax.set_ylim(0, .22)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.16), ncol=2)
    save(fig, '01_model_comparison.png')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name in NAMES:
        vals = metrics[(metrics.algorithm.eq(name)) & metrics.context.eq('main')].groupby('group').AP.mean()
        axes[0].plot(range(3), vals.reindex(['A_local', 'B_regional', 'C_neighbors']), marker='o', label=NAMES[name])
        chosen = metrics[(metrics.algorithm.eq(name)) & metrics.context.eq('main') & metrics.group.eq(selection[name]['group'])]
        other = metrics[(metrics.algorithm.eq(name)) & metrics.context.eq('delay')]
        d = pd.concat([chosen, other]).groupby('delay').AP.mean().reindex([0, 1, 2])
        axes[1].plot([0, 1, 2], d, marker='o', label=NAMES[name])
    axes[0].set_xticks(range(3), ['Local', '+ Regional', '+ Neighbors'])
    axes[0].set_title('Feature comparison at one-month delay')
    axes[1].set_title('Feature group fixed; parameters retuned per delay')
    axes[1].set_xticks([0, 1, 2]); axes[1].set_xlabel('Complete months withheld')
    for ax in axes:
        ax.set_ylabel('Four-region mean AP'); ax.legend(fontsize=8)
    save(fig, '02_features_and_delays.png')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, layout='constrained')
    main_c = metrics[metrics.context.eq('main') & metrics.group.eq('C_neighbors')]
    ext = metrics[metrics.context.eq('external')]
    for ax, values, title in [(axes[0], main_c, 'All four regions used in training'), (axes[1], ext, 'Test region excluded from training and tuning')]:
        table = values.pivot(index='algorithm', columns='region', values='AP').reindex(index=list(NAMES), columns=list(REGIONS))
        im = ax.imshow(table, cmap='Blues', vmin=0, vmax=max(main_c.AP.max(), ext.AP.max()))
        ax.set_xticks(range(4), ['Phila.', 'Milw.', 'Colum.', 'Twin Cities'], rotation=20)
        ax.set_yticks(range(3), list(NAMES.values())); ax.set_title(title, fontsize=11)
        ax.tick_params(axis='y', labelleft=ax is axes[0])
        for i in range(3):
            for j in range(4):
                value = table.iloc[i, j]
                color = 'white' if value > .17 else 'black'
                ax.text(j, i, f'{value:.3f}', ha='center', va='center', fontsize=10, color=color)
    fig.colorbar(im, ax=axes, shrink=.8, label='Average precision')
    save(fig, '03_cross_region_generalization.png')
    transfer = ext[['algorithm', 'region', 'AP']].merge(main_c[['algorithm', 'region', 'AP']], on=['algorithm', 'region'], suffixes=('_external', '_pooled'))
    transfer['AP_change_external_minus_pooled'] = transfer.AP_external - transfer.AP_pooled
    transfer.to_csv(out / 'transfer_comparison.csv', index=False)

    panel, _, excluded = load_panel()
    geo = load_geometry(panel)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    audit = []
    for ax, region in zip(axes.ravel(), REGIONS):
        s = panel[panel.region.eq(region) & panel.date.dt.year.ge(2022)].groupby('date').filings.sum()
        ax.plot(s.index, s.to_numpy(), color='#4c78a8')
        ax.axvline(pd.Timestamp('2024-01-01'), color='#888888', linestyle='--', linewidth=.8)
        ax.axvline(pd.Timestamp('2025-01-01'), color='#888888', linestyle='--', linewidth=.8)
        ax.set_title(LABELS[region]);ax.set_ylabel('Mapped monthly filings')
        bad = excluded[excluded.region.eq(region) & excluded.date.dt.year.between(2022, 2025)]
        for year in range(2022, 2026):
            m = panel[panel.region.eq(region) & panel.date.dt.year.eq(year)].filings.sum()
            u = bad[bad.date.dt.year.eq(year) & bad.reason.eq('unmapped or sealed')].filings.sum()
            w = bad[bad.date.dt.year.eq(year) & bad.reason.eq('water-only tract')].filings.sum()
            audit.append({'region': region, 'year': year, 'mapped_filings': int(m), 'unmapped_filings': int(u), 'water_filings': int(w),
                          'unmapped_fraction': float(u / (m + u + w)) if m + u + w else np.nan})
    fig.autofmt_xdate();fig.tight_layout()
    save(fig, '04_monthly_history.png')
    pd.DataFrame(audit).to_csv(out / 'coverage_by_year.csv', index=False)

    best_algorithm = selected.groupby('algorithm').validation_macro_AP.mean().idxmax()
    group = selection[best_algorithm]['group']
    p = pd.read_csv(out / 'predictions' / f'main_{best_algorithm}_{group}.csv.gz', dtype={'GEOID': str}, parse_dates=['date'])
    month = pd.Timestamp(DESIGN['map_month'])
    p = p[p.date.eq(month)].copy()
    subtitle = f"September 2025 | {NAMES[best_algorithm]} selected using 2024 validation | 1,509 land tracts"
    map_panels(geo, p, 'filings', 'Observed eviction filing counts', subtitle, '05_observed_filings_map.png',
               norm=Normalize(vmin=0, vmax=float(p.filings.max())), color_label='Mapped filings in the month')
    map_panels(geo, p, 'score', 'Predicted score for a local filing surge', subtitle, '06_surge_prediction_map.png',
               norm=Normalize(vmin=0, vmax=1), color_label='Model score (not calibrated household risk)')
    p['selected_top10'] = False
    for _, sub in p.groupby('region'):
        take = sub.sort_values(['score', 'GEOID'], ascending=[False, True]).head(int(np.ceil(len(sub) * .1))).index
        p.loc[take, 'selected_top10'] = True
    p['error_category'] = np.select([p.target.eq(1) & p.selected_top10, p.target.eq(1), p.selected_top10], [3, 2, 1], default=0)
    colors = ['#ededed', '#f2b05e', '#c73d3d', '#2f73ae']
    legend = [Patch(facecolor=c, label=l) for c, l in zip(colors, ['Not selected, no surge', 'Selected, no surge', 'Missed surge', 'Selected, observed surge'])]
    map_panels(geo, p, 'error_category', 'Monthly top 10 percent selection and observed surges', subtitle,
               '07_prediction_errors_map.png', cmap=ListedColormap(colors), norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4), legend=legend)
    q0 = pd.read_csv(out / 'predictions' / f'delay0_{best_algorithm}.csv.gz', dtype={'GEOID': str}, parse_dates=['date'])
    q2 = pd.read_csv(out / 'predictions' / f'delay2_{best_algorithm}.csv.gz', dtype={'GEOID': str}, parse_dates=['date'])
    delta = q2[q2.date.eq(month)].merge(q0[q0.date.eq(month)][['region','GEOID','score']], on=['region','GEOID'], suffixes=('_2','_0'))
    delta['difference'] = delta.score_2 - delta.score_0
    span = max(float(delta.difference.abs().max()), .01)
    map_panels(geo, delta, 'difference', 'Change in surge score when recent records are withheld',
               'September 2025 | Two-month minus zero-month delay | Models separately tuned on 2024',
               '08_delay_difference_map.png', cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-span, vcenter=0, vmax=span), color_label='Score difference (includes retuning)')
    p.to_csv(out / 'map_example_2025_09.csv', index=False)
    (out / 'map_selection.json').write_text(json.dumps({'algorithm': best_algorithm, 'group': group, 'selected_on': '2024 macro AP', 'month': str(month.date())}, indent=2))
    print(summary.to_string(), flush=True)
    print('Eight figures generated.', flush=True)
