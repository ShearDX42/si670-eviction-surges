# Neighborhood eviction filing surges across four US regions

SI 670 Fall 2026, team `solow`. This repository contains an explicitly attributed AI-assisted reference implementation, real experiment outputs, and reproducibility instructions. See [code provenance](docs/PROVENANCE.md) before using it in a course submission.

The task is to predict a local increase in **court filings**, not completed evictions or individual household risk. Four county-based areas are studied: Philadelphia County, Milwaukee County, Franklin County (Columbus), and Hennepin/Ramsey Counties (Twin Cities).

## Run on Windows PowerShell

```powershell
git clone https://github.com/ShearDX42/si670-eviction-surges.git
cd si670-eviction-surges
git switch codex/eviction-experiments-2026-11-30
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py all
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS/Linux, create a virtual environment with `python3 -m venv .venv` and replace the Python executable above with `.venv/bin/python`. Run stages separately with `download`, `prepare`, `features`, `experiments`, and `plots`. Do not run `all` again just to view existing output figures. Models run on CPU; no API key or GPU is needed.

## Data and sample definition

- Eviction Lab public monthly CSVs: [download index](https://evictionlab.org/eviction-tracking/get-the-data/) and the linked official `dev.evictionlab.org` files.
- Census Bureau [2020 cartographic tract boundaries](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2020.html).
- Download URLs, retrieval timestamps, byte sizes, and SHA-256 hashes are in `data/source_manifest.json`. Downloads are cached; deleting a raw file and rerunning `download` retrieves a new snapshot. Source data can be revised, so a new snapshot may not reproduce the recorded results.
- The source CSVs list 1,510 tracts. Milwaukee water-only tract `55079990000` lacks a cartographic land boundary and is excluded, with its one 2025 filing recorded separately. The analysis therefore uses **1,509 land tracts**, 54,324 candidate tract-month rows in 2023-2025, and 2022 historical predictors.
- Rows marked `sealed`, other unmapped observations, and the water tract are audited separately. They are never allocated to neighborhoods or imputed as zero. Missing tract-month observations cause a failure rather than silent zero filling.
- Only observed `filings_2020` counts are read as outcomes. Despite its legacy name, this column covers multiple years. Snapshot baseline columns and inferred demographic columns are not model inputs.

## Fixed label and predictors

For target month m, the reference mean is the tract's six months ending at m-2. A surge has at least five filings, at least 1.5 times that mean, and at least three filings above it. Labels are identical in all delay experiments.

Delay 0 permits inputs through m-1; delay 1 through m-2; delay 2 through m-3. Features comprise local lags and changes (A), regional mapped totals per tract and trends (B), and queen-contiguous neighbors' historical counts and past events (C). There are 28 features in C. No tract identifier, region identifier, target-month counts, fixed reference outcome metadata, or future baseline is passed to the estimators.

Neighbor relationships use Census 2020 polygons. An isolated tract receives zero neighbor aggregates plus its observed degree. No neighbors from outside the study counties are added.

## Temporal design

The prediction years remain 2023 training, 2024 validation, and 2025 test. To respect label availability for the January predictions under the maximum two-month delay, **fitting uses January-October 2023 and tuning uses January-October 2024**. November and December labels in those years are embargoed. All twelve 2025 months are evaluated. Counts are 15,090 training, 15,090 validation, and 18,108 test rows.

The estimator stays fixed during the 2025 evaluation, while predictors update monthly using only the permitted historical observations. StandardScaler is fitted only within each training pipeline. Hyperparameters, F1 thresholds, feature-group choices, and the displayed map model are selected using validation data only.

This is a retrospective current-vintage study with simulated reporting delays. It does not reconstruct the first-publication date or historical revisions of each filing record. An initial diagnostic run without the end-of-year label embargo is retained under `results/diagnostics/` and is explicitly superseded; it is not a second independent test set.

## Experiments and metrics

Twenty-seven settings are run:

1. Three algorithms (logistic regression, KNN, random forest) times A/B/C feature groups at delay 1: nine settings.
2. The validation-selected feature group per algorithm at delay 0 and delay 2: six settings. Parameters are tuned separately using validation data under the relevant delay.
3. Four leave-one-region-out experiments times three algorithms, with C features fixed in advance: twelve settings. The target region is absent from both training and tuning; its past filing history is still allowed when constructing test-month inputs.

Primary reporting uses AP separately by region and the equally weighted mean of the four AP values. Monthly top-10% precision/recall is calculated **within each region and month** with `ceil(0.1*n)` selections and stable GEOID tie breaking. Historical-volume, recent-growth, latest-count, and previous-event rankings are baselines. Probability calibration is not established; maps show classifier scores, not validated household probabilities.

## Outputs

- [Factual result notes](results/RESULTS_NOTES.md) and [Chinese delivery schedule](docs/SCHEDULE_ZH.md).
- `results/selected_macro_metrics.csv`: main validation-selected model comparison.
- `results/metrics_by_region.csv`: every final setting and regional result.
- `results/baselines.csv`, `baseline_macro_metrics.csv`: ranking baselines.
- `results/transfer_comparison.csv`: pooled C models versus excluded-region C models.
- `results/split_audit.csv`, `data_audit.csv`, `coverage_by_year.csv`, `label_audit.csv`, `spatial_audit.csv`: data and split evidence.
- `results/validation_trials.json`, `selected_models.json`, `environment.json`, `design.json`: reproducibility records.
- `results/figures/`: eight real data/model plots, including four map panels for September 2025. The month was fixed before the experiment.
- `results/predictions/` and `results/models/`: generated local files, ignored by Git to keep the repository small.

Tests check hidden/future-data invariance, fixed labels across delays, missing-month rejection, neighbor normalization, target exclusion, label embargoes, held-out-region separation, and monthly regional selection budgets.

## Related work and interpretation

- [Tabar et al., MARTIAN, IJCAI 2022](https://www.ijcai.org/proceedings/2022/719): tract-level future filing count forecasts.
- [Mashiat et al., FAccT 2024](https://arxiv.org/abs/2401.16440): property risk and outreach.
- [Philadelphia course project](https://musa-5080-fall-2025.github.io/portfolio-setup-MohamadAlAbbas-PhD/Final/Final_Slides.html): count prediction with spatial/temporal features.

The study asks about a local surge label, reporting-delay sensitivity, and cross-region transfer. Changing city or plotting a map alone is not a claim of novelty. Model associations do not establish why filings increase, and neighborhood forecasts do not identify individual tenants or measure intervention effects.

Use the factual results and figures as research material. The course requires student-authored written submissions and at least 75% student-written submitted code; this reference implementation does not itself satisfy that authorship requirement.
