# Factual experiment notes — 2026-11-30

These are reference-output notes, not student-authored report or poster text. All numbers below come from the saved CSVs and are rounded only for display.

## Main comparison

One-month reporting delay; feature group and parameters selected using January–October 2024; all twelve 2025 months tested. Each metric is averaged equally over the four study regions. Top-10% budgets are applied separately within each region and month.

| Algorithm | Validation-selected features | Test AP | Precision at top 10% | Recall at top 10% | F1 at validation threshold |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic regression | Local + regional + neighbors | 0.1906 | 0.2076 | 0.2121 | 0.2469 |
| KNN | Local | 0.1957 | 0.2030 | 0.2175 | 0.2664 |
| Random forest | Local | 0.1970 | 0.1975 | 0.2136 | 0.2729 |

The strongest simple ranking baseline by mean AP is latest observed filing count (0.1698), followed by six-month historical volume (0.1581). Recent growth scores 0.1230 and previous surge 0.1130. Differences have not been assessed for statistical significance; the RF–KNN gap is about 0.0013 AP.

## Reporting delays

Feature groups remain fixed at their main validation-selected values. Hyperparameters are separately tuned on validation data for each delay. Consequently this compares complete modeling procedures, not a causal effect of withholding records with a fixed fitted estimator.

| Algorithm | Delay 0 AP | Delay 1 AP | Delay 2 AP |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.2440 | 0.1906 | 0.1767 |
| KNN | 0.2449 | 0.1957 | 0.1978 |
| Random forest | 0.2399 | 0.1970 | 0.1951 |

Performance is lower at delays 1 and 2 than at delay 0 for these runs. It does not decrease monotonically in every algorithm. Adding regional and neighbor features also does not universally improve test AP; see the complete feature comparisons rather than selecting only favorable examples.

## External transfer

C features are fixed for all transfer comparisons. A held-out region contributes neither training nor validation samples. Its own permitted past counts can still form test predictors. This is transfer to a region with historical filing data, not prediction in a region with no historical data.

| Held-out region | Logistic AP | KNN AP | Random forest AP |
| --- | ---: | ---: | ---: |
| Philadelphia County | 0.1273 | 0.1143 | 0.1280 |
| Milwaukee County | 0.2711 | 0.1827 | 0.2297 |
| Franklin County | 0.2619 | 0.2057 | 0.1745 |
| Hennepin + Ramsey Counties | 0.1354 | 0.1491 | 0.1668 |

Compare these values with the corresponding pooled C models in `transfer_comparison.csv`, not with a different feature group. AP also depends on event prevalence, so a high AP in one region does not establish that the region is inherently easier to predict.

## Data and interpretation limits

- 1,509 land tracts; 54,324 candidate tract-month rows in 2023–2025. Label-availability embargoes leave 15,090 training rows, 15,090 validation rows and 18,108 test rows.
- The source lists one additional Milwaukee water-only tract. Its one October 2025 filing is excluded and audited. Sealed/unmapped records are also excluded; coverage differs across regions and years.
- Fixed surge labels measure local increases in court filings, not executed evictions, individual tenant risk, causal mechanisms or intervention effectiveness.
- Current-vintage revised data are used. Simulated reporting delays do not reconstruct original publication dates.
- The first diagnostic run lacked the year-end label embargo. Its test output was seen before that methodology correction; it is retained as superseded diagnostic evidence. The revised results are not an untouched independent confirmation dataset.
- No calibrated probability claim, statistical significance claim, uncertainty interval or demonstrated deployment benefit is made. Repeated tract observations and spatial dependence matter for any future uncertainty analysis.
- September 2025 was the fixed map example. Logistic regression was selected for those maps by validation AP, not by test AP. The map score is not a calibrated household probability.

## Reproduction evidence

`experiment_completion.json` records all 27 completed settings. `validation_trials.json`, `split_audit.csv`, the source hashes and `environment.json` support reproduction. Nine integrity tests check information timing, labels, missing records, graph weights, held-out separation and regional/monthly budgets. All newly generated code is attributed in `docs/PROVENANCE.md`.
