# Report 1: baselines, tuning and seasonality on the Synthetic dataset

Run date: 2026-12-18. Data: `db/Synthetic`, all 16,072 channels. Neural models were not run.
Source files in `results/` are named in each section.

## 1. Summary

- **Best model:** LightGBM is best or tied on every target except one.
- **The exception, secondary `fill_rate` (MAE):** a constant prediction of 1.0 wins. That constant is the training median.
  - LightGBM loses because its squared-error loss targets the mean, while MAE rewards the median.
  - Trained with MAE (L1) loss, LightGBM matches the constant.
  - No model beats the training mean on RMSE by more than about 2%.
  - There is little signal in the inputs for the fill rate of a PO that has not been placed yet.
- **Open-PO baseline:** weak on every target. It scores 0.549 ROC-AUC on activity and is close to the training mean on the regression targets.
- **Seasonality:** adding week-of-year and lag-52 inputs makes no measurable difference. Every 95% interval includes 0.
- **Lost labels:** the 13-week gap does not reduce lost training labels in this harness: 6.2% are lost, the same as with 8 weeks.
  - The lost labels are slow deliveries with lower fill.
  - Counting labels recorded by the forecast time t0 instead would cut the loss to 0.5%.
- **Tuning:** three of the five LightGBM targets reached the 18-trial cap with a setting still on a range edge.
- **Leakage tests:** A and B both pass on the final code.

## 2. Setup

| Item | Setting |
|---|---|
| Time unit | Weeks starting on Monday. Origin t0 is the end of week t0. |
| Inputs | 52-week lookback. A fact counts only from the week it became known: max(event week, recorded week). |
| Test origins | 8, every 6 weeks from 2025-01-06 to 2025-10-27 |
| Validation origins | 4: 2024-01-15, 2024-04-08, 2024-07-01, 2024-09-23 |
| Gap | 8 weeks for primary targets and activity, 13 weeks for secondary targets. Training uses nothing recorded after t0 − gap, labels included. |
| Training origins | Last 104 weeks before the cutoff. Activity every 4th week, regression every week. |
| Seeds | 0, 1, 2 |
| Tuning | 18 trials per tuned model, on the validation origins only. Selected by PR-AUC for activity and RMSE for the regression targets. |

**Targets** (horizon 4 weeks):

| Target | Definition |
|---|---|
| `activity` | Any PO line created in weeks t0+1..t0+4. Evaluated on all channels. |
| `fill_rate`, `lead_time_ratio` (primary) | From receipts that become known in week t0+4 |
| `fill_rate_orderweek`, `lead_time_ratio_orderweek` (secondary) | Outcome of the PO placed in week t0+4 |

- Lead-time ratio = (receipt date − created date) / (original promise date − created date).
- PO lines without a receipt have no fill rate. They are excluded, not counted as 0.

**Models.** All use the same fit/predict interface, splits, seeds and origins.

| Model | What it does |
|---|---|
| `train_mean`, `train_median` | Constant from the training labels (median for regression targets only) |
| `channel_mean` | Per-channel mean of the target known at t0. For activity: the Step-1 baseline, the share of weeks with a PO. |
| `last_value` | Latest target value known at t0. For activity: whether a PO was created in weeks t0−3..t0. |
| `seasonal_naive` | Target value from origin t0−52, if known at t0. Otherwise the training mean. |
| `open_po` | Logistic regression (activity) or ridge regression on 4 inputs: open-PO count, count of open POs created in the last 26 weeks, mean age, open quantity. |
| `dlinear` | Each of 15 input series (12 features + 3 observed-masks) split into moving-average trend and remainder, then one ridge-regularised linear map with squared loss. |
| `lightgbm` | Gradient-boosted trees on summary features of the same 52-week window. Includes week-of-year and lag-52 inputs; `max_bin=63`. |

## 3. Results on all channels

Mean ± standard deviation over the 8 test origins. Each origin's value is the mean over 3 seeds.
Source: `results/table_all.csv`.

**Activity** (16,072 channels per origin)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| train_mean | 0.500 ± 0.000 | 0.457 ± 0.072 |
| channel_mean | 0.661 ± 0.015 | 0.598 ± 0.081 |
| last_value | 0.547 ± 0.023 | 0.483 ± 0.079 |
| seasonal_naive | 0.553 ± 0.013 | 0.486 ± 0.080 |
| open_po | 0.549 ± 0.018 | 0.474 ± 0.080 |
| dlinear | 0.733 ± 0.016 | 0.679 ± 0.079 |
| **lightgbm** | **0.758 ± 0.014** | **0.711 ± 0.069** |

**Primary regression targets** (about 1,858 rows per origin)

| Model | `fill_rate` MAE | `fill_rate` RMSE | `lead_time_ratio` MAE | `lead_time_ratio` RMSE |
|---|---|---|---|---|
| train_mean | 0.231 ± 0.029 | 0.315 ± 0.036 | 0.460 ± 0.041 | 0.698 ± 0.054 |
| train_median | 0.162 ± 0.041 | 0.352 ± 0.048 | 0.441 ± 0.052 | 0.739 ± 0.064 |
| channel_mean | 0.220 ± 0.026 | 0.311 ± 0.034 | 0.473 ± 0.037 | 0.700 ± 0.051 |
| last_value | 0.232 ± 0.028 | 0.415 ± 0.026 | 0.547 ± 0.045 | 0.843 ± 0.048 |
| seasonal_naive | 0.229 ± 0.032 | 0.326 ± 0.040 | 0.477 ± 0.041 | 0.726 ± 0.051 |
| open_po | 0.229 ± 0.030 | 0.312 ± 0.036 | 0.432 ± 0.029 | 0.670 ± 0.051 |
| dlinear | 0.170 ± 0.020 | 0.251 ± 0.018 | 0.391 ± 0.020 | 0.589 ± 0.035 |
| **lightgbm** | **0.122 ± 0.019** | **0.216 ± 0.018** | **0.312 ± 0.023** | **0.499 ± 0.031** |

**Secondary regression targets** (about 1,941 rows per origin, 13-week gap)

| Model | `fill_rate` MAE | `fill_rate` RMSE | `lead_time_ratio` MAE | `lead_time_ratio` RMSE |
|---|---|---|---|---|
| train_mean | 0.234 ± 0.063 | 0.318 ± 0.080 | 0.442 ± 0.041 | 0.665 ± 0.086 |
| train_median | **0.170 ± 0.092** | 0.353 ± 0.104 | 0.442 ± 0.068 | 0.713 ± 0.105 |
| channel_mean | 0.229 ± 0.055 | 0.315 ± 0.073 | 0.464 ± 0.034 | 0.669 ± 0.076 |
| last_value | 0.223 ± 0.068 | 0.408 ± 0.065 | 0.585 ± 0.048 | 0.885 ± 0.058 |
| seasonal_naive | 0.233 ± 0.068 | 0.347 ± 0.083 | 0.490 ± 0.060 | 0.743 ± 0.103 |
| open_po | 0.233 ± 0.064 | 0.318 ± 0.081 | 0.441 ± 0.041 | 0.663 ± 0.085 |
| dlinear | 0.226 ± 0.074 | **0.313 ± 0.075** | 0.448 ± 0.069 | 0.660 ± 0.083 |
| lightgbm | 0.225 ± 0.072 | 0.315 ± 0.076 | **0.424 ± 0.047** | **0.637 ± 0.075** |

## 4. Results on channels with an open PO at t0

**Open PO** means a PO that is recorded but has no known receipt yet. Source: `results/table_open.csv`.

These channels make up most rows:

| Target group | Share of evaluated rows |
|---|---|
| Activity | 82.8% |
| Primary regression | 93.7% |
| Secondary regression | 90.8% |

**Lines that never receive anything stay open forever, so most of these channels hold stale open POs.**
This table therefore differs little from the full one.

| Model | Activity ROC-AUC / PR-AUC | `fill_rate` MAE / RMSE | `lead_time_ratio` MAE / RMSE | sec. `fill_rate` MAE / RMSE | sec. `lead_time_ratio` MAE / RMSE |
|---|---|---|---|---|---|
| train_mean | 0.500 / 0.476 | 0.235 / 0.320 | 0.466 / 0.713 | 0.235 / 0.320 | 0.445 / 0.673 |
| train_median | – | 0.167 / 0.358 | 0.456 / 0.761 | 0.172 / 0.355 | 0.448 / 0.721 |
| channel_mean | 0.629 / 0.598 | 0.223 / 0.316 | 0.479 / 0.714 | 0.229 / 0.317 | 0.468 / 0.676 |
| last_value | 0.530 / 0.492 | 0.236 / 0.419 | 0.558 / 0.856 | 0.228 / 0.413 | 0.592 / 0.895 |
| seasonal_naive | 0.532 / 0.493 | 0.233 / 0.331 | 0.484 / 0.742 | 0.234 / 0.349 | 0.495 / 0.751 |
| open_po | 0.524 / 0.477 | 0.236 / 0.317 | 0.450 / 0.690 | 0.235 / 0.319 | 0.446 / 0.670 |
| dlinear | 0.707 / 0.674 | 0.172 / 0.252 | 0.402 / 0.604 | 0.228 / 0.314 | 0.453 / 0.666 |
| lightgbm | 0.734 / 0.706 | 0.122 / 0.215 | 0.323 / 0.513 | 0.226 / 0.316 | 0.428 / 0.642 |

Standard deviations are in the CSV file.

**Live subset.** I added a second subset: open POs created within the last 26 weeks, about the 99th-percentile lead time.
It covers 56.6% of activity rows, 78.9% of primary rows and 72.7% of secondary rows. The model ranking is the same.
LightGBM scores:

| Target | LightGBM, live subset |
|---|---|
| Activity | 0.714 ROC-AUC |
| `fill_rate` | 0.120 MAE |
| `lead_time_ratio` | 0.337 MAE |

Source: `results/table_live.csv`.

## 5. Why LightGBM loses on secondary `fill_rate`

- **The constant:** the "best simple" model in the earlier run, and in this one, is `train_median`. The training median is exactly 1.0 at all 8 origins, because about 80% of delivered POs are filled completely.
- **The test:** LightGBM was re-run with its tuned settings, changing one thing at a time. These diagnostic runs are not tuned themselves.

Source: `results/diagnostics.csv`.

| Variant | MAE | RMSE |
|---|---|---|
| train_median (constant 1.0) | 0.170 ± 0.092 | 0.353 ± 0.104 |
| LightGBM, squared-error loss (as tuned) | 0.225 ± 0.072 | 0.315 ± 0.076 |
| LightGBM, MAE (L1) loss | 0.170 ± 0.092 | 0.352 ± 0.104 |
| LightGBM + channel target mean, last and lag-52 values | 0.222 ± 0.068 | 0.312 ± 0.073 |
| LightGBM, MAE loss + target history | 0.170 ± 0.092 | 0.352 ± 0.104 |
| channel_mean | 0.229 ± 0.055 | 0.315 ± 0.073 |

**Conclusion:** the loss comes mainly from the mismatch between training loss and metric.

- **Loss and metric:** squared error predicts the conditional mean, while MAE rewards the median.
- **Features:** adding the channel's own target history changes almost nothing, so the feature set is not what holds the model back.
- **Signal:** the remaining gap is a lack of signal. On RMSE the best model beats the training mean by about 2% (0.313 vs 0.318).

## 6. Lost training labels on the secondary targets

A secondary label is lost when the PO's receipt was not recorded by the label cutoff. Source: `results/lost_labels.json`.

The table pools the training labels of all 8 test origins.

| Gap | Label cutoff | Lost share | Lost / total |
|---|---|---|---|
| 8 | training end (t0 − 8) | 6.16% | 94,361 / 1,531,873 |
| 8 | forecast time t0 | 1.19% | 18,279 / 1,531,873 |
| **13** | **training end (t0 − 13), as run** | **6.21%** | **95,025 / 1,529,847** |
| 13 | forecast time t0 | 0.51% | 7,840 / 1,529,847 |

Characteristics of the lost labels, with a 13-week gap and the label cutoff at training end:

| | Lost | Kept |
|---|---|---|
| Lead time, weeks (10th / 50th / 90th percentile) | 3 / 8 / 21 | 2 / 4 / 11 |
| Lead-time ratio (10th / 50th / 90th percentile) | 0.55 / 1.17 / 2.90 | 0.41 / 0.73 / 1.63 |
| Mean fill rate | 0.748 | 0.874 |
| Share with fill below 1 | 34.8% | 19.0% |

The lost labels are slow deliveries that are also short-filled more often. Dropping them biases training toward fast, complete deliveries.

**The gap length doesn't affect this.** The loss depends on how old a label is relative to the cutoff. With the cutoff at training end, a longer gap only moves the training window back. Only a cutoff at the forecast time reduces the loss.

## 7. Seasonality check

LightGBM was run with and without week-of-year and lag-52 inputs, on the four 2024 validation origins with 3 seeds each.

- **Difference:** with minus without, with a 95% t-interval across origins (3 degrees of freedom).
- **Sign:** a positive difference is better for AUC; a negative one is better for MAE and RMSE.

Source: `results/seasonality.csv`.

| Target | Metric | With | Difference | 95% interval | Per origin |
|---|---|---|---|---|---|
| activity | ROC-AUC | 0.745 | +0.005 | −0.002 to +0.013 | +0.012, +0.004, +0.001, +0.005 |
| activity | PR-AUC | 0.651 | +0.008 | −0.002 to +0.018 | +0.016, +0.010, +0.002, +0.005 |
| fill_rate | MAE | 0.100 | −0.002 | −0.011 to +0.008 | −0.008, −0.004, −0.001, +0.006 |
| fill_rate | RMSE | 0.191 | −0.001 | −0.003 to +0.002 | −0.003, +0.001, +0.001, −0.001 |
| lead_time_ratio | MAE | 0.287 | +0.001 | −0.004 to +0.006 | −0.002, −0.001, +0.001, +0.005 |
| lead_time_ratio | RMSE | 0.483 | +0.000 | −0.002 to +0.003 | −0.001, −0.001, +0.002, +0.001 |

- No interval excludes 0.
- Activity improved at all 4 origins, but by at most 0.012 ROC-AUC.

## 8. Tuning

- **Budget:** every tuned model got the same budget of 18 trials, as 3 rounds of 6 random draws.
- **Widening:** after each round, a parameter range was extended outward wherever the best setting so far sat on its edge.
- **Natural bounds:** these can't be widened, for example `colsample_bytree` = 1.0 and `reg_lambda` = 0.

Source: `results/tuning_edges.json`.

| Target | LightGBM best setting | Edges left after round 3 |
|---|---|---|
| activity | num_leaves 127, learning_rate 0.03, n_estimators 800, min_child_samples 100, colsample 0.312, reg_lambda 1 | none |
| fill_rate | 63, 0.03, 1600, 100, 1.0, 1 | n_estimators upper edge (cap reached); colsample at natural bound |
| lead_time_ratio | 63, 0.03, 1600, 100, 1.0, 1 | n_estimators upper edge (cap reached); colsample at natural bound |
| fill_rate_orderweek | 15, 0.03, 400, 500, 0.5, 0 | reg_lambda at natural bound only |
| lead_time_ratio_orderweek | 63, 0.03, 400, 500, 1.0, 1 | learning_rate lower edge, n_estimators upper edge (cap reached); colsample at natural bound |

- **LightGBM:** the edge criterion was not met for primary `fill_rate`, primary `lead_time_ratio` and secondary `lead_time_ratio`. These may gain from more trials.
- **DLinear:** the ridge penalty `alpha` ended on its lower edge for activity, `lead_time_ratio` and secondary `lead_time_ratio`. Secondary `lead_time_ratio` also ended with the kernel on its upper edge.
- **Open-PO:** its strength setting `C` ended on its lower edge for activity, `fill_rate` and `lead_time_ratio`.

Average cost per test fit:

| Target | LightGBM parameters | LightGBM seconds | DLinear parameters | Open-PO parameters |
|---|---|---|---|---|
| activity | 202,400 | 24.8 | 1,561 | 5 |
| fill_rate | 200,000 | 21.0 | 1,561 | 5 |
| lead_time_ratio | 200,000 | 22.5 | 1,561 | 5 |
| fill_rate_orderweek | 11,600 | 7.8 | 1,561 | 5 |
| lead_time_ratio_orderweek | 50,000 | 9.9 | 1,561 | 5 |

- **LightGBM parameters** = leaf values + split thresholds.
- **Timing:** the five targets ran as parallel processes with fixed thread counts, so times are only comparable within a target.

## 9. Data facts

**PO lines with no receipt:** 3.14% of 1,063,256. By year the PO was created:

| 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.6% | 1.9% | 1.9% | 2.0% | 2.3% | 2.2% | 2.2% | 2.0% | 2.3% | 3.1% | 51.6% |

- 2026 orders were still open when the data ends.
- For POs created in the test target weeks, the share is 3.2%.

**Idle share:**
- 87.6% of all channel-weeks have no PO created.
- 54.3% of channels have no PO in the 4-week window at the test origins, ranging from 43% to 67% by origin.
- 738 channels never order.

## 10. Leakage tests (final code)

**Test A** alters every source row recorded after t0, and adds new rows. It then rebuilds the data and checks that inputs are unchanged.

- It also alters rows recorded after each training cutoff (t0 − 8 and t0 − 13), and checks the training labels and history arrays up to that cutoff.
- A control builder that places facts at their event date must fail the same test.
- Source: `results/leakage_A.json`.

Result: **passed** at all 12 origins (8 test, 4 validation). Raw panel, model inputs, history arrays and training labels for all five targets were identical. The control was caught.
```
{'passed': True, 'channels': 16072, 'leaky_control_caught': True, 'seconds': 239.6}
```

**Test B** trains LightGBM on shuffled activity labels, 5 shuffles at each of the 8 test origins.

- Pass criterion, fixed before running: the mean ROC-AUC is within 0.02 of 0.5.
- Source: `results/leakage_B.json`.

Result: **passed**. Mean 0.498, standard deviation 0.019, range 0.459 to 0.550, over 40 runs. With true labels, ROC-AUC was 0.725 to 0.771.

**Fixes made during this run:**

- **Test A first failed.** The lag-52 lookup for the secondary targets assumed one outcome per channel and order week. The real data satisfies this, but the tampered data did not, and a later outcome overwrote an earlier known one.
  - The lookup now keeps the earliest-known outcome.
  - The receipt join now takes the first receipt per PO and keeps row order explicitly.
- **The main runs used the pre-fix code.** On the real data, all 20 history arrays and the receipt weeks are bit-identical before and after the fix, so their results stand.

## 11. Deviations and open decisions

1. **13-week gap and label cutoff.** As run, the label cutoff is the training end, so the gap does not reduce lost labels (Section 6).
   - **Decision needed:** should training labels count if recorded by the forecast time t0? That reading is still causal, but it changes the Step-1 rule.
2. **Validation labels for the secondary targets.** With a 13-week gap, the first test cutoff (2024-10-07) falls before the last validation target week (2024-10-21), so that origin would have no labels.
   - For these two targets, tuning used labels recorded by the first test origin, 2025-01-06. The primary targets keep labels recorded by the first test cutoff, 2024-11-11.
3. **Meaning of "open PO".** Never-received lines stay open forever.
   - **Additions:** a "live" count and live-subset table (Section 4). The open-PO baseline uses the live count as its fourth input.
   - **Decision needed:** should "open" be redefined?
4. **LightGBM feature changes since Step 2:** lag-52 inputs added (needed for the seasonality check) and `max_bin=63` (for speed).

## 12. What ran and what did not

**Ran:**
- 8 models × 5 targets × 8 test origins × 3 seeds;
- tuning with 18 trials per tuned model;
- the seasonality check;
- the secondary `fill_rate` diagnostics;
- the lost-label analysis;
- leakage tests A and B.

All 2,074 fits are logged in `results/runs.csv` with seed, origin, parameter count, training time and tuning trials; none of those fields is missing.

**Not done:**
- Tuning beyond the 18-trial cap. Three LightGBM targets still had a setting on an edge.
- Measuring how often the lag-52 value exists for seasonal naive. Where it is missing, the model falls back to the training mean.
- Neural models (out of scope).

## 13. Files

| File | Contents |
|---|---|
| `results/tables.md`, `results/table_{all,open,live}.csv` | Model × target × metric tables |
| `results/runs.csv` | One row per fit, all stages |
| `results/seasonality.csv` | Seasonality check |
| `results/diagnostics.csv` | Secondary `fill_rate` diagnostics |
| `results/lost_labels.json` | Lost-label analysis and no-receipt shares |
| `results/tuning_edges.json` | Search ranges, best settings, edge status |
| `results/leakage_A.json`, `results/leakage_B.json` | Leakage test outputs |
| `results/step2_v1/` | Previous run (Steps 1–2) |
| `src/` | Code; see `src/README.md` |
