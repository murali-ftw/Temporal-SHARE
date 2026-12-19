# Temporal-encoder benchmark: series and harness (Synthetic dataset)

Run from the project folder with `venv/bin/python`:

| Command | Output in `results/` |
|---|---|
| `src/check_weekly_alignment.py` | `weekly_alignment.json` |
| `src/verify_panel.py` | `panel_verification.json` |
| `src/run.py --target T` (one process per target; `NTHREADS` sets LightGBM/BLAS threads) | `parts/runs_T.csv` (one row per fit), `parts/tuning_T.json` |
| `src/summarise.py` | `runs.csv`, `tables.md`, `table_{all,open,live}.csv`, `seasonality.csv`, `diagnostics.csv`, `tuning_edges.json` |
| `src/lost_labels.py` | `lost_labels.json` |
| `src/test_leakage.py A --origins 12` and `B` | `leakage_A.json`, `leakage_B.json` |

## Time convention
- Weeks start on Monday; week 0 is 2016-01-04. Origin t0 is the end of week t0.
- A fact sits in week max(event week, recorded week). Facts that join two rows need both to be recorded.
- Training uses nothing recorded after week t0-gap, labels included. The gap is 8 weeks; the secondary (order-week) targets use 13. Scaling and imputation use training weeks only.
- Tuning uses four 2024 origins, with labels recorded by the first test cutoff. One configuration per model and target is kept for all test origins.

## Tuning
Every tuned model (LightGBM, DLinear, open-PO) gets 18 trials: 3 rounds of 6, on the four 2024 validation origins.
After each round, a value range is widened outward wherever the best setting so far sits at its edge.

## Targets
- `activity`: any PO line created in weeks t0+1..t0+4. Evaluated on every channel.
- `fill_rate`, `lead_time_ratio` (primary): receipts that became known in week t0+4.
- `fill_rate_orderweek`, `lead_time_ratio_orderweek` (secondary): outcome of the PO placed in week t0+4.
- Open PO at t0: recorded, with no receipt known yet. "Live": an open PO created within the last 26 weeks.
- Lead-time ratio = (receipt date - created date) / (original promise date - created date).
- PO lines with no receipt have no fill rate. They are excluded, not counted as 0.

## Adding a model
Subclass `Model` in `models.py` and add it to `ALL`. `fit(batch)` and `predict(batch)` receive:
- `batch.X` [N, 52, 12]: standardised and imputed, feature order `data.FEATS`.
- `batch.mask` [N, 52, 3]: which values of `data.GAPPY` were really observed.
- `batch.hist`: per-channel history up to t0. `batch.c`: index into `nodes_channel.csv`. `batch.t`: origin week.
- `batch.y`: labels, in `fit` only.

Set `space = True` and define `sample(rng)` to be tuned; every tuned model gets 8 trials. `n_params()` is logged.
For LightGBM it counts leaf values plus splits.
