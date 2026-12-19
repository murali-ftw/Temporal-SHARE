"""Independent checks of the rebuilt panel: vs the weekly file's quantity columns, and labels vs raw CSV rows."""
import json, numpy as np, pandas as pd, polars as pl
from data import *
ch = channel_order(); p = build_panel(load_events(), ch); out = {"channels": len(ch)}
w = pl.read_csv(D + "channel_performance_weekly.csv", columns=["channel_id", "week_start", "qty_ordered", "qty_received"])
assert w.height == len(ch) * N_WEEKS
w = w.join(pl.DataFrame({"channel_id": ch, "c": range(len(ch))}), on="channel_id").sort("c", "week_start")
for f in ("qty_ordered", "qty_received"):
    a, b = w[f].to_numpy().reshape(len(ch), N_WEEKS), p.x[:, :, FEATS.index(f)]; nz = (a != 0) | (b != 0)
    out[f + " cells equal to weekly file (non-zero cells)"] = float((a == b)[nz].mean()); out[f + " cells differing"] = int((a != b).sum())
po = pd.read_csv(D + "po_lines.csv", parse_dates=["created_ts", "original_promise_date"], usecols=["po_line_id", "channel_id", "qty_ordered", "created_ts", "original_promise_date", "recorded_ts"])
g = pd.read_csv(D + "grn_lines.csv", usecols=["po_line_id", "qty_received", "event_ts", "recorded_ts"], parse_dates=["event_ts"])
j = po.merge(g, on="po_line_id", suffixes=("", "_g")); j["known"] = pd.concat([pd.to_datetime(j.recorded_ts.str[:10]), pd.to_datetime(j.recorded_ts_g.str[:10])], axis=1).max(axis=1)
Y = {t: labels(p, t, N_WEEKS - 1) for t in TARGETS}; r = np.random.default_rng(5); bad = n = seen = 0
po_g, j_g = dict(tuple(po.groupby("channel_id"))), dict(tuple(j.groupby("channel_id")))
for _ in range(4000):
    c, t = int(r.integers(len(ch))), int(r.integers(60, N_WEEKS - 5)); lo = pd.Timestamp(week_start(t + 1)); hi = lo + pd.Timedelta(weeks=4); l4 = hi - pd.Timedelta(weeks=1)
    a, b = po_g.get(ch[c], po[:0]), j_g.get(ch[c], j[:0])
    e = {"activity": float(((a.created_ts >= lo) & (a.created_ts < hi)).any())}
    for s, col in (("", "known"), ("_orderweek", "created_ts")):
        k = b[(b[col] >= l4) & (b[col] < hi)]
        e["fill_rate" + s] = k.qty_received.sum() / k.qty_ordered.sum() if len(k) else np.nan
        e["lead_time_ratio" + s] = ((k.event_ts - k.created_ts).dt.days / (k.original_promise_date - k.created_ts).dt.days).mean() if len(k) else np.nan
    for k, v in e.items(): n += 1; seen += v == v; bad += not np.isclose(v, Y[k][c, t], equal_nan=True, atol=1e-5)
out["brute-force labels checked"], out["of which observed"], out["mismatches"] = n, int(seen), int(bad)
json.dump(out, open("results/panel_verification.json", "w"), indent=1); print(json.dumps(out, indent=1))
