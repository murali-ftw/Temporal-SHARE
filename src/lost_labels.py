"""Secondary targets (outcome of the PO placed in week t0+4): which training labels are lost because the receipt
was not recorded by the cutoff. Two readings of the cutoff: (a) training end t0-gap, as the harness runs it;
(b) the forecast time t0. Also: PO lines with no receipt."""
import json, numpy as np, polars as pl
import harness as H
from data import *
ev = load_events(); ch = channel_order(); p = build_panel(ev, ch)
c, ew, kw, q, rk = p.facts["po"]; gc, gew, gk, fr, lt, _ = p.facts["grn"]
po = pl.DataFrame({"c": c, "ew": ew}); g = pl.DataFrame({"c": gc, "ew": gew, "k": gk, "fill": fr, "ltr": lt})
j = g.join(po, on=["c", "ew"]).with_columns(lead_weeks=pl.col("k") - pl.col("ew"))
out = {"po_lines": len(c), "no_receipt_share_all": float((rk >= 10 ** 6).mean())}
yr = np.array([week_start(min(int(w), N_WEEKS - 1)).year for w in ew])
out["no_receipt_share_by_created_year"] = {int(y): round(float((rk[yr == y] >= 10 ** 6).mean()), 4) for y in np.unique(yr)}
tr = H.TEST
out["no_receipt_share_created_in_test_target_weeks"] = float((rk[np.isin(ew, [t + HORIZON for t in tr])] >= 10 ** 6).mean())
res = {}
for G in (8, 13):
    for reading in ("a_cutoff_is_training_end", "b_cutoff_is_forecast_time"):
        rows = []
        for t0 in tr:
            cut = t0 - G; asof = cut if reading.startswith("a") else t0
            tw = (cut - HORIZON - np.arange(H.TRAIN_SPAN)) + HORIZON            # training target weeks
            s = j.filter(pl.col("ew").is_in(tw.tolist()))
            lost, kept = s.filter(pl.col("k") > asof), s.filter(pl.col("k") <= asof)
            rows.append((len(s), lost, kept))
        L = pl.concat([r[1] for r in rows]); K = pl.concat([r[2] for r in rows]); n = sum(r[0] for r in rows)
        d = lambda t, col: [round(float(t[col].quantile(x)), 3) for x in (.1, .5, .9)] if t.height else None
        res[f"gap{G}_{reading}"] = {"labels_lost_share": round(L.height / n, 4), "lost": L.height, "total": n,
            "lead_weeks_p10_p50_p90_lost": d(L, "lead_weeks"), "lead_weeks_p10_p50_p90_kept": d(K, "lead_weeks"),
            "ltr_p10_p50_p90_lost": d(L, "ltr"), "ltr_p10_p50_p90_kept": d(K, "ltr"),
            "mean_fill_lost": round(float(L["fill"].mean()), 4) if L.height else None, "mean_fill_kept": round(float(K["fill"].mean()), 4),
            "share_fill_below_1_lost": round(float((L["fill"] < 1).mean()), 4) if L.height else None, "share_fill_below_1_kept": round(float((K["fill"] < 1).mean()), 4),
            }
out["lost_training_labels"] = res
# train_median value for secondary fill_rate at each test origin (the earlier 'best simple' model)
out["train_median_fill_rate_orderweek_by_origin"] = {str(week_start(t)): float(np.nanmedian(labels(p, "fill_rate_orderweek", t - 13)[:, t - 13 - HORIZON - np.arange(H.TRAIN_SPAN)])) for t in tr}
json.dump(out, open("results/lost_labels.json", "w"), indent=1); print(json.dumps(out, indent=1))
