"""Is each value in channel_performance_weekly.csv placed in the week it became known,
i.e. max(event week, recorded week)?  Compared with po_lines / grn_lines on sampled channels."""
import json, sys
import numpy as np, polars as pl
D = "db/Synthetic/"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
ts = lambda c: pl.col(c).str.slice(0, 10).str.to_date("%Y-%m-%d").alias(c)
wk = lambda c: pl.col(c).dt.truncate("1w")          # Monday weeks, as in the file
ids = pl.read_csv("graphs/synthetic/nodes_channel.csv")["id"].to_list()
S = sorted(np.random.default_rng(0).choice(ids, N, replace=False).tolist())
w = (pl.scan_csv(D + "channel_performance_weekly.csv", infer_schema_length=10000,
                 schema_overrides={c: pl.Float64 for c in ("qty_ordered", "qty_received", "fill_rate", "lead_time_ratio", "lead_time_actual_days")})
     .filter(pl.col("channel_id").is_in(S))
     .select("channel_id", "week_start", "qty_ordered", "qty_received", "is_active_week", "fill_rate", "lead_time_ratio", "lead_time_actual_days")
     .collect().with_columns(ts("week_start")))
po = (pl.read_csv(D + "po_lines.csv").filter(pl.col("channel_id").is_in(S))
      .with_columns(ts("created_ts"), ts("recorded_ts"), ts("original_promise_date")))
g = pl.read_csv(D + "grn_lines.csv").with_columns(ts("event_ts"), ts("recorded_ts")).select(
    "po_line_id", "qty_received", g_ev="event_ts", g_rec="recorded_ts")
j = po.join(g, on="po_line_id", how="left").with_columns(
    o_ev=wk("created_ts"), o_kn=pl.max_horizontal(wk("created_ts"), wk("recorded_ts")),
    r_ev=wk("g_ev"), r_kn=pl.max_horizontal(wk("g_ev"), wk("g_rec")),
    lead=(pl.col("g_ev") - pl.col("created_ts")).dt.total_days(),
    plan=(pl.col("original_promise_date") - pl.col("created_ts")).dt.total_days())
out = {"channels": N, "channel_weeks": w.height, "week_is_monday": bool((w["week_start"].dt.weekday() == 1).all())}

def cmp(col, key, val, name):
    """Cells where file or rebuilt series is non-zero: share that agree."""
    a = j.filter(pl.col(key).is_not_null()).group_by("channel_id", pl.col(key).alias("week_start")).agg(v=pl.col(val).sum())
    z = w.select("channel_id", "week_start", col).join(a, on=["channel_id", "week_start"], how="left").with_columns(pl.col("v").fill_null(0))
    z = z.filter((pl.col(col) != 0) | (pl.col("v") != 0))
    out[name] = round(float((z[col] == z["v"]).mean()), 4)
cmp("qty_ordered", "o_ev", "qty_ordered", "qty_ordered agrees, event week")
cmp("qty_ordered", "o_kn", "qty_ordered", "qty_ordered agrees, known week")
cmp("qty_received", "r_ev", "qty_received", "qty_received agrees, event week")
cmp("qty_received", "r_kn", "qty_received", "qty_received agrees, known week")

# fill_rate / lead_time_ratio, placed on the ORDER week of the PO whose outcome they describe?
c = j.group_by("channel_id", pl.col("o_ev").alias("week_start")).agg(
    q=pl.col("qty_ordered").sum(), r=pl.col("qty_received").sum(), n=pl.len(), nog=pl.col("g_ev").is_null().sum(),
    lead=pl.col("lead").mean(), ratio=(pl.col("lead") / pl.col("plan")).mean(), known=pl.col("r_kn").max())
z = w.filter("is_active_week").join(c, on=["channel_id", "week_start"], how="inner").with_columns(fr=pl.col("r") / pl.col("q"))
out["active rows"], out["active rows matched to a PO created that week"] = w["is_active_week"].sum(), z.height
full = z.filter(pl.col("nog") == 0)
out["fill_rate == that week's POs' final fill"] = round(float(((full["fill_rate"] - full["fr"]).abs() < 2e-3).mean()), 4)
out["lead_time_ratio == that week's POs' realised ratio (1 day tol)"] = round(float(((full["lead_time_actual_days"] - full["lead"]).abs() <= 1).mean()), 4)
d = (full["known"] - full["week_start"]).dt.total_days() / 7
out["weeks between file placement and outcome known: median, p90, max"] = [float(d.quantile(q)) for q in (.5, .9, 1)]
out["share of those rows placed before the outcome was known"] = round(float((d > 0).mean()), 4)
no = z.filter(pl.col("nog") == pl.col("n"))
out["active rows with no receipt at all"] = no.height
out["  their fill_rate is null / zero / other"] = [int(no["fill_rate"].is_null().sum()), int((no["fill_rate"] == 0).sum()), int((no["fill_rate"] > 0).sum())]
idle = w.filter(~pl.col("is_active_week"))
out["idle rows carrying a (forward-filled) fill_rate"] = round(float(idle["fill_rate"].is_not_null().mean()), 4)
out["multi-PO cohort rows"] = int((c["n"] > 1).sum())
out["last week"] = str(w["week_start"].max()); out["weeks"] = w["week_start"].n_unique()
if __name__ == "__main__":
    json.dump(out, open("results/weekly_alignment.json", "w"), indent=1); print(json.dumps(out, indent=1))
    b = full.with_columns(e=(full["fill_rate"] - full["fr"]).abs(), f=(full["lead_time_actual_days"] - full["lead"]).abs())
    print(b.filter(pl.col("e") > 2e-3).select("channel_id","week_start","fill_rate","fr","q","r","n","qty_ordered").head(8))
    print(b.filter(pl.col("f") > 1).select("channel_id","week_start","lead_time_actual_days","lead","lead_time_ratio","ratio","n").head(8))
    print(b.select((pl.col("lead_time_ratio")-pl.col("ratio")).abs().quantile(.95)))
    print(no.select("week_start","fill_rate","lead_time_ratio","n").describe())
