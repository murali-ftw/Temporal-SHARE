"""Merge results/parts/runs_*.csv -> results/runs.csv, table_*.csv/.md, seasonality.csv, diagnostics.csv, tuning_edges.json."""
import glob, json
import numpy as np, pandas as pd
r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/parts/runs_*.csv"))], ignore_index=True)
r.to_csv("results/runs.csv", index=False)
MET = {"activity": ["roc_auc", "pr_auc"]}; mets = lambda t: MET.get(t, ["mae", "rmse"])
ORDER = ["activity", "fill_rate", "lead_time_ratio", "fill_rate_orderweek", "lead_time_ratio_orderweek"]
MOD = ["train_mean", "train_median", "channel_mean", "last_value", "seasonal_naive", "open_po", "dlinear", "lightgbm"]
def table(df, suffix):
    rows = []
    for t in ORDER:
        for m in MOD:
            g = df[(df.target == t) & (df.model == m)]
            if g.empty: continue
            row = {"target": t, "model": m}
            for k in mets(t):
                o = g.groupby("origin")[k + suffix].mean()                # seed mean per origin
                row[f"{k}_mean"], row[f"{k}_sd"], row["origins"] = o.mean(), o.std(), o.size
            rows.append(row)
    return pd.DataFrame(rows)
t = r[r.stage == "test"]; md = []
for suffix, name in (("", "all"), ("_open", "open"), ("_live", "live")):
    tb = table(t, suffix); tb.round(4).to_csv(f"results/table_{name}.csv", index=False)
    n = t.groupby("target")["n_eval" + ("" if not suffix else suffix)].mean().round(0)
    md.append(f"\n## {name} channels\n\n| target | model | metric 1 (mean ± sd) | metric 2 (mean ± sd) |\n|---|---|---|---|")
    for _, x in tb.iterrows():
        a, b = mets(x.target)
        md.append(f"| {x.target} | {x.model} | {a} {x[a+'_mean']:.4f} ± {x[a+'_sd']:.4f} | {b} {x[b+'_mean']:.4f} ± {x[b+'_sd']:.4f} |")
    md.append("\nmean evaluated rows per origin: " + ", ".join(f"{k}={v:.0f}" for k, v in n.items()))
open("results/tables.md", "w").write("\n".join(md))
# seasonality: with minus without, per validation origin (seed mean); 95% t-interval over origins
s = r[r.stage == "season"]; rows = []
for tg in ORDER:
    g = s[s.target == tg]
    if g.empty: continue
    for k in mets(tg):
        p = g.pivot_table(index="origin", columns="variant", values=k, aggfunc="mean"); d = p["with_seasonal"] - p["no_seasonal"]
        hw = 3.182 * d.std() / np.sqrt(len(d)) if len(d) == 4 else np.nan
        rows.append(dict(target=tg, metric=k, with_mean=p.with_seasonal.mean(), without_mean=p.no_seasonal.mean(), diff_mean=d.mean(),
                         ci95_low=d.mean() - hw, ci95_high=d.mean() + hw, diff_min=d.min(), diff_max=d.max(), origins=len(d),
                         per_origin=";".join(f"{a}:{b:+.4f}" for a, b in d.items())))
pd.DataFrame(rows).round(5).to_csv("results/seasonality.csv", index=False)
dg = pd.concat([t[(t.target == "fill_rate_orderweek") & t.model.isin(["train_median", "lightgbm", "channel_mean"])].assign(variant=lambda x: x.model),
                r[r.stage == "diag"].assign(variant=lambda x: "lightgbm_" + x.variant)])
dd = dg.groupby(["variant", "origin"])[["mae", "rmse"]].mean().groupby("variant").agg(["mean", "std"]).round(4); dd.to_csv("results/diagnostics.csv")
lg = t[t.model.isin(["lightgbm", "dlinear", "open_po"])].groupby(["target", "model"])[["n_params", "train_seconds", "tuning_trials"]].mean().round(2)
import os; edges = {tg: json.load(open(f"results/parts/tuning_{tg}.json")) for tg in ORDER if os.path.exists(f"results/parts/tuning_{tg}.json")}
json.dump(edges, open("results/tuning_edges.json", "w"), indent=1)
print(open("results/tables.md").read()); print(pd.DataFrame(rows).drop(columns="per_origin").round(4).to_string()); print(dd.to_string()); print(lg.to_string())
for tg, e in edges.items():
    for m, v in e.items(): print(tg, m, "best", v["best"], "| final-round edges", v["edges_after_round"][-1], "| trials", v["trials"])
print("log columns null in test rows:", t[["seed", "origin", "n_params", "train_seconds", "tuning_trials"]].isna().sum().to_dict(), "rows", len(r))
