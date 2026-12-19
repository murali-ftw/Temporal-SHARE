"""python src/test_leakage.py A|B [--channels N].  Results go to results/leakage_{A,B}.json.
A: alter every source row recorded after t0 (and add new ones), rebuild, require identical model inputs.
   Also: alter every row recorded after the training cutoff, require identical training labels and inputs.
   Control: the same test on a deliberately leaky builder must FAIL, else the test proves nothing.
B: LightGBM trained on shuffled activity labels; pass if |mean ROC-AUC - 0.5| <= 0.02 (fixed before running)."""
import argparse, json, time
import numpy as np, polars as pl
import data, harness as H, models as M
from data import *
from run import pick

def tamper(ev, t0, seed=0):
    """Rewrite all rows with recorded date after the end of week t0; keep every other row as it is."""
    r, end, out, n = np.random.default_rng(seed), week_start(t0 + 1), {}, 0
    for k, t in ev.items():
        keep, late = t.filter(pl.col("rec") < end), t.filter(pl.col("rec") >= end); m = late.height; n += m
        if m:
            late = late.with_columns([pl.Series(c, r.integers(1, 5000, m)) for c in late.columns if "qty" in c])
            # event dates anywhere in history; recorded dates anywhere after t0
            late = late.with_columns(pl.lit(W0).dt.offset_by("0d").alias("ev") + pl.duration(days=pl.Series(r.integers(0, N_WEEKS * 7, m))),
                                     pl.lit(end) .alias("rec") + pl.duration(days=pl.Series(r.integers(0, 200, m))))
            if k == "po":
                late = late.with_columns(pl.Series("channel_id", r.permutation(late["channel_id"].to_numpy())),
                                         (pl.col("ev") + pl.duration(days=pl.Series(r.integers(1, 100, m)))).alias("original_promise_date"))
            else:                                   # re-point at random POs, including ones known before t0
                late = late.with_columns(pl.Series("po_line_id", r.choice(ev["po"]["po_line_id"].to_numpy(), m)))
            late = late.filter(pl.Series(r.random(m) > .1))                                    # drop a tenth
            if k == "po": late = pl.concat([late, late.head(1000).with_columns(pl.col("po_line_id") + "X")])   # add new POs
        out[k] = pl.concat([keep, late.select(keep.columns)])
    return out, n

def same(a, b): return bool(np.array_equal(a, b, equal_nan=True))
def inputs(p, t0, h=None):
    # every channel at t0, not only those with an observed target
    c = np.arange(len(p.channels)); h = H.history(p) if h is None else h; prep = H.Prep().fit(p.x, t0 - 8 - HORIZON - H.TRAIN_SPAN - LOOKBACK + 2, t0 - 8 - HORIZON)
    return H.gather(p, h, prep, c, np.full(len(c), t0))

def test_a(ev, ch, origins):
    p, rows = build_panel(ev, ch), []; hp = H.history(p)
    for t0 in origins:
        e2, n = tamper(ev, t0, t0); q = build_panel(e2, ch); a, b = inputs(p, t0, hp), inputs(q, t0)
        r = {"origin": str(week_start(t0)), "rows_altered": n, "future_changed": not same(p.x[:, t0 + 1:], q.x[:, t0 + 1:]),
             "raw_panel_identical": same(p.x[:, :t0 + 1], q.x[:, :t0 + 1]),
             "model_inputs_identical": same(a.X, b.X) and same(a.mask, b.mask) and all(same(a.hist[k], b.hist[k]) for k in a.hist)}
        r["train_labels_identical"] = {}
        for G in sorted(set(H.gap(t) for t in TARGETS)):        # each target at its own training cutoff t0-gap
            cut = t0 - G; e3, r[f"rows_altered_after_cutoff_gap{G}"] = tamper(ev, cut, t0); q = build_panel(e3, ch); hq = H.history(q)
            r["train_labels_identical"].update({t: same(labels(p, t, cut), labels(q, t, cut)) for t in TARGETS if H.gap(t) == G})
            r[f"history_identical_up_to_cutoff_gap{G}"] = all(same(hp[k][:, :cut + 1], hq[k][:, :cut + 1]) for k in hq)
        rows.append(r); print(r, flush=True)
    # control: place facts in their event week, as if recording were instant
    leaky = lambda e: build_panel({k: v.with_columns(pl.col("ev").alias("rec")) for k, v in e.items()}, ch)
    t0 = origins[0]; e2, _ = tamper(ev, t0, t0); caught = not same(leaky(ev).x[:, :t0 + 1], leaky(e2).x[:, :t0 + 1])
    ok = caught and all(r["future_changed"] and r["raw_panel_identical"] and r["model_inputs_identical"] and all(r["train_labels_identical"].values()) for r in rows)
    return {"passed": ok, "channels": len(ch), "leaky_control_caught": caught, "origins": rows}

def test_b(ev, ch, origins, shuffles):
    p = build_panel(ev, ch); h = H.history(p); rows = []
    q = dict(num_leaves=31, learning_rate=.05, n_estimators=200, min_child_samples=100)
    for t0 in origins:
        tr, e, y = H.make_split(p, h, "activity", t0); y0 = tr.y
        real = H.fit_eval(M.LightGBM, "activity", q, 0, tr, e, y)[0]["roc_auc"]; sh = []
        for s in range(shuffles):
            tr.y = np.random.default_rng(s).permutation(y0); sh.append(H.fit_eval(M.LightGBM, "activity", q, s, tr, e, y)[0]["roc_auc"])
        rows.append({"origin": str(week_start(t0)), "true_labels": real, "shuffled": sh}); print(rows[-1], flush=True)
    a = np.array([r["shuffled"] for r in rows])
    return {"passed": bool(abs(a.mean() - .5) <= .02), "criterion": "|mean - 0.5| <= 0.02", "channels": len(ch), "mean": a.mean(), "sd": a.std(ddof=1),
            "min": a.min(), "max": a.max(), "runs": a.size, "origins": rows}

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("which"); a.add_argument("--channels", type=int, default=0); a.add_argument("--origins", type=int, default=8)
    a.add_argument("--shuffles", type=int, default=5); a.add_argument("--out", default="results"); a = a.parse_args(); t = time.time()
    ev, ch = load_events(), pick(a.channels)
    r = test_a(ev, ch, (H.TEST + H.VAL)[:a.origins]) if a.which == "A" else test_b(ev, ch, H.TEST[:a.origins], a.shuffles)
    r["seconds"] = round(time.time() - t, 1); json.dump(r, open(f"{a.out}/leakage_{a.which}.json", "w"), indent=1)
    print({k: v for k, v in r.items() if k != "origins"}); raise SystemExit(not r["passed"])
