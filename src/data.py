"""Weekly channel panel and labels, rebuilt from the event tables.

Time: week w is the Monday-start week w (0 = 2016-01-04). Origin t0 is the END of week t0, so
inputs may use rows with recorded_ts < Monday of week t0+1. Every fact sits in the week it became
known = max(event week, recorded week). A fact that joins two rows (a receipt needs its PO for the
channel and the ordered quantity) is known only once BOTH rows are recorded.
Not used: po_lines.current_promise_date (overwritten by later revisions, no as-of history).
"""
from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np, polars as pl

D, W0, N_WEEKS, LOOKBACK, HORIZON = "db/Synthetic/", date(2016, 1, 4), 535, 52, 4
FEATS = ["po_lines", "qty_ordered", "receipts", "qty_received", "qty_dispatched", "revisions", "open_lines",
         "fill_rate", "lead_time_ratio", "ack_ratio", "woy_sin", "woy_cos"]
GAPPY = ["fill_rate", "lead_time_ratio", "ack_ratio"]                    # NaN when not observed
LOG = ["qty_ordered", "qty_received", "qty_dispatched", "revisions", "open_lines"]
COUNTS = FEATS[:7]
TABLES = {"po": ("po_lines", "created_ts", ["channel_id", "qty_ordered", "original_promise_date"]),
          "grn": ("grn_lines", "event_ts", ["qty_received"]),
          "asn": ("asn", "dispatch_ts", ["dispatched_qty"]),
          "ack": ("supplier_acknowledgements", "event_ts", ["ack_qty"]),
          "rev": ("po_line_revisions", "event_ts", [])}

def week_of(d): return (d - W0).days // 7
def week_start(w): return W0 + timedelta(weeks=int(w))
def channel_order(): return pl.read_csv("graphs/synthetic/nodes_channel.csv").sort("idx")["id"].to_list()

def load_events():
    ev = {}
    for k, (f, e, cols) in TABLES.items():
        t = pl.read_csv(D + f + ".csv", columns=["po_line_id", e, "recorded_ts"] + cols, infer_schema_length=10000)
        t = t.with_columns(pl.col(e).str.slice(0, 10).str.to_date("%Y-%m-%d"),
                           pl.col("recorded_ts").str.slice(0, 10).str.to_date("%Y-%m-%d").alias("rec")).rename({e: "ev"}).drop("recorded_ts")
        if k == "po": t = t.with_columns(pl.col("original_promise_date").str.slice(0, 10).str.to_date("%Y-%m-%d"))
        ev[k] = t
    return ev

@dataclass
class Panel:
    x: np.ndarray            # [channel, week, feature], raw units, NaN where a gappy feature is unobserved
    channels: list
    facts: dict              # index arrays the labels are built from

def _wk(c): return (pl.col(c) - pl.lit(W0)).dt.total_days().floordiv(7)

def build_panel(ev, channels):
    C, W = len(channels), N_WEEKS
    cmap = pl.DataFrame({"channel_id": channels, "c": np.arange(C)})
    po = ev["po"].join(cmap, on="channel_id").select(
        "po_line_id", "c", "qty_ordered", p_ev="ev", p_rec="rec",
        plan=(pl.col("original_promise_date") - pl.col("ev")).dt.total_days())
    po = po.with_columns(ew=_wk("p_ev"), kw=pl.max_horizontal(_wk("p_ev"), _wk("p_rec")))
    def child(k):
        t = ev[k].join(po, on="po_line_id")
        return t.with_columns(k=pl.max_horizontal(_wk("ev"), _wk("rec"), "kw"))
    x = np.zeros((C, W, len(FEATS)), np.float32)
    def add(c, w, v, f):
        ok = (w >= 0) & (w < W)
        np.add.at(x[:, :, FEATS.index(f)], (c[ok], w[ok]), v[ok] if np.ndim(v) else v)
    def ratio(c, w, num, den, f):
        a, b = np.zeros((C, W)), np.zeros((C, W)); ok = (w >= 0) & (w < W)
        np.add.at(a, (c[ok], w[ok]), num[ok]); np.add.at(b, (c[ok], w[ok]), den[ok])
        with np.errstate(invalid="ignore", divide="ignore"): x[:, :, FEATS.index(f)] = np.where(b > 0, a / b, np.nan)
    n = lambda t, c: t[c].to_numpy()
    add(n(po, "c"), n(po, "kw"), 1, "po_lines"); add(n(po, "c"), n(po, "kw"), n(po, "qty_ordered"), "qty_ordered")
    g = child("grn").with_columns(ltr=(pl.col("ev") - pl.col("p_ev")).dt.total_days() / pl.col("plan"))
    c, k = n(g, "c"), n(g, "k")
    add(c, k, 1, "receipts"); add(c, k, n(g, "qty_received"), "qty_received")
    ratio(c, k, n(g, "qty_received"), n(g, "qty_ordered"), "fill_rate")          # quantity-weighted
    ratio(c, k, n(g, "ltr"), np.ones(len(g)), "lead_time_ratio")                 # mean over receipts
    a = child("asn"); add(n(a, "c"), n(a, "k"), n(a, "dispatched_qty"), "qty_dispatched")
    r = child("rev"); add(n(r, "c"), n(r, "k"), 1, "revisions")
    a = child("ack"); ratio(n(a, "c"), n(a, "k"), n(a, "ack_qty"), n(a, "qty_ordered"), "ack_ratio")
    i = FEATS.index
    x[:, :, i("open_lines")] = np.cumsum(x[:, :, i("po_lines")] - x[:, :, i("receipts")], axis=1)
    woy = np.array([week_start(w).timetuple().tm_yday for w in range(W)]) / 365.25 * 2 * np.pi
    x[:, :, i("woy_sin")], x[:, :, i("woy_cos")] = np.sin(woy), np.cos(woy)
    rk = po.join(g.group_by("po_line_id").agg(rk=pl.col("k").min()), on="po_line_id", how="left", maintain_order="left")["rk"].fill_null(10 ** 6).to_numpy()   # receipt known week
    facts = {"po": tuple(n(po, v) for v in ("c", "ew", "kw", "qty_ordered")) + (rk,),
             "grn": (c, n(g, "ew"), k, n(g, "qty_received") / n(g, "qty_ordered"), n(g, "ltr"), n(g, "qty_ordered"))}
    return Panel(x, channels, facts)

TARGETS = ["activity", "fill_rate", "lead_time_ratio", "fill_rate_orderweek", "lead_time_ratio_orderweek"]

def labels(p, target, asof):
    """[channel, origin] label, using only rows recorded by the end of week `asof`; NaN = not available.
    activity: 1 if a PO line is created in origin+1..origin+4; defined once that window is inside asof.
    fill_rate, lead_time_ratio: panel value at week origin+4 (receipts that became known that week).
    *_orderweek: outcome of the PO created in week origin+4 (the placement used by the weekly file)."""
    C, W = len(p.channels), N_WEEKS
    y = np.full((C, W), np.nan, np.float32)
    if target == "activity":
        c, e, k, _, _ = p.facts["po"]; ok = (k <= asof) & (e < W)
        a = np.zeros((C, W + 1), np.int32); np.add.at(a, (c[ok], e[ok] + 1), 1); a = a.cumsum(1)     # a[:,w] = POs before week w
        s = np.arange(0, min(asof, W - 1) - HORIZON + 1)
        y[:, s] = a[:, s + HORIZON + 1] > a[:, s + 1]
        return y
    v = np.full((C, W), np.nan, np.float32)
    if target.endswith("_orderweek"):
        c, e, k, fr, lt, _ = p.facts["grn"]; ok = (k <= asof) & (e < W)
        v[c[ok], e[ok]] = (fr if target.startswith("fill") else lt)[ok]         # at most one PO per channel-week
    else:
        v[:, :asof + 1] = p.x[:, :asof + 1, FEATS.index(target)]
    y[:, :W - HORIZON] = v[:, HORIZON:]
    return y
