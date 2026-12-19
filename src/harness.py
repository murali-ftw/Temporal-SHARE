"""Splits, train-only preprocessing, causal history, metrics, tuning and evaluation. One path for every model."""
import csv, json, os, time
from dataclasses import dataclass, field
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from data import *

GAPS = {"fill_rate_orderweek": 13, "lead_time_ratio_orderweek": 13}       # secondary targets: 13-week gap
def gap(t): return GAPS.get(t, 8)
TEST = [week_of(date(2025, 1, 6)) + 6 * i for i in range(8)]       # 2025-01-06 .. 2025-10-27, every 6 weeks
VAL = [week_of(date(2024, 1, 15)) + 12 * i for i in range(4)]      # 2024-01-15 .. 2024-09-23, every 12 weeks
# Validation labels: recorded by the first test cutoff. For the 13-week-gap targets that cutoff (2024-10-07) precedes
# the last validation target week (2024-10-21), so they use labels recorded by the first test origin (2025-01-06).
def val_asof(t): return TEST[0] - (gap(t) if gap(t) == 8 else 0)
TRAIN_SPAN, STRIDE = 104, {"activity": 4}
SEEDS, ROUNDS, PER_ROUND = [0, 1, 2], 3, 6                         # every tuned model: 3 rounds x 6 = 18 trials
SELECT = {"activity": ("pr_auc", 1)}                               # regression: rmse, lower is better
PRIMARY = ["activity", "fill_rate", "lead_time_ratio"]

@dataclass
class Batch:
    X: np.ndarray; mask: np.ndarray; hist: dict; c: np.ndarray; t: np.ndarray; y: np.ndarray = None
    cache: dict = field(default_factory=dict)

class Prep:
    """log1p, standardise, mean-impute. Statistics only from the weeks the training windows cover."""
    def fit(self, x, lo, hi):
        z = self._log(x[:, lo:hi + 1]).reshape(-1, len(FEATS)).astype(np.float64)
        self.mu, self.sd = np.nanmean(z, 0), np.nanstd(z, 0); self.sd[self.sd < 1e-6] = 1; return self
    def _log(self, x):
        x = x.copy()
        for f in LOG: x[..., FEATS.index(f)] = np.log1p(np.maximum(x[..., FEATS.index(f)], 0))
        return x
    def __call__(self, x):
        return np.nan_to_num(((self._log(x) - self.mu) / self.sd).astype(np.float32), copy=False, nan=0.0)

def history(p):
    """[channel, week t] arrays, each using only facts known by the end of week t.
    n_open/open_age/open_qty: POs recorded with no receipt known yet (age in weeks since creation, mean over open POs).
    <target>:mean / :last / :seas: per-channel mean, latest, and lag-52 value of that target, as known at t."""
    C, W, f32 = len(p.channels), N_WEEKS, np.float32
    def cum(c, k, v):
        a = np.zeros((C, W)); ok = k < W; np.add.at(a, (c[ok], k[ok]), v[ok] if np.ndim(v) else v); return a.cumsum(1)
    def span(c, s, e):                                     # number of facts active at t, for t in [s, e]
        ok = (s <= e) & (s < W); d = np.zeros((C, W + 1), np.int32)
        np.add.at(d, (c[ok], s[ok]), 1); np.add.at(d, (c[ok], np.minimum(e[ok], W - 1) + 1), -1); return d.cumsum(1)[:, :W]
    c, ew, kw, q, rk = p.facts["po"]; gc, gew, gk, fr, lt, gq = p.facts["grn"]
    h = {"activity_rate": ((p.x[:, :, 0] > 0).cumsum(1) / np.arange(1, W + 1)).astype(f32)}
    n = cum(c, kw, 1) - cum(gc, gk, 1)
    h["n_open"] = n.astype(f32)
    h["open_age"] = np.where(n > 0, np.arange(W) - (cum(c, kw, ew) - cum(gc, gk, gew)) / np.maximum(n, 1), 0).astype(f32)
    h["n_open_live"] = span(c, kw, np.minimum(ew + 26, rk - 1)).astype(f32)            # open and created within 26 weeks
    h["open_qty"] = (cum(c, kw, q) - cum(gc, gk, gq)).astype(f32)
    h["activity:mean"] = h["activity_rate"]                                          # the Step-1 activity baseline
    h["activity:last"] = (span(c, kw, ew + 3) > 0).astype(f32)                       # window t-3..t
    h["activity:seas"] = (span(c, np.maximum(kw, ew + 48), ew + 51) > 0).astype(f32)  # window t-51..t-48
    for T in TARGETS[1:]:
        if T.endswith("_orderweek"):
            ok = gew < W; cc, tw, kk, v = gc[ok], gew[ok], gk[ok], (fr if T.startswith("fill") else lt)[ok]
        else:
            x = p.x[:, :, FEATS.index(T)]; cc, tw = np.nonzero(~np.isnan(x)); kk, v = tw, x[cc, tw]
        m = kk < W; cc, tw, kk, v = cc[m], tw[m], kk[m], v[m]
        S, N = cum(cc, kk, v), cum(cc, kk, 1)
        h[T + ":mean"] = np.where(N > 0, S / np.maximum(N, 1), np.nan).astype(f32)
        o = np.lexsort((tw, kk))[::-1]; lin = (cc * W + kk)[o]; _, first = np.unique(lin, return_index=True)   # latest per (c, known week)
        L = np.full((C, W), np.nan, f32); L[cc[o][first], kk[o][first]] = v[o][first]
        i = np.maximum.accumulate(np.where(np.isnan(L), -1, np.arange(W)), 1)
        h[T + ":last"] = np.where(i >= 0, np.take_along_axis(L, np.maximum(i, 0), 1), np.nan).astype(f32)
        o = np.lexsort((kk, cc * W + tw)); _, first = np.unique((cc * W + tw)[o], return_index=True); o = o[first]   # earliest-known per (c, target week)
        V = np.full((C, W), np.nan, f32); K = np.full((C, W), 10 ** 6); V[cc[o], tw[o]] = v[o]; K[cc[o], tw[o]] = kk[o]
        sz = np.full((C, W), np.nan, f32); t = np.arange(48, W)
        sz[:, 48:] = np.where(K[:, t - 48] <= t, V[:, t - 48], np.nan); h[T + ":seas"] = sz
    return h

def gather(p, h, prep, c, t, y=None):
    raw = p.x[c[:, None], t[:, None] + np.arange(-LOOKBACK + 1, 1)]
    g = [FEATS.index(f) for f in GAPPY]
    return Batch(prep(raw), ~np.isnan(raw[..., g]), {k: v[c, t] for k, v in h.items()}, c, t, y)

def make_split(p, h, target, t0, eval_asof=N_WEEKS - 1):
    """Training: nothing recorded after week t0-gap (labels included). Evaluation inputs: nothing after t0."""
    cut = t0 - gap(target)
    s = np.arange(cut - HORIZON, cut - HORIZON - TRAIN_SPAN, -STRIDE.get(target, 1))[::-1]
    prep = Prep().fit(p.x, s[0] - LOOKBACK + 1, s[-1])
    ytr = labels(p, target, cut)[:, s]; c, i = np.nonzero(~np.isnan(ytr))
    tr = gather(p, h, prep, c, s[i], ytr[c, i])
    yev = labels(p, target, eval_asof)[:, t0]; c = np.nonzero(~np.isnan(yev))[0]
    return tr, gather(p, h, prep, c, np.full(len(c), t0)), yev[c]

def score(target, y, s):
    if target == "activity":
        if len(np.unique(y)) < 2: return {"roc_auc": np.nan, "pr_auc": np.nan}
        return {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}
    return {"mae": float(np.abs(y - s).mean()), "rmse": float(np.sqrt(((y - s) ** 2).mean()))}

def fit_eval(cls, target, params, seed, tr, ev, y):
    m = cls(target, seed, **params); t = time.perf_counter(); m.fit(tr); dt = time.perf_counter() - t
    s = np.asarray(m.predict(ev), np.float64); o = ev.hist["n_open"] > 0; l = ev.hist["n_open_live"] > 0
    r = score(target, y, s); r.update({k + "_open": v for k, v in score(target, y[o], s[o]).items()})
    r.update({k + "_live": v for k, v in score(target, y[l], s[l]).items()}); r["n_eval_live"] = int(l.sum())
    return r, m.n_params(), dt, int(o.sum())

M_ = ["roc_auc", "pr_auc", "mae", "rmse"]
COLS = ["stage", "variant", "model", "target", "origin", "t0_week", "gap", "seed", "n_params", "train_seconds", "tuning_trials",
        "round", "trial", "params", "n_train", "n_eval", "n_eval_open", "n_eval_live"] + M_ + [m + "_open" for m in M_] + [m + "_live" for m in M_]
class Log:
    def __init__(self, path): self.f = open(path, "w", newline=""); self.w = csv.DictWriter(self.f, COLS); self.w.writeheader()
    def __call__(self, **r): self.w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}); self.f.flush()

def widen(vals, side, lo, hi, kind):
    if side == "up": new = vals[-1] * 10 if vals[-2] <= 0 else vals[-1] ** 2 / vals[-2]; new = min(new, hi)
    else: new = 0 if vals[0] <= 0 else vals[0] ** 2 / vals[1]; new = max(new, lo)
    if kind == "int": new = int(round(new))
    if kind == "odd": new = int(round(new)) | 1; new = min(max(new, lo), hi)
    if kind == "float": new = float(f"{new:.3g}")
    return None if new in vals or (side == "down" and vals[0] <= lo) or (side == "up" and vals[-1] >= hi) else new

def run_target(p, h, target, models, test, val, log, rounds=ROUNDS, per=PER_ROUND, seeds=SEEDS, out="results"):
    models = [m for m in models if m.targets is None or target in m.targets]; tuned = [m for m in models if m.tuned]
    metric, sign = SELECT.get(target, ("rmse", -1)); G = gap(target); va = val_asof(target)
    space = {m: {k: list(v[0]) for k, v in m.space.items()} for m in tuned}; tried = {m: [] for m in tuned}; report = {}
    for r in range(rounds):                                         # tuning: 2024 validation origins only
        cfg = {}
        for mi, m in enumerate(tuned):
            rng, cs = np.random.default_rng([r, mi]), []
            for i in range(per):
                for _ in range(200):
                    q = {k: v[int(rng.integers(len(v)))] for k, v in space[m].items()}
                    if q not in cs and q not in [t[0] for t in tried[m]]: break
                cs.append(q)
            cfg[m] = cs
        sc = {m: np.zeros((per, len(val))) for m in tuned}
        for j, t0 in enumerate(val):
            tr, ev, y = make_split(p, h, target, t0, eval_asof=va)
            for m in tuned:
                for i, q in enumerate(cfg[m]):
                    res, k, dt, no = fit_eval(m, target, q, seeds[0], tr, ev, y); sc[m][i, j] = sign * res[metric]
                    log(stage="tune", model=m.name, target=target, origin=week_start(t0), t0_week=t0, gap=G, seed=seeds[0], n_params=k,
                        train_seconds=dt, tuning_trials=rounds * per, round=r, trial=r * per + i, params=json.dumps(q), n_train=len(tr.y),
                        n_eval=len(y), n_eval_open=no, **res)
            del tr, ev
        for m in tuned:
            tried[m] += [(q, float(sc[m][i].mean())) for i, q in enumerate(cfg[m])]
            best = max(tried[m], key=lambda t: t[1])[0]; edge = {}
            for k, (v0, lo, hi, kind) in m.space.items():
                v = space[m][k]
                for side, at in (("down", best[k] == v[0]), ("up", best[k] == v[-1])):
                    if not at: continue
                    new = widen(v, side, lo, hi, kind)
                    edge[k] = f"{side} edge, natural bound" if new is None else f"{side} edge, widened to {new}"
                    if new is not None and r < rounds - 1: space[m][k] = sorted(v + [new])
            report[m.name] = {"best": best, "val_score": max(t[1] for t in tried[m]) * sign, "edges_after_round": report.get(m.name, {}).get("edges_after_round", []) + [edge],
                              "final_space": space[m], "trials": len(tried[m])}
    best = {m: (max(tried[m], key=lambda t: t[1])[0] if m in tried else {}) for m in models}
    if target in PRIMARY:                                           # seasonality check, validation origins only
        for t0 in val:
            tr, ev, y = make_split(p, h, target, t0, eval_asof=va)
            for seas in (True, False):
                for s in seeds:
                    res, k, dt, no = fit_eval(LGB, target, {**best[LGB], "seasonal": seas}, s, tr, ev, y)
                    log(stage="season", variant="with_seasonal" if seas else "no_seasonal", model="lightgbm", target=target, origin=week_start(t0),
                        t0_week=t0, gap=G, seed=s, n_params=k, train_seconds=dt, tuning_trials=rounds * per, params=json.dumps(best[LGB]),
                        n_train=len(tr.y), n_eval=len(y), n_eval_open=no, **res)
            del tr, ev
    diag = {"fill_rate_orderweek": [("objective_l1", {"objective": "l1"}), ("plus_target_history", {"target_hist": True}),
                                    ("l1_plus_target_history", {"objective": "l1", "target_hist": True})]}.get(target, [])
    for t0 in test:
        tr, ev, y = make_split(p, h, target, t0)
        runs = [(m, "", best[m], "test") for m in models] + [(LGB, v, {**best[LGB], **q}, "diag") for v, q in diag]
        for m, v, q, st in runs:
            for s in seeds:
                res, k, dt, no = fit_eval(m, target, q, s, tr, ev, y)
                log(stage=st, variant=v, model=m.name, target=target, origin=week_start(t0), t0_week=t0, gap=G, seed=s, n_params=k, train_seconds=dt,
                    tuning_trials=rounds * per if m.tuned else 0, params=json.dumps(q), n_train=len(tr.y), n_eval=len(y), n_eval_open=no, **res)
        print(target, week_start(t0), f"train={len(tr.y)} eval={len(y)} open={no}", flush=True); del tr, ev
    json.dump(report, open(f"{out}/tuning_{target}.json", "w"), indent=1, default=str)
    return best

from models import LightGBM as LGB
