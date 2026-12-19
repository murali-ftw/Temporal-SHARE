"""Interface: cls(target, seed, **params); .fit(batch); .predict(batch) -> scores; .n_params().
tuned models define space = {param: (initial values, lower bound, upper bound, kind)}."""
import os, warnings
warnings.filterwarnings('ignore', category=FutureWarning)
import numpy as np, lightgbm as lgb
from sklearn.linear_model import LogisticRegression, Ridge
from data import FEATS, COUNTS, GAPPY, LOOKBACK

REG = ["fill_rate", "lead_time_ratio", "fill_rate_orderweek", "lead_time_ratio_orderweek"]
THREADS = int(os.environ.get("NTHREADS", "10"))

class Model:
    name, tuned, targets, space = "base", False, None, {}
    def __init__(self, target, seed, **params): self.target, self.seed, self.params = target, seed, params
    def n_params(self): return 1

class TrainMean(Model):
    name = "train_mean"
    def fit(self, b): self.v = float(b.y.mean())
    def predict(self, b): return np.full(len(b.c), self.v)

class TrainMedian(TrainMean):
    """Constant: median of the training labels."""
    name, targets = "train_median", REG
    def fit(self, b): self.v = float(np.median(b.y))

class _Lookup(Model):
    """Per-channel value of the target as known at t0 (history arrays); training mean where there is none.
    n_params counts the fallback only: the lookups are not fitted."""
    key = ""
    def fit(self, b): self.v = float(b.y.mean())
    def predict(self, b):
        h = b.hist[f"{self.target}:{self.key}"]; self.avail = float((~np.isnan(h)).mean())
        return np.where(np.isnan(h), self.v, h)

class ChannelMean(_Lookup):
    """activity: share of weeks up to t0 with a PO line (the Step-1 baseline). Others: mean of the target's values known at t0."""
    name, key = "channel_mean", "mean"
class LastValue(_Lookup):
    """activity: whether a PO was created in t0-3..t0 (last fully known window). Others: latest target value known at t0."""
    name, key = "last_value", "last"
class SeasonalNaive(_Lookup):
    """Target value 52 weeks earlier (origin t0-52), if known at t0."""
    name, key = "seasonal_naive", "seas"

class OpenPO(Model):
    """Only the channel's open POs at t0: count, count created within 26 weeks, mean age, open quantity.
    Logistic regression (activity) or ridge regression on those four inputs."""
    name, tuned = "open_po", True
    space = {"C": ([.01, .1, 1., 10., 100.], 1e-6, 1e6, "float")}
    def X(self, b):
        n, a, q = b.hist["n_open"], b.hist["open_age"], np.maximum(b.hist["open_qty"], 0)
        return np.stack([np.log1p(n), np.log1p(b.hist["n_open_live"]), np.log1p(a), np.log1p(q)], 1).astype(np.float64)
    def fit(self, b):
        x = self.X(b); self.mu, self.sd = x.mean(0), x.std(0) + 1e-9; x = (x - self.mu) / self.sd
        self.m = (LogisticRegression(C=self.params["C"], max_iter=500) if self.target == "activity" else Ridge(alpha=1 / self.params["C"])).fit(x, b.y)
    def predict(self, b):
        x = (self.X(b) - self.mu) / self.sd
        return self.m.predict_proba(x)[:, 1] if self.target == "activity" else self.m.predict(x)
    def n_params(self): return 5

class DLinear(Model):
    """DLinear-style: each input series (12 features + 3 observed-masks, 52 weeks) is split into a moving-average trend
    and the remainder (seasonal); one ridge-regularised linear map from both to the target (squared loss, as in DLinear)."""
    name, tuned = "dlinear", True
    space = {"alpha": ([1e-4, 1e-3, 1e-2, 1e-1, 1.], 1e-8, 1e3, "float"), "kernel": ([5, 9, 13, 25], 3, 51, "odd")}
    @staticmethod
    def B(k):
        """52x104 map from one series to [trend, seasonal]; trend = moving average with edge padding."""
        p, L = (k - 1) // 2, LOOKBACK; A = np.zeros((L, L))
        for t in range(L):
            for j in range(t - p, t + p + 1): A[min(max(j, 0), L - 1), t] += 1 / k
        return np.concatenate([A, np.eye(L) - A], 1)
    @staticmethod
    def Z(b):
        return np.concatenate([b.X, b.mask.astype(np.float32)], 2).transpose(0, 2, 1).reshape(len(b.X), -1)   # feature-major
    def fit(self, b):
        if "xtx" not in b.cache:
            z = self.Z(b).astype(np.float64); y = b.y.astype(np.float64)
            b.cache["xtx"] = (z.T @ z, z.T @ y, z.sum(0), y.sum(), len(y)); del z
        xtx, xty, sx, sy, n = b.cache["xtx"]; F = xtx.shape[0] // LOOKBACK
        Bk = np.kron(np.eye(F), self.B(self.params["kernel"]))                    # (F*52) x (F*104)
        A = Bk.T @ (xtx - np.outer(sx, sx) / n) @ Bk; v = Bk.T @ (xty - sx * sy / n)
        w = np.linalg.solve(A + self.params["alpha"] * n * np.eye(len(A)), v)
        self.v = Bk @ w; self.b0 = (sy - sx @ self.v) / n; self.k = len(w) + 1
    def predict(self, b): return self.Z(b) @ self.v + self.b0
    def n_params(self): return self.k

def flat(b, seasonal=True, target_hist=None):
    """Tabular view of the same window: last 8 weeks, means over 4/13/26/52 weeks, weeks since last PO.
    Seasonal inputs: week-of-year (sin, cos) and every feature at week t0-48 (52 weeks before the target week)."""
    key = ("flat", seasonal, target_hist)
    if key in b.cache: return b.cache[key]
    out, L = [], LOOKBACK - 48 - 1                       # window index of week t0-48
    for f in COUNTS:
        x = b.X[:, :, FEATS.index(f)]; out += [x[:, -8:]] + [x[:, -k:].mean(1, keepdims=True) for k in (4, 13, 26, 52)]
        if seasonal: out.append(x[:, L:L + 1])
    for j, f in enumerate(GAPPY):
        x, m = b.X[:, :, FEATS.index(f)], b.mask[:, :, j]
        for k in (4, 13, 26, 52):
            n = m[:, -k:].sum(1, keepdims=True); out += [(x[:, -k:] * m[:, -k:]).sum(1, keepdims=True) / np.maximum(n, 1), n]
        if seasonal: out += [(x[:, L] * m[:, L])[:, None], m[:, L:L + 1]]
    act = b.X[:, ::-1, 0] > b.X[:, :, 0].min()
    out.append(np.where(act.any(1), act.argmax(1), 52)[:, None])
    if seasonal: out.append(b.X[:, -1, -2:])
    if target_hist: out += [b.hist[f"{target_hist}:{k}"][:, None] for k in ("mean", "last", "seas")]
    b.cache[key] = np.concatenate(out, 1).astype(np.float32); return b.cache[key]

class LightGBM(Model):
    name, tuned = "lightgbm", True
    space = {"num_leaves": ([15, 31, 63, 127], 2, 4095, "int"), "learning_rate": ([.03, .05, .1], 1e-3, .5, "float"),
             "n_estimators": ([100, 200, 400], 10, 6400, "int"), "min_child_samples": ([20, 100, 500], 1, 20000, "int"),
             "colsample_bytree": ([.5, .8, 1.], .05, 1., "float"), "reg_lambda": ([0., 1., 10.], 0., 1e4, "float")}
    def _f(self, b):
        p = self.params; return flat(b, p.get("seasonal", True), self.target if p.get("target_hist") else None)
    def fit(self, b):
        q = {k: v for k, v in self.params.items() if k not in ("seasonal", "target_hist")}
        K = lgb.LGBMClassifier if self.target == "activity" else lgb.LGBMRegressor
        self.m = K(**q, max_bin=63, subsample=.8, subsample_freq=1, random_state=self.seed, n_jobs=THREADS, deterministic=True,
                   force_row_wise=True, verbose=-1).fit(self._f(b), b.y)
    def predict(self, b): return self.m.booster_.predict(self._f(b))
    def n_params(self):            # leaf values + split thresholds
        L = [int(l[11:]) for l in self.m.booster_.model_to_string().splitlines() if l.startswith("num_leaves=")]
        return sum(2 * n - 1 for n in L[-self.m.booster_.num_trees():])

ALL = [TrainMean, TrainMedian, ChannelMean, LastValue, SeasonalNaive, OpenPO, DLinear, LightGBM]
