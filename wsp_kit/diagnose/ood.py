"""Input OOD check against the ORIGINAL TRAINING DATASET (primary) and the policy normaliser (secondary).

Per channel: the training range [min, max] (and 0.5/99.5 percentiles). A logged value is outside when it leaves the
range by more than `tol` x span (span = max - min; channels that are constant in training, span ~ 0, use an absolute
tolerance of 1e-6 + 1e-3 x |value scale| -- any change of a never-varied input is OOD). Excess is reported in
training spans, so "3.0" = three times the whole training range away.
Joint state: Mahalanobis distance in the training data's whitened PCA space and nearest-neighbour distance to a
subsample of training states, each relative to the training data's own 99th percentile (> 1 = farther than 99 % of
training states are from the training set).
"""
from __future__ import annotations
import numpy as np


class TrainingRef:
    def __init__(self, train_eps, layout, max_pts=20000, seed=0):
        X = np.concatenate([e.arrays["obs"] for e in train_eps]).astype(np.float64)
        self.layout = layout
        self.lo, self.hi = X.min(0), X.max(0); self.p_lo, self.p_hi = np.percentile(X, [0.5, 99.5], axis=0)
        self.span = self.hi - self.lo
        self.mu, self.sd = X.mean(0), X.std(0)
        self.const = self.span < 1e-9 * (1 + np.abs(self.hi))
        r = np.random.default_rng(seed)
        S = X[r.choice(len(X), min(max_pts, len(X)), replace=False)]
        self.S = S
        Z = (S - self.mu) / np.where(self.sd > 0, self.sd, 1.0)
        Zv = Z[:, ~self.const]
        U, s, Vt = np.linalg.svd(Zv - Zv.mean(0), full_matrices=False)
        k = int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), 0.999)) + 1
        self.V, self.ev = Vt[:k], (s[:k] ** 2) / len(Zv) + 1e-9
        self.z_mean = Zv.mean(0)
        m = self._maha(S)
        self.maha99 = float(np.percentile(m, 99))
        q = S[r.choice(len(S), min(2000, len(S)), replace=False)]
        self.nn99 = float(np.percentile(self._nn(q, exclude_self=True), 99))

    def _z(self, X):
        return ((X - self.mu) / np.where(self.sd > 0, self.sd, 1.0))[:, ~self.const]

    def _maha(self, X):
        P = (self._z(X) - self.z_mean) @ self.V.T
        return np.sqrt(((P ** 2) / self.ev).sum(1))

    def _nn(self, X, exclude_self=False, bs=512):
        Zs = self._z(self.S); out = []
        for i in range(0, len(X), bs):
            Zq = self._z(X[i:i + bs])
            d = ((Zq[:, None, :] - Zs[None]) ** 2).sum(-1)
            if exclude_self:
                d[d < 1e-12] = np.inf
            out.append(np.sqrt(d.min(1)))
        return np.concatenate(out)

    def channel_excess(self, X, tol=0.05):
        """[N, D] excess outside the training range, in training spans (0 = inside). Constant training channels: in
        units of the absolute tolerance."""
        span = np.where(self.const, 1.0, self.span)
        ex = np.maximum(np.maximum((self.lo - tol * span) - X, X - (self.hi + tol * span)), 0) / span
        atol = 1e-6 + 1e-3 * np.maximum(np.abs(self.hi), 1e-3)
        d = np.abs(X - self.hi)
        exc = np.where(d > atol, d / atol, 0.0)
        return np.where(self.const, exc, ex)


def check(ref: TrainingRef, eps, normalizer=None, nn_max_pts=3000, seed=0):
    """OOD report for logged episodes. normalizer: (scale, offset) of the policy input (secondary check)."""
    names = ref.layout.obs_names; sl = ref.layout.obs_slices()
    X = np.concatenate([e.arrays["obs"] for e in eps]).astype(np.float64)
    fin = np.isfinite(X).all(1); X = X[fin]
    ex = ref.channel_excess(X)
    ch = []
    for j, n in enumerate(names):
        frac = float((ex[:, j] > 0).mean())
        if frac > 0:
            ch.append(dict(channel=n, frac_outside=round(frac, 4), max_excess_spans=round(float(ex[:, j].max()), 3),
                           train_range=[round(float(ref.lo[j]), 5), round(float(ref.hi[j]), 5)], constant_in_training=bool(ref.const[j]),
                           log_range=[round(float(X[:, j].min()), 5), round(float(X[:, j].max()), 5)]))
    ch.sort(key=lambda c: (-c["frac_outside"], -c["max_excess_spans"]))
    groups = {}
    for g, s in sl.items():
        e = ex[:, s].max(1)
        if (e > 0).any():
            groups[g] = dict(frac_outside=round(float((e > 0).mean()), 4), max_excess_spans=round(float(e.max()), 3))
    r = np.random.default_rng(seed); sub = X[r.choice(len(X), min(nn_max_pts, len(X)), replace=False)]
    maha = ref._maha(X) / ref.maha99; nn = ref._nn(sub) / ref.nn99
    out = dict(n_samples=int(len(X)), non_finite_rows=int((~fin).sum()), groups=groups, channels=ch[:40],
               joint=dict(maha_rel_p50=round(float(np.median(maha)), 3), maha_rel_p95=round(float(np.percentile(maha, 95)), 3),
                          frac_maha_gt1=round(float((maha > 1).mean()), 4), nn_rel_p50=round(float(np.median(nn)), 3),
                          nn_rel_p95=round(float(np.percentile(nn, 95)), 3), frac_nn_gt1=round(float((nn > 1).mean()), 4)))
    per_ep = {}
    for e in eps:
        x = e.arrays["obs"].astype(np.float64); x = x[np.isfinite(x).all(1)]
        if not len(x):
            continue
        exe = ref.channel_excess(x)
        per_ep[e.id] = [g for g, s in sl.items() if (exe[:, s] > 0).mean() > 0.05]
    out["per_episode_groups"] = per_ep
    if normalizer is not None:
        sc, of = normalizer; xn = X * sc + of
        bad = np.abs(xn) > 1.0 + 1e-6
        out["normalizer"] = dict(frac_outside_unit=round(float(bad.any(1).mean()), 4),
                                 channels={names[j]: dict(frac=round(float(bad[:, j].mean()), 4), max_abs=round(float(np.abs(xn[:, j]).max()), 3))
                                           for j in np.argsort(-bad.mean(0))[:10] if bad[:, j].any()})
    return out
