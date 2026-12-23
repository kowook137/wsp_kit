"""Safety gate: offline checks a patched policy must pass before it may run on a robot. No rollouts are needed.

Checks on recorded states (observation windows from logs and from the original training dataset):
  finite       every planned action is finite (no NaN/inf) on all states
  limits       planned actions stay inside the action limits (layout.limits["action"] = [lo, hi] per dim, else the
               training-data action range widened by `range_margin` of its span)
  rate         implied action rate |a[k+1] - a[k]| / dt inside `rate_max` (default: 1.5 x the training-data maximum)
               On TRAINING states both are absolute checks. On DEPLOYMENT states (where the failing base may already
               misbehave) the candidate must not be worse than the deployed base: no more limit-violating states than
               the base (+`slack` of the states) and a 99th-percentile rate no higher than max(rate_max, base's).
  retention    on training-dataset states (the conditions the base was built for) the candidate's actions differ
               from the base's by at most `retention_max` (raw action units; default 2 % of the action span)
  delta        on deployment-log states: distribution of |candidate - base| (reported; `delta_max` makes it a check)
Then a human approves (RequestQueue.approve) and the request may carry a staged deployment:
  staged = {"speed_scale": 0.5, "supervised_first": 5}  (operator runs reduced speed / supervised mode first)
"""
from __future__ import annotations
import numpy as np

from .adapter import obs_windows


def _states(episodes, To, Ta, max_states):
    """Chunk-start observation windows + carried action of recorded episodes."""
    W, C = [], []
    for ep in episodes:
        obs, act = ep.arrays["obs"], ep.arrays["action"]
        idx = np.arange(0, len(obs), Ta)
        ok = np.isfinite(obs[idx]).all(1) & ((idx == 0) | np.isfinite(act[np.maximum(idx - 1, 0)]).all(1))
        idx = idx[ok]
        if not len(idx):
            continue
        W.append(obs_windows(obs, To, idx)); c = act[np.maximum(idx - 1, 0)].astype(np.float64)
        C.append(np.where((idx == 0)[:, None], np.nan, c))
    if not W:
        return None, None
    W, C = np.concatenate(W), np.concatenate(C)
    if len(W) > max_states:
        sel = np.random.default_rng(0).choice(len(W), max_states, replace=False); W, C = W[sel], C[sel]
    return W, C


def _plan(adapter, sd, meta, W, C, bs=512):
    out = []
    for i in range(0, len(W), bs):
        w, c = W[i:i + bs], C[i:i + bs]
        first = np.isnan(c).any(1)
        a = np.empty((len(w), int(meta.get("chunk", 1)), c.shape[1]))
        if (~first).any():
            a[~first] = adapter.plan(sd, meta, w[~first], c[~first])
        if first.any():
            a[first] = adapter.plan(sd, meta, w[first], None)
        out.append(a)
    return np.concatenate(out)


def check(adapter, meta, sd_base, sd_cand, deploy_eps, train_eps=(), dt=None, limits=None, retention_max=None,
          delta_max=None, rate_max=None, range_margin=0.1, max_states=4000, slack=0.01):
    To, Ta = int(meta.get("n_obs_steps", 1)), int(meta.get("chunk", 1))
    rep = dict(checks={})
    tr_act = np.concatenate([e.arrays["action"] for e in train_eps]) if len(train_eps) else None
    if limits is None and tr_act is not None:
        lo, hi = np.nanmin(tr_act, 0), np.nanmax(tr_act, 0); span = hi - lo
        limits = [lo - range_margin * span, hi + range_margin * span]
    if dt is None:
        ts = [np.diff(e.arrays["t"]) for e in list(train_eps) + list(deploy_eps) if len(e.arrays["t"]) > 1]
        dt = float(np.median(np.concatenate(ts))) if ts else 1.0
    if rate_max is None and tr_act is not None:
        rate_max = 1.5 * max(float(np.nanmax(np.abs(np.diff(e.arrays["action"], axis=0)))) for e in train_eps if len(e.arrays["action"]) > 1) / dt
    sets = {"deploy": _states(deploy_eps, To, Ta, max_states)}
    if len(train_eps):
        sets["train"] = _states(train_eps, To, Ta, max_states)
    ok_all = True
    for name, (W, C) in sets.items():
        if W is None:
            continue
        a_c = _plan(adapter, sd_cand, meta, W, C); a_b = _plan(adapter, sd_base, meta, W, C)
        fin = bool(np.isfinite(a_c).all())
        d = np.abs(a_c - a_b); dmax = np.nanmax(d, axis=(0, 1)); dq = np.nanpercentile(d.max(1), [50, 95, 99], axis=0)
        r = dict(n_states=len(W), finite=fin, delta_max=dmax.round(5).tolist(), delta_p50_p95_p99=dq.round(5).tolist())
        rel = name == "deploy"
        if limits is not None:
            lo, hi = np.asarray(limits[0]), np.asarray(limits[1])
            nv = lambda a: int(((a < lo) | (a > hi)).any(2).sum())
            r["limit_violations"] = nv(a_c)
            if rel:
                r["limit_violations_base"] = nv(a_b); r["limits_ok"] = r["limit_violations"] <= r["limit_violations_base"] + slack * len(W)
            else:
                r["limits_ok"] = r["limit_violations"] == 0
        if rate_max is not None:
            rp = lambda a: float(np.percentile(np.abs(np.diff(a, axis=1)).max((1, 2)), 99)) / dt
            r["rate_p99"] = round(rp(a_c), 4)
            if rel:
                r["rate_p99_base"] = round(rp(a_b), 4); r["rate_ok"] = bool(r["rate_p99"] <= max(rate_max, r["rate_p99_base"]) * (1 + 1e-6))
            else:
                r["rate_ok"] = bool(r["rate_p99"] <= rate_max)
        if name == "train":
            rm = retention_max if retention_max is not None else (0.02 * (np.asarray(limits[1]) - np.asarray(limits[0])) if limits is not None else None)
            if rm is not None:
                r["retention_max"] = np.round(np.broadcast_to(rm, dmax.shape), 5).tolist()
                r["retention_ok"] = bool(np.all(dq[1] <= rm))       # 95th percentile of per-state max delta
        if name == "deploy" and delta_max is not None:
            r["delta_ok"] = bool(np.all(dmax <= delta_max))
        ok = fin and all(v for k, v in r.items() if k.endswith("_ok"))
        r["pass"] = ok; ok_all &= ok; rep["checks"][name] = r
    rep.update(dt=dt, rate_max=rate_max, limits=None if limits is None else [np.asarray(x).round(5).tolist() for x in limits])
    rep["pass"] = bool(ok_all and rep["checks"])
    return rep


def summary(rep):
    """Compact text view of a gate report."""
    L = [f"gate: {'PASS' if rep['pass'] else 'FAIL'}"]
    for name, r in rep["checks"].items():
        bits = [f"{k}={r[k]}" for k in ("finite", "limits_ok", "rate_ok", "retention_ok", "delta_ok") if k in r]
        extra = f"limit violations {r.get('limit_violations')}" + (f" (base {r['limit_violations_base']})" if "limit_violations_base" in r else "")
        extra += f", rate p99 {r.get('rate_p99')}" + (f" (base {r['rate_p99_base']})" if "rate_p99_base" in r else "")
        L.append(f"  {name} ({r['n_states']} states): {', '.join(bits)}; {extra}; max |delta vs base| {r['delta_max']}")
    return "\n".join(L)
