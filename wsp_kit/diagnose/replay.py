"""Offline replay: re-run policies on RECORDED states (no robot, no simulator).

  fidelity(...)      does the base, re-planned on the logged observations, reproduce the logged actions? (checks that
                     the log, the adapter and the deployed model agree; a large error means the log is not usable for
                     screening or the deployed model is not the one you think)
  compare(...)       candidate vs base actions on the same recorded states: per-dimension |delta| statistics, split by
                     episode outcome / custom masks -- the offline screening step before any rollout request
  sensitivity(...)   counterfactual INPUT shift/mask on recorded states: how much the planned actions change when one
                     input channel/group is shifted or replaced by its training mean (which inputs drive the behaviour)
Caveat (state in reports): replay evaluates the policy on states the OLD policy visited; a changed policy will
visit other states, so replay screens and ranks candidates but does not predict success.
"""
from __future__ import annotations
import numpy as np

from ..core.adapter import obs_windows


def chunk_states(episodes, meta, every=None, max_states=3000, seed=0):
    """(W [N,To,D], carry [N,A] or NaN at episode start, rec [N,Ta,A] recorded actions, ep index [N], step [N])."""
    To, Ta = int(meta.get("n_obs_steps", 1)), int(meta.get("chunk", 1)); every = every or Ta
    W, C, R, E, S = [], [], [], [], []
    for k, ep in enumerate(episodes):
        obs, act = ep.arrays["obs"].astype(np.float64), ep.arrays["action"].astype(np.float64)
        idx = np.arange(0, len(obs) - Ta + 1, every)
        ok = np.isfinite(obs[idx]).all(1) & np.array([np.isfinite(act[max(i - 1, 0):i + Ta]).all() for i in idx], bool)
        idx = idx[ok]
        if not len(idx):
            continue
        W.append(obs_windows(obs, To, idx)); C.append(np.where((idx == 0)[:, None], np.nan, act[np.maximum(idx - 1, 0)]))
        R.append(np.stack([act[i:i + Ta] for i in idx])); E.append(np.full(len(idx), k)); S.append(idx)
    W, C, R, E, S = map(np.concatenate, (W, C, R, E, S))
    if len(W) > max_states:
        sel = np.sort(np.random.default_rng(seed).choice(len(W), max_states, replace=False)); W, C, R, E, S = W[sel], C[sel], R[sel], E[sel], S[sel]
    return W, C, R, E, S


def plan_batch(adapter, sd, meta, W, C, bs=512):
    from ..core.gate import _plan
    return _plan(adapter, sd, meta, W, C, bs)


def fidelity(adapter, sd, meta, episodes, **kw):
    W, C, R, E, S = chunk_states(episodes, meta, **kw)
    P = plan_batch(adapter, sd, meta, W, C)
    err = np.abs(P - R)
    return dict(n_states=len(W), mean_abs_err=err.mean((0, 1)).round(6).tolist(), p99_abs_err=np.percentile(err.max(1), 99, axis=0).round(6).tolist(),
                action_span=(np.nanmax(R, (0, 1)) - np.nanmin(R, (0, 1))).round(5).tolist())


def compare(adapter, meta, sd_base, sd_cand, episodes, groups=None, **kw):
    """groups: {name: predicate(episode) -> bool}; default: by outcome label (if any)."""
    W, C, R, E, S = chunk_states(episodes, meta, **kw)
    Pb, Pc = plan_batch(adapter, sd_base, meta, W, C), plan_batch(adapter, sd_cand, meta, W, C)
    d = np.abs(Pc - Pb).max(1)                                  # [N, A] max over the chunk
    groups = groups or {}
    if not groups:
        labs = sorted({str(e.outcome) for e in episodes})
        groups = {f"outcome={l}": (lambda e, l=l: str(e.outcome) == l) for l in labs}
    out = dict(n_states=len(W), finite=bool(np.isfinite(Pc).all()), all=_stats(d))
    for g, pred in groups.items():
        m = np.array([pred(episodes[k]) for k in E], bool)
        if m.any():
            out[g] = _stats(d[m])
    out["first_step_shift_mean"] = (Pc[:, 0] - Pb[:, 0]).mean(0).round(6).tolist()
    return out


def _stats(d):
    return dict(n=int(len(d)), mean=d.mean(0).round(6).tolist(), p95=np.percentile(d, 95, axis=0).round(6).tolist(), max=d.max(0).round(6).tolist())


def sensitivity(adapter, sd, meta, episodes, layout, shifts=None, masks=None, train_mean=None, **kw):
    """shifts: {"channel[j]": value}; masks: [group, ...] replaced by train_mean (vector over obs channels)."""
    W, C, R, E, S = chunk_states(episodes, meta, **kw)
    P0 = plan_batch(adapter, sd, meta, W, C)
    names, sl = layout.obs_names, layout.obs_slices(); out = {}
    for ch, val in (shifts or {}).items():
        W2 = W.copy(); W2[..., names.index(ch)] += val
        out[f"shift {ch}{val:+g}"] = _stats(np.abs(plan_batch(adapter, sd, meta, W2, C) - P0).max(1))
    for g in masks or []:
        W2 = W.copy(); W2[..., sl[g]] = train_mean[sl[g]]
        out[f"mask {g}"] = _stats(np.abs(plan_batch(adapter, sd, meta, W2, C) - P0).max(1))
    return out
