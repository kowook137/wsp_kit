"""Failure signatures from episode logs alone (no simulator, no privileged state, labels optional).

Channel roles (Layout.roles) tell the generic code what a group means; anything missing is simply skipped:
  force (first 3 dims = force [N]), joint_velocity, ee_velocity (first 3 = linear), ee_position, target_position.
Reference statistics come from the original training dataset (what "normal" looks like), so thresholds are
relative, not task-specific constants.

Per episode -> dict of measurements + a set of tags (strings). A run (many episodes) -> tag prevalence, which is the
signature vector used for KB search (kb.store.search).
Tags:
  outcome:<label>             operator / detector label (absent if unlabelled)
  end:approach|end:contact    episode ended before / after the first contact
  force:peak_high             peak |F| above the training-data maximum
  force:none                  no contact at all
  motion:stall                speed below the training-data 5th-percentile moving speed for > stall_s while not done
  motion:oscillation          velocity sign-change rate above the training-data 99th percentile
  motion:runaway              speed above 1.5x the training-data maximum
  jam                         in contact, stalled and force above the training-data 95th percentile, for > jam_s
  takt:long                   duration above the training-data 95th percentile
  goal:far_end                final |ee - target| above the training-data 95th percentile of final distances
  ood:<group>                 input group outside the training-data range (see diagnose.ood) during the episode
"""
from __future__ import annotations
from collections import Counter
import numpy as np


def _grp(ep, layout, role, dims=None):
    g = layout.group_of_role(role)
    if g is None:
        return None
    x = ep.arrays["obs"][:, layout.obs_slices()[g]].astype(np.float64)
    return x[:, :dims] if dims else x


def _speed(ep, layout):
    v = _grp(ep, layout, "ee_velocity", 3)
    if v is None:
        v = _grp(ep, layout, "joint_velocity")
    return None if v is None else np.linalg.norm(v, axis=1), v


def _contact(F, thr):
    return np.linalg.norm(F, axis=1) > thr


def reference_stats(train_eps, layout):
    """Statistics of normal behaviour from the training dataset."""
    ref = {}
    sp = [_speed(e, layout) for e in train_eps]
    if sp and sp[0] is not None:
        s = np.concatenate([x[0] for x in sp])
        ref["speed_max"] = float(np.nanmax(s)); ref["speed_move_p5"] = float(np.nanpercentile(s[s > 0.05 * np.nanmax(s)], 5))
        rates = []
        for e, (_, v) in zip(train_eps, sp):
            dt = np.median(np.diff(e.arrays["t"])) if e.T > 1 else 1.0
            rates.append(_sign_rate(v, dt))
        ref["osc_rate_p99"] = float(np.nanpercentile(rates, 99))
    F = [_grp(e, layout, "force", 3) for e in train_eps]
    if F and F[0] is not None:
        f = np.linalg.norm(np.concatenate(F), axis=1)
        ref["force_floor"] = float(np.nanpercentile(f, 20)); ref["force_max"] = float(np.nanmax(f))
        thr = max(1.0, 3 * ref["force_floor"]); ref["contact_thr"] = thr
        fc = f[f > thr]; ref["force_contact_p95"] = float(np.nanpercentile(fc, 95)) if len(fc) else thr
    ref["takt_p95"] = float(np.percentile([e.takt for e in train_eps], 95)) if train_eps else None
    ee = [_grp(e, layout, "ee_position") for e in train_eps]; tg = [_grp(e, layout, "target_position") for e in train_eps]
    if ee and ee[0] is not None and tg[0] is not None:
        ref["goal_end_p95"] = float(np.percentile([np.linalg.norm(a[-1] - b[-1]) for a, b in zip(ee, tg)], 95))
    return ref


def _sign_rate(v, dt):
    """Mean sign changes per second over velocity components (ignores near-zero noise)."""
    if v is None or len(v) < 3:
        return 0.0
    big = np.abs(v) > 0.1 * (np.nanmax(np.abs(v), axis=0, keepdims=True) + 1e-12)
    s = np.sign(v) * big
    ch = ((s[1:] * s[:-1]) < 0).sum(0)
    return float(ch.mean() / (len(v) * dt))


def _longest(mask, dt):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0; best = max(best, cur)
    return best * dt


def episode_signature(ep, layout, ref, ood_flags=None, stall_s=0.5, jam_s=0.2):
    t = ep.arrays["t"]; dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    m = dict(id=ep.id, outcome=ep.outcome, takt=round(ep.takt, 3), steps=ep.T); tags = set()
    if ep.outcome is not None:
        tags.add(f"outcome:{ep.outcome}")
    F = _grp(ep, layout, "force", 3)
    contact = None
    if F is not None and "contact_thr" in ref:
        f = np.linalg.norm(F, axis=1); contact = _contact(F, ref["contact_thr"])
        m.update(F_peak=round(float(np.nanmax(f)), 2), contact_frac=round(float(contact.mean()), 3),
                 t_first_contact=round(float(t[np.argmax(contact)] - t[0]), 3) if contact.any() else None)
        if not contact.any():
            tags.add("force:none")
        if np.nanmax(f) > ref.get("force_max", np.inf):
            tags.add("force:peak_high")
        tags.add("end:contact" if contact.any() and contact[-max(1, len(contact) // 20):].any() else
                 ("end:approach" if not contact.any() else "end:contact_lost"))
    sp = _speed(ep, layout)
    if sp is not None and "speed_max" in ref:
        s, v = sp
        moving = ~np.zeros(len(s), bool)
        stall = s < ref["speed_move_p5"]
        m["stall_s_max"] = round(_longest(stall, dt), 3)
        if m["stall_s_max"] > stall_s and ep.outcome != "success":
            tags.add("motion:stall")
        rate = _sign_rate(v, dt); m["osc_rate"] = round(rate, 3)
        if rate > ref.get("osc_rate_p99", np.inf):
            tags.add("motion:oscillation")
        m["speed_max"] = round(float(np.nanmax(s)), 4)
        if np.nanmax(s) > 1.5 * ref["speed_max"]:
            tags.add("motion:runaway")
        if contact is not None:
            f = np.linalg.norm(F, axis=1)
            jam = contact & stall & (f > ref.get("force_contact_p95", np.inf))
            m["jam_s"] = round(_longest(jam, dt), 3)
            if m["jam_s"] > jam_s:
                tags.add("jam")
    if ref.get("takt_p95") and ep.takt > ref["takt_p95"]:
        tags.add("takt:long")
    ee, tg = _grp(ep, layout, "ee_position"), _grp(ep, layout, "target_position")
    if ee is not None and tg is not None:
        d = ee[-1] - tg[-1]; m["goal_end"] = [round(float(x), 4) for x in d]; m["goal_end_norm"] = round(float(np.linalg.norm(d)), 4)
        if ref.get("goal_end_p95") is not None and np.linalg.norm(d) > max(ref["goal_end_p95"] * 1.5, 1e-3):
            tags.add("goal:far_end")
    for g in (ood_flags or []):
        tags.add(f"ood:{g}")
    m["tags"] = sorted(tags)
    return m


def run_signature(eps, layout, ref, ood_by_ep=None):
    """Signature of a set of episodes: per-episode measurements + tag prevalence (fraction of episodes)."""
    per = [episode_signature(e, layout, ref, (ood_by_ep or {}).get(e.id)) for e in eps]
    c = Counter(t for p in per for t in p["tags"])
    prev = {k: round(v / max(1, len(per)), 3) for k, v in sorted(c.items(), key=lambda kv: -kv[1])}
    labelled = [p for p in per if p["outcome"] is not None]
    out = dict(n=len(per), labelled=len(labelled), tag_prevalence=prev, episodes=per)
    if labelled:
        fail = [p for p in labelled if p["outcome"] != "success"]; ok = [p for p in labelled if p["outcome"] == "success"]
        cf, cs = Counter(t for p in fail for t in p["tags"]), Counter(t for p in ok for t in p["tags"])
        out["failure_vs_success"] = {t: dict(failures=round(cf[t] / max(1, len(fail)), 3), successes=round(cs[t] / max(1, len(ok)), 3))
                                     for t in sorted(set(cf) | set(cs)) if not t.startswith("outcome:")}
    return out
