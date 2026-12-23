"""Operating metrics: success rate, takt time (from timestamps), paired deltas, retention."""
from __future__ import annotations
from collections import Counter
import numpy as np


def summarize(outcomes, takts=None):
    lab = [o for o in outcomes if o is not None]
    s = np.array([o == "success" for o in lab], float)
    out = dict(n=len(outcomes), labelled=len(lab), success=round(float(s.mean()), 4) if len(s) else None,
               outcomes=dict(Counter(o if o is not None else "unlabelled" for o in outcomes)))
    if takts is not None:
        tk = np.array(takts, float); ok = np.array([o == "success" for o in outcomes])
        out["takt_mean"] = round(float(tk.mean()), 3) if len(tk) else None
        out["takt_success_mean"] = round(float(tk[ok].mean()), 3) if ok.any() else None
    return out


def paired(cand, base):
    """Paired success delta on the same episodes (same order)."""
    d = np.array([float(c == "success") - float(b == "success") for c, b in zip(cand, base)])
    return dict(n=len(d), delta=round(float(d.mean()), 4), se=round(float(d.std(ddof=1) / np.sqrt(len(d))), 4) if len(d) > 1 else None)


def episode_summary(episodes):
    return summarize([e.outcome for e in episodes], [e.takt for e in episodes])
