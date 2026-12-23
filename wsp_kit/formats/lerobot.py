"""LeRobot datasets (codebase v2.x: data/chunk-XXX/episode_XXXXXX.parquet + meta/info.json, videos/...).

Observation = concatenation of the chosen low-dim `observation.*` keys (default: all non-image float observation keys,
in info.json order); action = `action_key` (default: info["action_key"] -> "action.<key>", else the first action*).
Success label (optional): a per-frame key such as "succeed" / "next.success" (episode success = last frame > 0.5),
else None. Images are kept by reference (video path per camera). Read-only: nothing is written into the dataset.
"""
from __future__ import annotations
import json, pathlib
import numpy as np

from ..core.episode import Episode, Layout

SUCCESS_KEYS = ("succeed", "next.success", "success", "is_success")


def _feat(info):
    return info["features"]


def load(path, obs_keys=None, action_key=None, max_episodes=None, roles=None, **_):
    import pyarrow.parquet as pq
    root = pathlib.Path(path); info = json.loads((root / "meta" / "info.json").read_text()); F = _feat(info)
    flt = lambda k: F[k]["dtype"].startswith("float") and len(F[k]["shape"]) == 1
    if obs_keys is None:
        obs_keys = [k for k in F if k.startswith("observation.") and flt(k) and ".images." not in k]
    if action_key is None:
        ak = info.get("action_key")
        action_key = f"action.{ak}" if ak and f"action.{ak}" in F else next(k for k in F if k.startswith("action") and flt(k))
    cams = [k for k in F if F[k]["dtype"] in ("video", "image")]
    succ_key = next((k for k in SUCCESS_KEYS if k in F), None)
    gname = lambda k: k.replace("observation.", "").replace(".", "_")
    layout = Layout([(gname(k), F[k]["shape"][0]) for k in obs_keys], [(action_key.replace(".", "_"), F[action_key]["shape"][0])],
                    roles=roles or {})
    metas = {}
    if (root / "meta" / "episodes.jsonl").exists():
        for l in (root / "meta" / "episodes.jsonl").read_text().splitlines():
            if l.strip():
                m = json.loads(l); metas[m["episode_index"]] = m
    files = sorted((root / "data").glob("*/*.parquet"))
    eps = []
    for f in files:
        t = pq.read_table(f).to_pydict()
        for e in sorted(set(t["episode_index"])):
            idx = [i for i, x in enumerate(t["episode_index"]) if x == e]
            col = lambda k: np.array([t[k][i] for i in idx], np.float32).reshape(len(idx), -1)
            obs = np.concatenate([col(k) for k in obs_keys], 1)
            arr = dict(t=col("timestamp")[:, 0].astype(np.float64), obs=obs, action=col(action_key))
            outcome = None
            if succ_key:
                outcome = "success" if col(succ_key)[-1, 0] > 0.5 else "failure"
            m = metas.get(e, {})
            vid = {}
            for c in cams:
                vp = info.get("video_path", "")
                cand = list((root / "videos").glob(f"*/{c}/episode_{e:06d}.mp4"))
                vid[c] = dict(path=str(cand[0]) if cand else None, fps=info.get("fps"))
            meta = dict(id=f"{root.name}_{e}", outcome=outcome, label_source=("dataset:" + succ_key) if succ_key else None,
                        source="dataset", dataset=str(root), episode_index=int(e), split=m.get("split"), tasks=m.get("tasks"),
                        images=vid)
            eps.append(Episode(meta, arr))
            if max_episodes and len(eps) >= max_episodes:
                return eps, layout
    return eps, layout
