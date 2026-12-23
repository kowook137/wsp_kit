"""HDF5 episodes in the ACT / ALOHA layout: one file per episode (episode_<i>.hdf5) with
    /observations/qpos [T, n], /observations/qvel [T, n], optional /observations/effort, /observations/<other low-dim>,
    /observations/images/<cam> [T, H, W, 3] (not loaded; referenced), /action [T, m]
    optional attrs: sim (bool), success (bool) / dataset /success [T] or /reward
Timestamps: /observations/timestamp or /timestamp if present, else uniform at `fps` (default 50 Hz, ALOHA)."""
from __future__ import annotations
import pathlib
import numpy as np

from ..core.episode import Episode, Layout


def _files(path):
    p = pathlib.Path(path)
    if p.is_file():
        return [p]
    fs = sorted(p.glob("*.hdf5")) + sorted(p.glob("*.h5"))
    return sorted(fs, key=lambda f: (len(f.stem), f.stem))


def load(path, obs_keys=None, fps=50.0, max_episodes=None, roles=None, **_):
    import h5py
    eps, layout = [], None
    for f in _files(path):
        with h5py.File(f, "r") as h:
            ob = h["observations"]
            order = [str(x) for x in h.attrs["obs_keys"]] if "obs_keys" in h.attrs else None
            keys = obs_keys or order or [k for k in ob.keys() if k != "images" and isinstance(ob[k], h5py.Dataset) and ob[k].ndim == 2
                                and k != "timestamp"]
            obs = np.concatenate([np.asarray(ob[k], np.float32) for k in keys], 1)
            act = np.asarray(h["action"], np.float32)
            if "timestamp" in ob:
                t = np.asarray(ob["timestamp"], np.float64)
            elif "timestamp" in h:
                t = np.asarray(h["timestamp"], np.float64)
            else:
                t = np.arange(len(obs)) / fps
            outcome = None
            if "success" in h.attrs:
                outcome = "success" if bool(h.attrs["success"]) else "failure"
            elif "success" in h:
                outcome = "success" if np.asarray(h["success"])[-1] > 0.5 else "failure"
            cams = list(ob["images"].keys()) if "images" in ob else []
            lay = Layout([(k, ob[k].shape[1]) for k in keys], [("action", act.shape[1])], roles=roles or {})
            layout = layout or lay
            meta = dict(id=f.stem, outcome=outcome, label_source="dataset" if outcome else None, source="dataset", file=str(f),
                        images={c: dict(path=str(f), key=f"/observations/images/{c}") for c in cams},
                        sim=bool(h.attrs.get("sim", False)))
            extra = {}
            for k in h.keys():
                if k not in ("observations", "action", "timestamp", "success") and isinstance(h[k], h5py.Dataset) and h[k].shape[:1] == (len(obs),):
                    extra["extra." + k] = np.asarray(h[k])
            eps.append(Episode(meta, dict(t=t, obs=obs, action=act, **extra)))
        if max_episodes and len(eps) >= max_episodes:
            break
    return eps, layout


def save(path, episodes, layout):
    """Write episodes in this layout (used by the testbed to publish a training dataset)."""
    import h5py
    p = pathlib.Path(path); p.mkdir(parents=True, exist_ok=True)
    sl = layout.obs_slices()
    for i, ep in enumerate(episodes):
        with h5py.File(p / f"episode_{i}.hdf5", "w") as h:
            ob = h.create_group("observations")
            for g, s in sl.items():
                ob.create_dataset(g, data=ep.arrays["obs"][:, s])
            ob.create_dataset("timestamp", data=ep.arrays["t"])
            h.create_dataset("action", data=ep.arrays["action"])
            h.attrs["obs_keys"] = list(sl)
            if ep.outcome is not None:
                h.attrs["success"] = ep.outcome == "success"
            h.attrs["sim"] = ep.meta.get("source") == "sim"
