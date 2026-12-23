"""Standard episode log: the only way rollout data enters the kit (real robot or any simulator).

On disk, a log directory holds
    episodes.jsonl            one JSON line of metadata per episode (see Episode.meta)
    ep_<id>.npz               arrays of that episode
    layout.json               channel layout of `obs` and `action` (names, groups, roles) -- shared by all episodes

Arrays (T = number of policy steps):
    t        [T]      timestamps [s] (monotonic; takt is computed from these)
    obs      [T, D]   the policy observation exactly as the policy received it (low-dim part)
    action   [T, A]   what the policy commanded at each step (e.g. joint targets)
  optional:
    phase    [T] int  phase index per step (names in meta["phase_names"]); may come from the robot controller
    images   recorded by reference: meta["images"] = {camera: {"path": video or frame dir, "fps": ..}} (not copied)
    extra.*  anything else (e.g. policy internals: chunk_step, chunk_c ...)
Metadata:
    id, outcome (None if unlabelled | "success" | "failure" | "timeout" | "abort_<reason>" ...),
    label_source ("operator" | "detector:<name>" | None), model (name of the policy version that ran),
    request (id of the rollout request), source ("robot" | "sim" | "dataset"), notes (operator free text),
    interventions (count of human resets/rescues), started_at (ISO time) and any extra keys.
Outcome labels are optional: every diagnosis tool must work without them.
"""
from __future__ import annotations
import dataclasses, json, pathlib
import numpy as np

REQUIRED = ("t", "obs", "action")


@dataclasses.dataclass
class Layout:
    """Channel layout. groups: [(name, dim)] in order. roles: semantic hints used by the generic diagnosis
    (e.g. {"wrench": "force", "qd": "joint_velocity", "q": "joint_position", "tip_pos": "ee_position"})."""
    obs_groups: list
    action_groups: list
    roles: dict = dataclasses.field(default_factory=dict)
    limits: dict = dataclasses.field(default_factory=dict)      # optional {"action": [lo, hi], "qd_max": x, ...}

    @property
    def obs_names(self):
        return [f"{n}[{j}]" for n, k in self.obs_groups for j in range(k)]

    @property
    def action_names(self):
        return [f"{n}[{j}]" for n, k in self.action_groups for j in range(k)]

    def obs_slices(self):
        out, i = {}, 0
        for n, k in self.obs_groups:
            out[n] = slice(i, i + k); i += k
        return out

    def group_of_role(self, role):
        for g, r in self.roles.items():
            if r == role:
                return g
        return None

    def to_json(self):
        return dict(obs_groups=[list(x) for x in self.obs_groups], action_groups=[list(x) for x in self.action_groups],
                    roles=self.roles, limits=self.limits)

    @classmethod
    def from_json(cls, d):
        return cls([tuple(x) for x in d["obs_groups"]], [tuple(x) for x in d["action_groups"]], d.get("roles", {}), d.get("limits", {}))


@dataclasses.dataclass
class Episode:
    meta: dict
    arrays: dict

    @property
    def id(self):
        return self.meta["id"]

    @property
    def T(self):
        return len(self.arrays["t"])

    @property
    def takt(self):
        t = self.arrays["t"]
        return float(t[-1] - t[0]) if len(t) else 0.0

    @property
    def outcome(self):
        return self.meta.get("outcome")

    @property
    def success(self):
        o = self.outcome
        return None if o is None else o == "success"

    def validate(self, layout: Layout | None = None):
        for k in REQUIRED:
            if k not in self.arrays:
                raise ValueError(f"episode {self.meta.get('id')}: missing array {k}")
        T = len(self.arrays["t"])
        for k in ("obs", "action", "phase"):
            if k in self.arrays and len(self.arrays[k]) != T:
                raise ValueError(f"episode {self.id}: {k} has {len(self.arrays[k])} rows, t has {T}")
        if T > 1 and np.any(np.diff(self.arrays["t"]) < 0):
            raise ValueError(f"episode {self.id}: timestamps not monotonic")
        if layout is not None:
            if self.arrays["obs"].shape[1] != len(layout.obs_names):
                raise ValueError(f"episode {self.id}: obs dim {self.arrays['obs'].shape[1]} != layout {len(layout.obs_names)}")
            if self.arrays["action"].shape[1] != len(layout.action_names):
                raise ValueError(f"episode {self.id}: action dim {self.arrays['action'].shape[1]} != layout {len(layout.action_names)}")
        return self


class EpisodeLog:
    """A directory of episodes (append-only)."""

    def __init__(self, root):
        self.root = pathlib.Path(root)

    @property
    def layout(self) -> Layout | None:
        p = self.root / "layout.json"
        return Layout.from_json(json.loads(p.read_text())) if p.exists() else None

    def set_layout(self, layout: Layout):
        self.root.mkdir(parents=True, exist_ok=True)
        old = self.layout
        if old is not None and old.to_json() != layout.to_json():
            raise ValueError(f"{self.root}: layout differs from the existing one")
        (self.root / "layout.json").write_text(json.dumps(layout.to_json(), indent=1))

    def metas(self):
        p = self.root / "episodes.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []

    def append(self, ep: Episode):
        ep.validate(self.layout)
        self.root.mkdir(parents=True, exist_ok=True)
        if any(m["id"] == ep.id for m in self.metas()):
            raise ValueError(f"episode id {ep.id} already in {self.root}")
        np.savez_compressed(self.root / f"ep_{ep.id}.npz", **ep.arrays)
        with open(self.root / "episodes.jsonl", "a") as f:
            f.write(json.dumps(ep.meta, default=_json_default) + "\n")

    def load(self, ids=None, arrays=True):
        out = []
        for m in self.metas():
            if ids is not None and m["id"] not in ids:
                continue
            a = dict(np.load(self.root / f"ep_{m['id']}.npz")) if arrays else {}
            out.append(Episode(m, a))
        return out

    def __len__(self):
        return len(self.metas())

    def relabel(self, ep_id, outcome, source="operator"):
        """Set/replace an outcome label (operator or success detector)."""
        ms = self.metas()
        for m in ms:
            if m["id"] == ep_id:
                m["outcome"] = outcome; m["label_source"] = source
        (self.root / "episodes.jsonl").write_text("".join(json.dumps(m, default=_json_default) + "\n" for m in ms))


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load_logs(paths):
    """Several log dirs -> (episodes, layout). Layouts must agree."""
    eps, layout = [], None
    for p in paths if isinstance(paths, (list, tuple)) else [paths]:
        L = EpisodeLog(p)
        if layout is None:
            layout = L.layout
        elif L.layout is not None and L.layout.to_json() != layout.to_json():
            raise ValueError(f"layout mismatch in {p}")
        eps += L.load()
    return eps, layout
