"""Policy adapter interface: everything the kit needs from a policy family, independent of task and robot.

A kit model = (sd, meta):
  sd    plain state_dict {name: tensor} -- the editable object (weights, normaliser, extension tensors + "arch.json")
  meta  JSON-able dict: kind (adapter name), layout (core.episode.Layout json), n_obs_steps, chunk (actions per plan),
        cfg (family hyper-parameters) and anything the family needs to rebuild the network.
Models are stored by core.store.ModelStore (<name>.pt = sd, <name>.json = meta + lineage).

Execution model (covers MLP, ACT, Diffusion, ODE, image policies):
  obs window  [B, To, D] low-dim observation frames (+ optional images {cam: [B, To, H, W, 3]})
  plan(...)   -> chunk [B, Ta, A] raw actions; `carry` = the last executed action (chunked/ODE policies continue from it)
  runtime()   -> object with reset() and step(obs, images=None) -> action, implementing chunking/ensembling exactly as
                 deployed. The robot-side controller (e.g. a joint tracker) is NOT part of the policy.
"""
from __future__ import annotations
import abc
import numpy as np
import torch

_REGISTRY = {}


def register(kind):
    def deco(cls):
        _REGISTRY[kind] = cls; cls.kind = kind
        return cls
    return deco


def get_adapter(kind):
    if kind not in _REGISTRY:
        import importlib
        importlib.import_module(f"wsp_kit.plugins.{kind}.adapter")
    return _REGISTRY[kind]()


class PolicyAdapter(abc.ABC):
    kind = "abstract"
    supports_ext = False          # declarative architecture extensions
    supports_images = False

    # ---- model I/O
    @abc.abstractmethod
    def import_checkpoint(self, path, **kw):
        """Foreign checkpoint (the training code's format) -> (sd, meta)."""

    def export_checkpoint(self, sd, meta, path):
        """(sd, meta) -> the deployment format of this family (default: the kit format)."""
        torch.save(dict(sd=sd, meta=meta), path)

    # ---- execution
    @abc.abstractmethod
    def plan(self, sd, meta, obs_window, carry=None, images=None):
        """obs_window [B, To, D] (numpy or tensor, raw units) -> chunk [B, Ta, A] numpy (raw units)."""

    def runtime(self, sd, meta):
        """Deployment runtime: chunk execution with carried state (default: plan every `chunk` steps)."""
        return ChunkRuntime(self, sd, meta)

    # ---- internals
    def normalizer(self, sd, meta):
        """{'obs': (scale, offset), 'action': (scale, offset)} with x_norm = x * scale + offset, or None."""
        return None

    def activations(self, sd, meta, obs_window, carry=None):
        """{name: [B, ...] tensor} of internal signals for analysis (default: none)."""
        return {}

    @abc.abstractmethod
    def inspect(self, sd, meta):
        """JSON-able summary: tensors (shape/stats), input-group weight norms, extension info."""

    def n_params(self, sd):
        return int(sum(v.numel() for k, v in sd.items() if v.is_floating_point() and not k.startswith("normalizer.")))

    # ---- editing
    def validate_patch(self, sd0, sd1, meta, cap=None):
        """Raise ValueError unless sd1 is an allowed edit of sd0: base tensors keep shape/dtype and are finite;
        new tensors only through a valid extension spec (if the family supports it) under `cap` added parameters."""
        for k, v in sd0.items():
            if self.supports_ext and self.is_ext_key(k):
                continue
            if k not in sd1 or sd1[k].shape != v.shape or sd1[k].dtype != v.dtype:
                raise ValueError(f"patch changed/removed tensor {k} (base tensors keep shape and dtype)")
            if sd1[k].is_floating_point() and not torch.isfinite(sd1[k]).all():
                raise ValueError(f"non-finite values in {k}")
        extra = set(sd1) - set(sd0)
        if not self.supports_ext:
            if extra:
                raise ValueError(f"patch added tensors {sorted(extra)[:5]} (this policy family has no extension support)")
            return dict(added_params=0)
        bad = [k for k in extra if not self.is_ext_key(k)]
        if bad:
            raise ValueError(f"patch added tensors that are not extension tensors: {sorted(bad)[:5]}")
        return self.validate_ext(sd1, meta, cap)

    def is_ext_key(self, k):
        return False

    def validate_ext(self, sd, meta, cap):
        return dict(added_params=0)

    def ext_cap(self, sd, frac=0.25):
        return int(frac * self.n_params({k: v for k, v in sd.items() if not self.is_ext_key(k)}))

    # ---- what a repair agent gets
    def agent_files(self, sd, meta):
        """{relative path: source text} copied into the agent workspace's wslib/ (a pure-torch forward etc.)."""
        return {}

    def agent_net_doc(self, sd, meta):
        """Markdown describing the network structure and the editable tensors (goes into TASK.md)."""
        return f"Policy family `{self.kind}`; see wslib/ for the forward pass."


class ChunkRuntime:
    """Generic chunk execution: plan from the last To frames every Ta steps, carry the last action."""

    def __init__(self, adapter, sd, meta):
        self.ad, self.sd, self.meta = adapter, sd, meta
        self.To, self.Ta = int(meta.get("n_obs_steps", 1)), int(meta.get("chunk", 1))
        self.reset()

    def reset(self):
        self.hist = []; self.chunk = None; self.k = self.Ta; self.carry = None

    def step(self, obs, images=None):
        self.hist.append(np.asarray(obs, np.float64)); self.hist = self.hist[-self.To:]
        if self.k >= self.Ta:
            h = [self.hist[0]] * (self.To - len(self.hist)) + self.hist
            carry = None if self.carry is None else np.asarray(self.carry)[None]
            self.chunk = self.ad.plan(self.sd, self.meta, np.stack(h)[None], carry, images)[0]; self.k = 0
        a = self.chunk[self.k]; self.k += 1; self.carry = a
        return a


def obs_windows(obs, To, idx):
    """Replicate-padded observation windows [len(idx), To, D] ending at the given step indices."""
    out = []
    for t in idx:
        out.append(np.stack([obs[max(0, t - j)] for j in range(To - 1, -1, -1)]))
    return np.stack(out)
