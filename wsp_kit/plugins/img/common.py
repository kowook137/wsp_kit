"""Image + state policy adapters (kinds "img_ode" and "img_act"): ODE-POLICY networks with one ResNet18 per camera
(GroupNorm, center crop in eval) + a 27-dim low-dim state, and an ODE or ACT action head. The forward pass lives in
netsrc.py, which is also the workspace copy (wslib/imgpolicy.py), so the kit and the agent run the same code.

meta: kind, base_kind ("ode" | "act"), cfg, obs_dim=27, n_obs_steps=2, chunk=8, cams, img_hw, crop, zero_keys,
      store_delta=True (versions are stored as deltas against their parent: the ResNets are 22 M of the 27 M parameters
      and are rarely edited), layout.
Images: plan(..., images={cam: [B, H, W, 3] uint8}) -- the current frame of each camera, as the deployed runtime
renders/captures it once per chunk. Episode logs carry them as img_<cam> [K, H, W, 3] + img_step [K].
"""
from __future__ import annotations
import os, shutil
import numpy as np
import torch

from ...core.adapter import PolicyAdapter, ChunkRuntime
from ..ode.adapter import THIRD   # noqa: F401  (puts ODE-POLICY on sys.path)
from . import netsrc as N
from ..ode import ext as E

HERE = os.path.dirname(os.path.abspath(__file__))


class ImgRuntime(ChunkRuntime):
    """Deployment runtime: plans once per chunk from the current images. `needs_images` tells the robot side when
    to capture (only at chunk starts)."""

    @property
    def needs_images(self):
        return self.k >= self.Ta

    def step(self, obs, images=None):
        if self.k >= self.Ta and images is None:
            raise ValueError("image policy: images are required at chunk starts")
        if images is not None:
            images = {c: np.asarray(v)[None] if np.asarray(v).ndim == 3 else np.asarray(v) for c, v in images.items()}
        return super().step(obs, images)


def configure_ext():
    """ext.py dims for the image ODE: a 'frame' is the encoder output [scene 512, wrist 512, state 27] = 1051."""
    E.configure(obs=2 * 512 + N.STATE_DIM, hid=512, cdim=512, pose=6, n_layers=4)


class ImgAdapter(PolicyAdapter):
    supports_images = True
    base_kind = None
    _cache = {}
    bs = 64

    def import_checkpoint(self, path, layout=None, **kw):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["kind"] == self.base_kind, (ck["kind"], self.base_kind)
        zero = {k: list(v.shape) for k, v in ck["state_dict"].items() if v.numel() == 0}
        sd = {k: v.clone() for k, v in ck["state_dict"].items() if v.numel() > 0}
        meta = dict(kind=self.kind, base_kind=self.base_kind, cfg=ck["cfg"], obs_dim=N.STATE_DIM, n_obs_steps=N.TO, chunk=N.TA,
                    action_dim=7, cams=list(N.CAMS), img_hw=[N.H, N.W], crop=list(N.CROP), zero_keys=zero, store_delta=True,
                    scene=ck.get("scene"), layout=layout.to_json() if layout is not None else None)
        return sd, meta

    def export_checkpoint(self, sd, meta, path):
        """-> the training code's checkpoint format (wap_img.core.save_img_policy), runnable by the cell. An extension
        travels as ck["arch"] + ck["ext_params"] (wap_img.core.load_img_policy attaches it with the same code)."""
        full = {k: torch.zeros(s) for k, s in meta.get("zero_keys", {}).items()}
        full.update({k: v for k, v in sd.items() if not N.is_ext_key(k)})
        ck = dict(kind=meta["base_kind"], cfg=meta["cfg"], scene=meta.get("scene"), obs_kind="img27+scene+wrist",
                  img_hw=meta["img_hw"], crop=meta["crop"], cams=meta["cams"], state_dict=full)
        if "arch.json" in sd:
            ck["arch"] = E.get_arch(sd); ck["ext_params"] = {k: v for k, v in sd.items() if N.is_ext_key(k) and k != "arch.json"}
        torch.save(ck, path)

    # ---- extensions (ODE only; enabled per job with meta["allow_ext"])
    @property
    def supports_ext(self):
        return self.base_kind == "ode"

    def is_ext_key(self, k):
        return N.is_ext_key(k)

    def validate_ext(self, sd, meta, cap):
        if not meta.get("allow_ext"):
            if any(N.is_ext_key(k) for k in sd):
                raise ValueError("architecture extensions are not enabled for this job")
            return dict(added_params=0)
        configure_ext()
        arch = E.get_arch(sd)
        if arch is None:
            if any(N.is_ext_key(k) for k in sd):
                raise ValueError("extension tensors without arch.json (use ext.set_arch)")
            return dict(added_params=0)
        E.validate(arch, sd, cap=cap)
        return dict(added_params=E.n_added(arch), arch=arch)

    def module(self, sd, meta):
        m = self._cache.get(id(sd))
        if m is None or m[0] is not sd:
            self._cache.clear()
            if "arch.json" in sd:
                configure_ext()
            m = self._cache[id(sd)] = (sd, N.module(sd, meta["base_kind"], meta["cfg"], meta.get("zero_keys"), E))
        return m[1]

    def runtime(self, sd, meta):
        return ImgRuntime(self, sd, meta)

    def plan(self, sd, meta, obs_window, carry=None, images=None):
        if images is None:
            raise ValueError("image policy: plan() needs images={cam: [B, H, W, 3] uint8}")
        m = self.module(sd, meta); W = np.asarray(obs_window); out = []
        for i in range(0, len(W), self.bs):
            im = {c: np.asarray(images[c])[i:i + self.bs] for c in N.CAMS}
            c = None if carry is None or meta["base_kind"] != "ode" else np.asarray(carry)[i:i + self.bs]
            out.append(N.plan(m, meta["base_kind"], W[i:i + self.bs], im, c))
        return np.concatenate(out)

    def normalizer(self, sd, meta):
        P = "normalizer.params_dict."
        return {"obs": (sd[P + "agent_pos.scale"].double().numpy(), sd[P + "agent_pos.offset"].double().numpy()),
                "action": (sd[P + "action.scale"][:6].double().numpy(), sd[P + "action.offset"][:6].double().numpy())}

    def inspect(self, sd, meta):
        groups = {}
        for k, v in sd.items():
            if not v.is_floating_point():
                continue
            parts = k.split(".")
            g = ".".join(parts[:3]) if k.startswith("obs_encoder.") else ".".join(parts[:2]) if k.startswith("normalizer.") else ".".join(parts[:-1])
            r = groups.setdefault(g, dict(n=0, sq=0.0, absmax=0.0))
            r["n"] += v.numel(); r["sq"] += float((v.double() ** 2).sum()); r["absmax"] = max(r["absmax"], float(v.abs().max()) if v.numel() else 0.0)
        out = {g: dict(n_params=r["n"], rms=round((r["sq"] / max(r["n"], 1)) ** 0.5, 6), absmax=round(r["absmax"], 6)) for g, r in groups.items()}
        return dict(kind=self.kind, n_params=self.n_params(sd), groups=out,
                    note="per-tensor shapes: load the model with wslib/imgpolicy.load_sd and print them")

    def agent_files(self, sd, meta):
        files = {"imgpolicy.py": open(os.path.join(HERE, "netsrc.py")).read()
                 + f"\n\nKIND = {meta['base_kind']!r}\nCFG = {meta['cfg']!r}\nZERO_KEYS = {meta.get('zero_keys', {})!r}\n\n\n"
                 + "def load(path):\n    \"\"\"models/<name>.pt -> network in eval mode (this policy's kind and config).\"\"\"\n"
                 + "    return module(load_sd(path), KIND, CFG, ZERO_KEYS)\n"}
        src = os.path.join(THIRD, "ode_policy")
        for root, dirs, fs in os.walk(src):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in fs:
                if f.endswith(".py"):
                    p = os.path.join(root, f)
                    files[os.path.join("ode_policy", os.path.relpath(p, src))] = open(p).read()
        files["example_patch.py"] = EXAMPLE_PATCH
        if meta.get("allow_ext") and meta["base_kind"] == "ode":
            configure_ext()
            files["ext.py"] = open(E.__file__).read() + f"\n\nconfigure(**{E.dims()!r})\n"
            files["example_ext_patch.py"] = EXAMPLE_EXT
            files["imgpolicy.py"] = files["imgpolicy.py"].replace(
                "    return module(load_sd(path), KIND, CFG, ZERO_KEYS)\n",
                "    import ext\n    return module(load_sd(path), KIND, CFG, ZERO_KEYS, ext)\n")
        return files

    def agent_net_doc(self, sd, meta):
        n = self.n_params(sd); ne = sum(v.numel() for k, v in sd.items() if k.startswith("obs_encoder."))
        head = ODE_DOC % dict(vel=meta["cfg"].get("vel_scale")) if meta["base_kind"] == "ode" else ACT_DOC
        doc = (NET_DOC % dict(n=n / 1e6, ne=ne / 1e6)) + "\n" + head
        if meta.get("allow_ext") and meta["base_kind"] == "ode":
            doc = doc.replace("Every tensor is editable (shapes fixed).", "Every base tensor is editable (base shapes fixed; new structure: see Architecture extension).")
            doc += "\n" + EXT_NODES_DOC
        return doc


NET_DOC = """## The policy (`models/base.pt`; exact forward pass in `wslib/imgpolicy.py`, on top of the original network source in `wslib/ode_policy/`)
An image + state imitation policy, %(n).1f M parameters. Once per chunk of 8 control steps (32 ms) it plans 8 joint
targets from:
- the last two state frames (27 channels each, the `obs` of the logs), normalised x = obs * s + o
  (`normalizer.params_dict.agent_pos.scale/offset`);
- the current frame of two RGB cameras, `scene` (fixed, looking at the work area) and `wrist` (moves with the tool),
  120x160 uint8 (exactly the `img_scene` / `img_wrist` arrays of the logs). Inside the network: center crop to 110x148,
  scaled to [-1, 1], one ResNet18 per camera (GroupNorm instead of BatchNorm, trained from scratch) -> 512 features each.
  The current frame fills both observation slots.
- Observation encoder output per frame = [scene 512, wrist 512, state 27] = 1051; two frames -> 2102 numbers
  (`obs_encoder` + flatten). The two ResNets are %(ne).1f M of the parameters.
The robot then tracks the targets with a fixed joint PD (not part of the policy, not editable).
Load and run it in your own scripts with `wslib/imgpolicy.py`: `load(path)`, `plan(...)`, `trace(...)` (forward hooks on
any submodule), `load_sd(path)` (models may be stored as deltas: always use it instead of torch.load).
Every tensor is editable (shapes fixed). grip_head.* and the 7th action entry are unused (no gripper)."""

ODE_DOC = """### Action head: neural ODE (`ode_policy/policies/ode/ode_image_policy.py`)
  hc = SiLU(cond_net.0(feat))  (2102 -> 512);  c = cond_net.2(hc)  (512 -> 512), fixed over the chunk
  vector field over the normalised joint-target state an (6 numbers): h0 = field.inp(an);
  h_{i+1} = h_i + SiLU(field.layers.i.lin(h_i) * (1 + g_i) + b_i), (g_i, b_i) = field.layers.i.film(c), i = 0..3;
  v = %(vel)r * field.out(h_4).  Euler, one step per control step: an_{k+1} = an_k + v(an_k, c), k = 0..7.
  an_0 = where the previous chunk ended (carried), or the measured q at the first chunk. a = (an - o_a) / s_a with
  s_a, o_a = normalizer.params_dict.action.scale/offset[:6] -> joint targets [rad]."""

ACT_DOC = """### Action head: ACT (`ode_policy/policies/act/act_shared_encoder_policy.py`, `.../act/detr/`)
  Transformer encoder-decoder (DETR-style) over the observation features; the decoder's 8 queries give the 8 normalised
  joint targets of the chunk (CVAE latent = 0 at inference), un-normalised with normalizer.params_dict.action[:6].
  No temporal ensembling: each chunk is executed open-loop for 8 steps, then the policy re-plans."""

EXT_NODES_DOC = """### Extension nodes for this image policy (`wslib/ext.py`, read its docstring for the format and the exact forward)
In ext.py's terms, an observation "frame" here is the encoder output of one frame, 1051 numbers =
[scene ResNet features 0..511, wrist ResNet features 512..1023, normalised state 1024..1050]:
  x_prev 1051, x_now 1051, x 2102 (= the cond_net input) -> hc_pre 512 -> hc 512 -> c 512; field nodes an 6, h0..h4 512,
  out 6 as documented in ext.py (x_prev / x_now / x / c are also readable from field-stage blocks).
Allowed: added MLP blocks (any depth/width within the cap: this is how a layer is added or an internal dimension is
widened), FiLM blocks, LoRA terms on cond_net.0, cond_net.2, field.inp, field.out, field.layers.<i>.lin/.film.
Base tensors (including the ResNets) stay editable in value. `wslib/imgpolicy.load()` runs extended models;
`wslib/example_ext_patch.py` shows a zero-initialised block (the extended model then equals its parent exactly)."""

EXAMPLE_EXT = '''"""Example extension patch: one residual MLP branch (64 hidden units) from the current frame's encoder features to the
condition c, last layer zero, so the extended model is exactly its parent. Replace the zeros with your own
closed-form solution to make it do something (see ext.py for nodes, targets, LoRA)."""
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "wslib"))
import ext as E

ARCH = {"version": 1,
        "blocks": [{"name": "demo", "inputs": ["x_now"], "layers": [["linear", 64], ["silu"], ["linear", 512]], "to": "c", "mode": "add"}],
        "lora": []}


def apply(sd):
    sd = {k: v.clone() for k, v in sd.items()}
    sd.update(E.init_params(ARCH, seed=0))
    sd = E.set_arch(sd, ARCH)
    E.validate(ARCH, sd)
    return sd
'''

EXAMPLE_PATCH = '''"""Example patch: scale one tensor. A patch defines apply(sd) -> sd on the FULL state_dict (the tool resolves deltas).
Edit values in closed form only (no gradient training)."""


def apply(sd):
    sd = {k: v.clone() for k, v in sd.items()}
    # e.g. sd["normalizer.params_dict.agent_pos.offset"][21:24] += 0.0
    return sd
'''
