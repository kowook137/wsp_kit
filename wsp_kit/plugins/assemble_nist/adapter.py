"""AssembleNIST PPO actor adapter (kind "assemble_nist"): the SimBa actor of an AssembleNIST checkpoint (MuJoCo NIST Task
Board 1, Franka), deterministic (the Gaussian mean is executed). The forward pass lives in netsrc.py, which is also the
workspace copy (wslib/nistpolicy.py) and the cell-side loader's code, so the kit, the agent and the cell run the same
computation. Declarative extensions (ext.py: added blocks / widening / LoRA, zero-initialised = exact parent) are
supported under a parameter cap.

Kit model sd = the actor's tensors under their checkpoint names (norm.mean/var/count, log_std, actor.*) + the fixed
point-sample tables pts.part/fix/left/right (inputs of the point cloud; not editable: the deployed loader rebuilds them
from the meshes) [+ ext.* / lora.* / arch.json]. The critic is never imported.
Observation layouts: proprio frame F = 30 (released AssembleNIST) or 39 (wsp-obsx: + wrist F/T 6, gripper command 1,
finger velocities 2), detected from len(norm.mean) = 5F (and checked against args["obsx"]); obs = F + 17 channels.
Checkpoints trained on a task subset (e.g. L1 runs on R*/P*) carry point tables for their tasks only; pts.task_row maps
the global task index of the logs to the table row.
meta: kind, obs_dim F + 17, frame F, n_obs_steps 5, chunk 1, action_dim 8, train_tasks, ckpt_args (the checkpoint's "args",
JSON-sanitised), it, transitions, allow_ext, layout.

Checkpoints: import_checkpoint() takes the cell-side bundle written by nist_tb1/code/nist_kitlog.py bundle
(actor + point tables, no critic); an original checkpoint is refused, because the kit side has no mesh code to build
the point tables. export_checkpoint() writes a checkpoint that
assembly_policy.evaluate.TorchPolicy loads unchanged (same keys). An extended model is written with "wsp_args" instead
of "args" plus "wsp_ext" = {arch, params}, so that a loader without the hook (nist_tb1/code/wsp_nist/hook.py) fails
loudly instead of silently running the base network.
"""
from __future__ import annotations
import json, os
import numpy as np
import torch

from ...core.adapter import PolicyAdapter, register
from . import netsrc as N
from . import ext as E

HERE = os.path.dirname(os.path.abspath(__file__))
ACTOR_PREFIX = ("norm.", "log_std", "actor.")
PTS_KEYS = ("pts.part", "pts.fix", "pts.left", "pts.right", "pts.task_row", "pts.fix_pose")


def default_layout(frame=30, fixture=False):
    from ...core.episode import Layout
    return Layout([tuple(g) for g in N.obs_groups(frame, fixture)], [tuple(g) for g in N.ACTION_GROUPS], roles=N.roles(frame), limits={})


def _jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o) if isinstance(o, tuple) else str(o)))


@register("assemble_nist")
class AssembleNISTAdapter(PolicyAdapter):
    supports_ext = True

    # ---------------------------------------------------------------- I/O
    def import_checkpoint(self, path, layout=None, **kw):
        b = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(b, dict) or b.get("format") != "wsp_nist_bundle_v1":
            raise ValueError(f"{path}: not a wsp_nist bundle; make one on the cell side with "
                             "nist_tb1/code/nist_kitlog.py bundle --ckpt <checkpoint> --out <bundle.pt>")
        tt = list(b["train_tasks"])
        if any(t not in N.TASKS for t in tt):
            raise ValueError(f"unknown training tasks {tt}")
        sd = {k: v.clone() for k, v in b["actor"].items() if k.startswith(ACTOR_PREFIX)}
        for k in ("part", "fix", "left", "right"):
            sd[f"pts.{k}"] = b["tables"][k].clone().float()
        if "fix_pose" in b["tables"]:                    # nominal fixture poses (needed for logs with fixture-pose channels)
            sd["pts.fix_pose"] = torch.as_tensor(b["tables"]["fix_pose"], dtype=torch.float64).clone()
        if sd["pts.part"].shape[0] != len(tt):
            raise ValueError("point tables do not match the training task list")
        sd["pts.task_row"] = torch.tensor([tt.index(t) if t in tt else -1 for t in N.TASKS], dtype=torch.long)
        Fr = N.frame_of(sd)
        if Fr not in N.FRAMES or sd["actor.inp.weight"].shape[1] != 128 + N.HISTORY * Fr:
            raise ValueError(f"unsupported observation: norm.mean {tuple(sd['norm.mean'].shape)}, inp {tuple(sd['actor.inp.weight'].shape)}")
        obsx = (b["args"] or {}).get("obsx")
        if obsx is not None and int(obsx.get("frame", Fr)) != Fr:
            raise ValueError(f"args['obsx'] says frame {obsx.get('frame')}, the weights have {Fr}")
        from ...core.episode import Layout
        lay = layout if layout is not None else default_layout(Fr)
        lj = lay.to_json() if isinstance(lay, Layout) else lay
        D = sum(k for _, k in lj["obs_groups"])
        if N.layout_of_dim(D)[0] != Fr:
            raise ValueError(f"layout has {D} obs channels, not a layout for proprio frame {Fr}")
        if N.layout_of_dim(D)[1] and "pts.fix_pose" not in sd:
            raise ValueError("a layout with fixture-pose channels needs a bundle with nominal fixture poses (tables.fix_pose)")
        meta = dict(kind=self.kind, obs_dim=D, frame=Fr, n_obs_steps=N.HISTORY, chunk=1, action_dim=8, train_tasks=tt,
                    ckpt_args=_jsonable(b["args"]), it=b.get("it"), transitions=b.get("transitions"), allow_ext=True,
                    layout=lay.to_json() if isinstance(lay, Layout) else lay)
        return sd, meta

    def to_checkpoint(self, sd, meta):
        model = {k: v.clone() for k, v in sd.items() if k.startswith(ACTOR_PREFIX)}
        ck = dict(model=model, it=meta.get("it"), transitions=meta.get("transitions"))
        arch = E.get_arch(sd)
        if arch is None:
            ck["args"] = meta["ckpt_args"]
        else:
            ck["wsp_args"] = meta["ckpt_args"]
            ck["wsp_ext"] = dict(arch=arch, params={k: v.clone().float() for k, v in sd.items() if N.is_ext_key(k) and k != "arch.json"})
        return ck

    def export_checkpoint(self, sd, meta, path):
        torch.save(self.to_checkpoint(sd, meta), path)

    # ---------------------------------------------------------------- execution
    def plan(self, sd, meta, obs_window, carry=None, images=None):
        return N.plan(sd, obs_window, E)

    @torch.no_grad()
    def activations(self, sd, meta, obs_window, carry=None):
        """Internal signals [B, dim]: pts (point cloud), prop (normalised proprio), e1, e (point encoder), x, z0,
        b0_h / b1_h (1024-unit hidden of residual block 0/1), z1, z2, zl (after the final LayerNorm), mean (action)."""
        return N.trace(sd, obs_window, E)

    def normalizer(self, sd, meta):
        """Per obs channel (x_n = x * scale + offset) for the CURRENT frame's proprio part (RunningNorm of the last frame
        slot). The point-cloud pose inputs are not normalised by the policy: they get scale 0, offset 0, i.e. they are left
        out of the kit's secondary "normalised input outside [-1, 1]" check."""
        Fr = N.frame_of(sd); D = int(meta.get("obs_dim", N.obs_dim(Fr)))     # 63 with the fixture-pose channels (OOD layouts)
        mu = sd["norm.mean"].double().numpy()[-Fr:]; var = sd["norm.var"].double().numpy()[-Fr:]
        s = np.zeros(D); o = np.zeros(D)
        s[:Fr] = 1.0 / np.sqrt(var + 1e-5); o[:Fr] = -mu * s[:Fr]
        return {"obs": (s, o), "action": None}

    def n_params(self, sd):
        return int(sum(v.numel() for k, v in sd.items() if v.is_floating_point() and k.startswith(("actor.", "log_std"))
                       and not self.is_ext_key(k)))

    # ---------------------------------------------------------------- editing
    def is_ext_key(self, k):
        return N.is_ext_key(k)

    def validate_patch(self, sd0, sd1, meta, cap=None):
        for k in PTS_KEYS + ("norm.count",):
            if k in sd0 and (k not in sd1 or not torch.equal(sd0[k], sd1[k])):
                raise ValueError(f"{k} is fixed (the point-sample tables / normaliser count are not part of the deployed weights)")
        if "norm.var" in sd1 and not bool((sd1["norm.var"] > -1e-5).all()):
            raise ValueError("norm.var + 1e-5 must stay positive")
        return super().validate_patch(sd0, sd1, meta, cap)

    def validate_ext(self, sd, meta, cap):
        arch = E.get_arch(sd)
        if arch is None:
            if any(self.is_ext_key(k) for k in sd):
                raise ValueError("extension tensors without arch.json (use ext.set_arch)")
            return dict(added_params=0)
        if not meta.get("allow_ext", True):
            raise ValueError("architecture extensions are not enabled for this job")
        E.configure(N.frame_of(sd))
        E.validate(arch, sd, cap=cap)
        return dict(added_params=E.n_added(arch), arch=arch)

    def inspect(self, sd, meta):
        arch = E.get_arch(sd)
        r = {k: dict(shape=list(v.shape), mean=round(float(v.float().mean()), 6), std=round(float(v.float().std()), 6) if v.numel() > 1 else 0.0,
                     absmax=round(float(v.float().abs().max()), 6))
             for k, v in sd.items() if k != "arch.json" and not k.startswith("pts.")}
        out = dict(kind=self.kind, n_params=self.n_params(sd), tensors=r,
                   fixed_inputs={k: list(sd[k].shape) for k in PTS_KEYS if k in sd},
                   action_std=[round(float(x), 6) for x in sd["log_std"].clamp(np.log(1e-3), np.log(2.0)).exp()])
        if arch is not None:
            E.configure(N.frame_of(sd))
            out["extension"] = dict(arch=arch, added_params=E.n_added(arch))
        # input-group column norms of actor.inp (in normalised units): point features + proprio channel groups per frame
        W = sd["actor.inp.weight"].double(); Fr = N.frame_of(sd)
        g = {"point_features": round(float(W[:, :128].norm()), 4)}
        for fr in range(N.HISTORY):
            for name, sl in N.slices(Fr).items():
                if sl.stop <= Fr:
                    g[f"frame{fr - N.HISTORY + 1}.{name}"] = round(float(W[:, 128 + fr * Fr + sl.start: 128 + fr * Fr + sl.stop].norm()), 4)
        out["inp_input_group_col_norm"] = g
        return out

    # ---------------------------------------------------------------- what a repair agent gets
    def agent_files(self, sd, meta):
        src = open(os.path.join(HERE, "netsrc.py")).read()
        src += ("\n\nimport ext as _E  # noqa: E402  (wslib/ext.py)\n\n\n"
                "def load(path):\n    \"\"\"models/<name>.pt -> full state_dict (use with forward / plan / trace).\"\"\"\n    return load_sd(path)\n\n\n"
                "def run(path_or_sd, obs_window):\n    \"\"\"Actions [B, 8] of a model (path or state_dict) on obs windows [B, 5, F + 17].\"\"\"\n"
                "    sd = load_sd(path_or_sd) if isinstance(path_or_sd, str) else path_or_sd\n    return forward(sd, obs_window, _E)\n")
        return {"nistpolicy.py": src, "ext.py": open(E.__file__).read() + f"\n\nconfigure({N.frame_of(sd)})\n", "example_patch.py": EXAMPLE_PATCH,
                "example_ext_patch.py": EXAMPLE_EXT}

    def agent_net_doc(self, sd, meta):
        Fr = N.frame_of(sd)
        D = int(meta.get("obs_dim", N.obs_dim(Fr)))
        fixdoc = ("\n  The mating-geometry points are placed at the logged fixture pose (`fix_p`, `fix_q`): x' = R(fix_q) R_nom^T (x - p_nom)"
                  " + fix_p, with (p_nom, R_nom) = `pts.fix_pose`, the pose the table was sampled at.") if N.layout_of_dim(D)[1] else ""
        return NET_DOC % dict(n=self.n_params(sd) / 1e6, F=Fr, P=N.HISTORY * Fr, X=128 + N.HISTORY * Fr, D=D, FIXDOC=fixdoc,
                              nt=int((sd["pts.task_row"] >= 0).sum()) if "pts.task_row" in sd else 20,
                              scale=tuple(((meta.get("ckpt_args") or {}).get("env") or {}).get("action_scale_joints") or ()) or "(see the cell)")


NET_DOC = """## The policy (`models/base.pt`; exact forward pass in `wslib/nistpolicy.py`, extensions in `wslib/ext.py`)
A reinforcement-learned (PPO) actor, %(n).2f M parameters, run deterministically (its Gaussian mean is executed).
Once per control step (25 Hz) it maps the observation window (the last 5 logged `obs` rows of %(D)d channels, the first
row repeated at the episode start) to an 8-number action:
- **Point cloud** (from the current row only): fixed sample points on the movable part (128, part frame), on the
  mating geometry (128, world frame) and on the two fingers (32 + 32, opened by the `finger` widths), all transformed
  into the TCP frame with the logged poses (`tcp_p`, `tcp_R`, `part_p`, `part_q`, `finger`) and scaled x10 (dm), then
  flattened (960). The tables are the fixed tensors `pts.part` / `pts.fix` [%(nt)d trained tasks, 128, 3], `pts.left` /
  `pts.right` [32, 3]; `pts.task_row` maps the `task` channel to a table row. They are inputs, not weights, and cannot
  be edited.%(FIXDOC)s
- **Proprio history**: the first %(F)d channels of each of the 5 rows (%(P)d numbers), normalised
  (x - norm.mean) / sqrt(norm.var + 1e-5) and clipped to +-10 (`norm.mean`, `norm.var` [%(P)d] are editable).
- **SimBa actor**: e = ELU(enc.2(ELU(enc.0(points)))) (960 -> 256 -> 128); z0 = inp([e, proprio_n]) (%(X)d -> 256);
  two residual blocks z <- z + fc2(SiLU(fc1(LayerNorm(z)))) (256 -> 1024 -> 256); mean = head(LayerNorm(z)) (256 -> 8).
- **Action**: dq (7) = relative joint targets: the robot sets q_target = q + s_j * dq_j with
  s = %(scale)s rad per unit; grip (1): < -0.5 closes, > 0.5 opens, else holds the last
  command. A fixed joint PD tracks q_target (not part of the policy, not editable).
Use `wslib/nistpolicy.py` in your scripts: `load(path)` -> state_dict, `forward(sd, obs_window, E)` / `run(...)`
(actions [B, 8]), `trace(sd, obs_window, E)` (every internal node, incl. the 1024-unit block activations b0_h / b1_h),
`inputs(sd, obs_window)` (point cloud and raw proprio). Always evaluate batches of >= 4 rows (forward() pads): smaller
batches change the float rounding of the matrix products.
Editable: every `actor.*` tensor, `norm.mean`, `norm.var` (shapes fixed), `log_std` (only matters for sampling).
New structure: see Architecture extension (`wslib/ext.py`; nodes pts, prop, e1, e, x, z0, b0_h, z1, b1_h, z2, zl, mean)."""

EXAMPLE_PATCH = '''"""Example patch: a patch defines apply(sd) -> sd on the FULL state_dict. Edit values in closed form only."""


def apply(sd):
    sd = {k: v.clone() for k, v in sd.items()}
    # e.g. sd["actor.head.bias"][7] += 0.0      (gripper output)
    return sd
'''

EXAMPLE_EXT = '''"""Example extension patch: one extra residual branch (64 hidden units) from the normalised proprio and z2 to z2, last
layer zero, so the extended model is exactly its parent. Replace the zeros with your own closed-form solution to make
it do something (see ext.py for nodes, targets, LoRA)."""
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "wslib"))
import ext as E

ARCH = {"version": 1,
        "blocks": [{"name": "demo", "inputs": ["prop", "z2"], "layers": [["linear", 64], ["silu"], ["linear", 256]], "to": "z2", "mode": "add"}],
        "lora": []}


def apply(sd):
    sd = {k: v.clone() for k, v in sd.items()}
    sd.update(E.init_params(ARCH, seed=0))
    sd = E.set_arch(sd, ARCH)
    E.validate(ARCH, sd)
    return sd
'''
