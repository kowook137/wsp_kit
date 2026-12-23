"""Multi-part (TB1-Seq) set-input actor adapters: kind "assemble_nist_seq" (job kind E: existing parameters only) and
"assemble_nist_seq_eb" (job kind E+B: declared blocks / LoRA allowed under a parameter cap). The forward pass lives in
netsrc.py (= the workspace's wslib/seqpolicy.py and the cell loader's code).

Kit model sd = actor tensors under their checkpoint names (norm.mean/var/count, log_std, actor.enc.*, actor.pool.*,
actor.inp, actor.blocks.*, actor.ln, actor.head) + the fixed point tables pts.part / pts.fix [20 tasks, 128, 3],
pts.left / pts.right [32, 3] [+ ext.* / lora.* / arch.json]. The critic is never imported: it stays in an operator-side
file (meta["critic_file"]) and is only merged back by export_checkpoint (the seq evaluator loads the full
SetActorCritic state strictly).
meta: kind, obs_dim 75, n_obs_steps 5, chunk 1, action_dim 8, ckpt_args, it, transitions, critic_file,
reference_bundle (single-part actor bundle for slotcheck), layout.
Training-reference logs in the single-part layout (obs 56) are mapped onto the set layout by adapt_episodes (the part
in slot 0, the other slots empty), so the generic tools (diagnose, replay, gate) can use them.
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
PTS_KEYS = ("pts.part", "pts.fix", "pts.left", "pts.right")


def default_layout():
    from ...core.episode import Layout
    return Layout([tuple(g) for g in N.OBS_GROUPS], [tuple(g) for g in N.ACTION_GROUPS], roles=dict(N.ROLES), limits={})


def _jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o) if isinstance(o, tuple) else str(o)))


def single_to_seq(obs56):
    """Single-part observation rows [T, 56] (frame 39, tcp_R, part_p, part_q, task) -> set rows [T, 75] with the part in
    slot 0 and slots 1, 2 empty (mask 0, task -1, identity pose)."""
    o = np.asarray(obs56, np.float32); T = len(o); out = np.zeros((T, N.OBS_DIM), np.float32)
    out[:, :48] = o[:, :48]                                   # frame 39 + tcp_R 9
    S = N.SL
    out[:, S["s0_mask"]] = 1.0; out[:, S["s0_task"]] = o[:, 55:56]
    out[:, S["s0_part_p"]] = o[:, 48:51]; out[:, S["s0_part_q"]] = o[:, 51:55]
    for s in (1, 2):
        out[:, S[f"s{s}_task"]] = -1.0; out[:, S[f"s{s}_part_q"]] = [1, 0, 0, 0]
    return out


@register("assemble_nist_seq")
class SeqAdapter(PolicyAdapter):
    supports_ext = False
    job_kind = "E"

    # ---------------------------------------------------------------- I/O
    def import_checkpoint(self, path, layout=None, **kw):
        b = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(b, dict) or b.get("format") != "wsp_seq_bundle_v1":
            raise ValueError(f"{path}: not a wsp_seq bundle (nist_tb1/code/seq_kit.py base)")
        if tuple(b["train_tasks"]) != N.TASKS:
            raise ValueError("point tables must be indexed by the 20-task list")
        sd = {k: v.clone() for k, v in b["actor"].items() if k.startswith(ACTOR_PREFIX)}
        for k in ("part", "fix", "left", "right"):
            sd[f"pts.{k}"] = b["tables"][k].clone().float()
        lay = layout if layout is not None else default_layout()
        meta = dict(kind=self.kind, job_kind=self.job_kind, obs_dim=N.OBS_DIM, n_obs_steps=N.HISTORY, chunk=1, action_dim=8,
                    ckpt_args=_jsonable(b["args"]), it=b.get("it"), transitions=b.get("transitions"),
                    critic_file=kw.get("critic_file"), reference_bundle=kw.get("reference_bundle"),
                    layout=lay.to_json() if hasattr(lay, "to_json") else lay)
        return sd, meta

    def to_checkpoint(self, sd, meta):
        model = {k: v.clone() for k, v in sd.items() if k.startswith(ACTOR_PREFIX)}
        model.update(torch.load(meta["critic_file"], map_location="cpu", weights_only=True))     # operator-side critic
        ck = dict(model=model, it=meta.get("it"), transitions=meta.get("transitions"))
        arch = E.get_arch(sd)
        if arch is None:
            ck["args"] = meta["ckpt_args"]
        else:                            # no plain "args": a loader without the cell hook fails instead of running the base
            ck["wsp_args"] = meta["ckpt_args"]
            ck["wsp_ext"] = dict(arch=arch, params={k: v.clone().float() for k, v in sd.items() if N.is_ext_key(k) and k != "arch.json"})
        return ck

    def export_checkpoint(self, sd, meta, path):
        torch.save(self.to_checkpoint(sd, meta), path)

    # ---------------------------------------------------------------- execution
    def plan(self, sd, meta, obs_window, carry=None, images=None):
        W = np.asarray(obs_window)
        if W.shape[-1] == 56:
            W = np.stack([single_to_seq(w) for w in W])
        return N.plan(sd, W, E)

    @torch.no_grad()
    def activations(self, sd, meta, obs_window, carry=None):
        """tok [B, 3, 128] (slot embeddings), q, logits, attn [B, 4 heads, 3 slots] (pooling weights), pooled_v, pooled,
        prop, x, z0, b0_h, z1, b1_h, z2, zl, mean."""
        return N.trace(sd, obs_window, E)

    def adapt_episodes(self, eps, layout):
        """Single-part reference logs (obs 56) -> set layout (slot 0 = the part); other logs unchanged."""
        if layout is None or sum(k for _, k in layout.obs_groups) != 56:
            return eps, layout
        from ...core.episode import Episode
        out = [Episode(dict(e.meta), dict(e.arrays, obs=single_to_seq(e.arrays["obs"]))) for e in eps]
        return out, default_layout()

    def normalizer(self, sd, meta):
        mu = sd["norm.mean"].double().numpy()[-N.FRAME:]; var = sd["norm.var"].double().numpy()[-N.FRAME:]
        s = np.zeros(N.OBS_DIM); o = np.zeros(N.OBS_DIM)
        s[:N.FRAME] = 1.0 / np.sqrt(var + 1e-5); o[:N.FRAME] = -mu * s[:N.FRAME]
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
                raise ValueError(f"{k} is fixed (point tables / normaliser count are not editable weights)")
        if "norm.var" in sd1 and not bool((sd1["norm.var"] > -1e-5).all()):
            raise ValueError("norm.var + 1e-5 must stay positive")
        if not self.supports_ext:
            extra = sorted(set(sd1) - set(sd0))
            if extra or any(self.is_ext_key(k) for k in sd1):
                raise ValueError(f"edit scope of this job: existing parameters only (no added parameters, layers or blocks); "
                                 f"added: {extra[:5]}")
        return super().validate_patch(sd0, sd1, meta, cap)

    def validate_ext(self, sd, meta, cap):
        arch = E.get_arch(sd)
        if arch is None:
            if any(self.is_ext_key(k) for k in sd):
                raise ValueError("extension tensors without arch.json (use ext.set_arch)")
            return dict(added_params=0)
        E.configure_linears(N.linear_table(sd), N.HISTORY * N.FRAME)
        E.validate(arch, sd, cap=cap)
        return dict(added_params=E.n_added(arch), arch=arch)

    def inspect(self, sd, meta):
        r = {k: dict(shape=list(v.shape), mean=round(float(v.float().mean()), 6), std=round(float(v.float().std()), 6) if v.numel() > 1 else 0.0,
                     absmax=round(float(v.float().abs().max()), 6))
             for k, v in sd.items() if k != "arch.json" and not k.startswith("pts.")}
        out = dict(kind=self.kind, n_params=self.n_params(sd), tensors=r, fixed_inputs={k: list(sd[k].shape) for k in PTS_KEYS})
        arch = E.get_arch(sd)
        if arch is not None:
            E.configure_linears(N.linear_table(sd), N.HISTORY * N.FRAME)
            out["extension"] = dict(arch=arch, added_params=E.n_added(arch))
        return out

    # ---------------------------------------------------------------- single-slot equivalence (agent tool `slotcheck`)
    def slotcheck(self, sd, meta, eps, mode="nearest", max_states=4000, seed=0):
        """On logged states, keep ONE slot of the set observation (the others emptied) and compare the model's action
        with the single-part reference actor on that slot's part. mode: "nearest" (the occupied slot whose part is
        nearest to the TCP), "0" / "1" / "2" (that slot, states where it is occupied), "all" (every occupied slot).
        Uses only the logged observation. Returns max / p99 / median |delta a| and counts."""
        from ..assemble_nist import netsrc as NS, adapter as AS
        ref_sd, _ = AS.AssembleNISTAdapter().import_checkpoint(meta["reference_bundle"], layout=AS.default_layout(39))
        W, M, S1 = [], [], []
        for e in eps:
            o = e.arrays["obs"]
            if o.shape[1] != N.OBS_DIM:
                continue
            T = len(o)
            win = np.stack([np.stack([o[max(0, i - j)] for j in range(N.HISTORY - 1, -1, -1)]) for i in range(T)])
            cur = o
            occ = np.stack([cur[:, N.SL[f"s{s}_mask"]][:, 0] > 0.5 for s in range(N.K)], 1)
            pp = np.stack([cur[:, N.SL[f"s{s}_part_p"]] for s in range(N.K)], 1)
            dist = np.where(occ, np.linalg.norm(pp - cur[:, None, N.SL["tcp_p"]], axis=-1), np.inf)
            if mode == "nearest":
                picks = [[int(np.argmin(dist[i]))] for i in range(T)]
            elif mode == "all":
                picks = [list(np.nonzero(occ[i])[0]) for i in range(T)]
            else:
                picks = [[int(mode)] if occ[i, int(mode)] else [] for i in range(T)]
            for i in range(T):
                for s in picks[i]:
                    if not occ[i, s]:
                        continue
                    m = np.zeros(N.K, bool); m[s] = True
                    W.append(win[i]); M.append(m)
                    rows = win[i]                                     # single-part rows: frame 39, tcp_R, slot s pose, task
                    S1.append(np.concatenate([rows[:, :48], rows[:, N.SL[f"s{s}_part_p"]], rows[:, N.SL[f"s{s}_part_q"]],
                                              rows[:, N.SL[f"s{s}_task"]]], 1))
        if not W:
            return dict(n_states=0)
        idx = np.arange(len(W))
        if len(idx) > max_states:
            idx = np.sort(np.random.default_rng(seed).choice(len(idx), max_states, replace=False))
        W, M, S1 = np.stack(W)[idx], np.stack(M)[idx], np.stack(S1)[idx]
        a = np.concatenate([N.forward(sd, W[i:i + 512], E, mask_override=M[i:i + 512]).double().numpy() for i in range(0, len(W), 512)])
        r = np.concatenate([NS.forward(ref_sd, S1[i:i + 512]).double().numpy() for i in range(0, len(S1), 512)])
        d = np.abs(a - r).max(1)
        return dict(mode=mode, n_states=int(len(d)), max_abs_da=float(d.max()), p99_abs_da=float(np.percentile(d, 99)),
                    median_abs_da=float(np.median(d)), mean_abs_action=float(np.abs(r).mean()))

    # ---------------------------------------------------------------- what a repair agent gets
    def agent_files(self, sd, meta):
        src = open(os.path.join(HERE, "netsrc.py")).read()
        src += ("\n\ntry:\n    import ext as _E  # noqa: E402  (wslib/ext.py, jobs with added blocks)\nexcept ImportError:\n    _E = None\n\n\n"
                "def load(path):\n    return load_sd(path)\n\n\n"
                "def run(path_or_sd, obs_window, mask_override=None):\n    \"\"\"Actions [B, 8] of a model on obs windows [B, 5, 75].\"\"\"\n"
                "    sd = load_sd(path_or_sd) if isinstance(path_or_sd, str) else path_or_sd\n"
                "    return forward(sd, obs_window, _E, mask_override=mask_override)\n")
        files = {"seqpolicy.py": src, "example_patch.py": EXAMPLE_PATCH}
        if self.supports_ext:
            files["ext.py"] = open(E.__file__).read() + f"\n\nconfigure_linears({N.linear_table(sd)!r}, {N.HISTORY * N.FRAME})\n"
            files["example_ext_patch.py"] = EXAMPLE_EXT
        return files

    def ext_doc(self, sd, cap, frac):
        E.configure_linears(N.linear_table(sd), N.HISTORY * N.FRAME)
        return EXT_DOC % dict(CAP=cap, FRAC=int(100 * frac), NODES="\n".join(f"  {x}" for x in E.node_list()))

    def agent_net_doc(self, sd, meta):
        return NET_DOC % dict(n=self.n_params(sd) / 1e6)


@register("assemble_nist_seq_eb")
class SeqAdapterEB(SeqAdapter):
    supports_ext = True
    job_kind = "E+B"


NET_DOC = """## The policy (`models/base.pt`; exact forward pass in `wslib/seqpolicy.py`)
A reinforcement-learned actor with a set input, %(n).2f M parameters, run deterministically (its Gaussian mean is
executed). Once per control step (25 Hz) it maps the observation window (the last 5 logged `obs` rows of 75 channels,
the first row repeated at the episode start) to an 8-number action:
- **Slot tokens** (current row): for each of the 3 part slots, the part's surface points (128, from the fixed table
  `pts.part[task]`, moved by the slot's `part_p` / `part_q`), the points of that part's fixture (128, `pts.fix[task]`,
  world frame) and the gripper finger points (32 + 32, `pts.left` / `pts.right` opened by `finger`), all in the TCP
  frame (`tcp_p`, `tcp_R`), x 10, flattened to 960 numbers. Empty slots (`s<k>_mask` = 0) give a zero token. The tables
  are inputs, not weights, and cannot be edited.
- **Proprio history**: the first 39 channels of each of the 5 rows (195), normalised (x - norm.mean) /
  sqrt(norm.var + 1e-5) and clipped to +-10 (`norm.mean`, `norm.var` are editable).
- **Network**: per-slot encoder tok = ELU(enc.2(ELU(enc.0(token)))) (960 -> 256 -> 128, shared by the slots);
  multi-head attention pooling over the occupied slots (4 heads of 32): query = pool.seed + pool.q_prop(proprio_n),
  keys = pool.k(tok), values = pool.v(tok), softmax over slots (empty slots excluded), pooled = pool.out(weighted sum);
  z0 = inp([pooled, proprio_n]) (323 -> 256); two residual blocks z <- z + fc2(SiLU(fc1(LayerNorm(z))))
  (256 -> 1024 -> 256); mean = head(LayerNorm(z)) (256 -> 8).
- **Action**: dq (7) = relative joint targets (q_target = q + s_j * dq_j, s = (0.05, 0.05, 0.05, 0.06, 0.07, 0.1, 0.17)
  rad per unit); grip (1): < -0.5 closes, > 0.5 opens, else holds. A fixed joint PD tracks q_target.
Use `wslib/seqpolicy.py`: `load(path)`, `run(sd, obs_window[, mask_override])` (actions [B, 8]; mask_override [B, 3]
empties slots), `trace(sd, obs_window[, E])` (every internal node incl. the per-slot embeddings and the pooling weights
per head), `inputs(sd, obs_window)`. Batches are padded to >= 4 rows and run on one thread (deployed numerics).
Editable: every `actor.*` tensor, `norm.mean`, `norm.var`, `log_std` (only matters for sampling)."""

EXAMPLE_PATCH = '''"""Example patch: apply(sd) -> sd on the FULL state_dict. Existing tensors keep their shapes; derive values by hand."""


def apply(sd):
    sd = {k: v.clone() for k, v in sd.items()}
    # e.g. sd["actor.head.bias"][7] += 0.0
    return sd
'''

EXT_DOC = """## Architecture extension (allowed)
Besides editing values you may add blocks, declared (not coded) with `wslib/ext.py` (its docstring has the exact format
and forward). One rule: **attach point = the input or the output of any Linear module of the actor.** A block reads one
or more nodes and adds its output to one node; the nodes are the input and the output of every Linear module
("<linear>:in", "<linear>:out") and the normalised proprio vector ("prop"). A block that reads a per-slot node is
per-slot (shared weights, applied slot by slot) and writes to a per-slot node; a block that reads only global nodes
writes to a global node or to a per-slot node (same value for every slot). Every block starts with a zero output, so
the extended model starts equal to its parent. Block bodies: Linear, ReLU / SiLU / ELU / tanh / GELU / sigmoid,
LayerNorm. Added parameters <= %(CAP)d (%(FRAC)d%% of the base); base tensors keep their shapes.
Nodes (forward order; per-slot / global, width):
%(NODES)s"""

EXAMPLE_EXT = '''"""Example extension patch skeleton: fill ARCH["blocks"] following wslib/ext.py (nodes: ext.node_list()). With every
block's last layer at zero (init_params) the extended model equals its parent."""
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "wslib"))
import ext as E

ARCH = {"version": 2, "blocks": []}


def apply(sd):
    sd = {k: v.clone() for k, v in sd.items()}
    sd.update(E.init_params(ARCH, seed=0))
    sd = E.set_arch(sd, ARCH)
    E.validate(ARCH, sd)
    return sd
'''
