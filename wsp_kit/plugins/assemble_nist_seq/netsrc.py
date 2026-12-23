"""Multi-part (set-input) assembly policy: the exact deployed forward pass of the actor (used by the kit, copied to repair
workspaces as wslib/seqpolicy.py, and used by the cell-side loader for extended models). Pure torch.

Once per control step (25 Hz) the policy maps the observation window (the last 5 logged `obs` rows) to an 8-number
action (7 relative joint targets + gripper, as for the single-part policy):
  slot tokens  for each of the 3 part slots s: the part's surface points (128, from the part table of the slot's task,
               moved by the slot's part pose), the points of that part's fixture (128) and the gripper finger points
               (32 + 32), all in the TCP frame, x 10, flattened: tok_in [B, 3, 960]. Empty slots (mask 0) are zero.
  proprio      the first 39 channels of each of the 5 rows (195), normalised (x - norm.mean) / sqrt(norm.var + 1e-5),
               clipped to +-10.
  actor        tok   = ELU(enc.2(ELU(enc.0(tok_in))))                                  per slot, [B, 3, 128]
               pool: q = (pool.seed + pool.q_prop(prop_n)) split into 4 heads of 32; k = pool.k(tok), v = pool.v(tok)
                     (per head); logits = q.k / sqrt(32), empty slots -inf; w = softmax over slots (all-empty -> 0);
                     pooled = pool.out(sum_s w v)                                       [B, 128]
               x = [pooled, prop_n] (323) -> z0 = inp(x) -> 2 residual blocks z <- z + fc2(SiLU(fc1(LN(z))))
               -> mean = head(LN(z))                                                    [B, 8]
Observation row (75 numbers, OBS_GROUPS): the proprio frame (39: tcp_p 3, tcp_quat 4, tcp_lin 3, tcp_ang 3, q 7, finger 2,
prev_action 8, ft_force 3, ft_torque 3, grip_cmd 1, finger_vel 2), tcp_R 9, then per slot s = 0, 1, 2: s<s>_mask 1
(1 = a part is in this slot), s<s>_task 1 (part type, index into TASKS; -1 for an empty slot), s<s>_part_p 3,
s<s>_part_q 4 (wxyz). The slot order is fixed within an episode and arbitrary between episodes.
Numerics: forward() pads to >= 4 rows and runs on one torch thread (the cell evaluates the same way), so results are
bitwise the deployed ones.
"""
from __future__ import annotations
import os
import numpy as np
import torch
import torch.nn.functional as F

TASKS = ("R4", "R8", "R12", "R16", "P4", "P8", "P12", "P16", "Gs", "Gm", "Gl", "N4", "N8", "N12", "N16",
         "BNC", "DSUB", "RJ45", "USB", "WP")
FRAME_GROUPS = (("tcp_p", 3), ("tcp_quat", 4), ("tcp_lin", 3), ("tcp_ang", 3), ("q", 7), ("finger", 2), ("prev_action", 8),
                ("ft_force", 3), ("ft_torque", 3), ("grip_cmd", 1), ("finger_vel", 2))
K = 3
OBS_GROUPS = FRAME_GROUPS + (("tcp_R", 9),) + tuple(g for s in range(K) for g in
                                                     ((f"s{s}_mask", 1), (f"s{s}_task", 1), (f"s{s}_part_p", 3), (f"s{s}_part_q", 4)))
ACTION_GROUPS = (("dq", 7), ("grip", 1))
ROLES = {"q": "joint_position", "tcp_p": "ee_position", "tcp_lin": "ee_velocity", "ft_force": "force"}
FRAME, HISTORY, POINT_SCALE, MIN_BATCH, HEADS = 39, 5, 10.0, 4, 4


def _sl():
    out, i = {}, 0
    for n, k in OBS_GROUPS:
        out[n] = slice(i, i + k); i += k
    return out


SL = _sl()
OBS_DIM = sum(k for _, k in OBS_GROUPS)


def load_sd(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if "__wsp_delta__" in obj:
        sd = load_sd(os.path.join(os.path.dirname(path), obj["__wsp_delta__"]["parent"] + ".pt")); sd.update(obj["tensors"])
        return sd
    return obj


def is_ext_key(k):
    return k == "arch.json" or k.startswith(("ext.", "lora."))


def quat_to_mat_torch(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def slot_tokens(sd, task, mask, tcp_p, tcp_R, part_p, part_q, finger):
    """task long [B, K] (0 for empty slots), mask bool [B, K], tcp_p [B, 3], tcp_R [B, 3, 3], part_p [B, K, 3],
    part_q [B, K, 4], finger [B, 2] -> tok_in [B, K, 960] (empty slots zero)."""
    B, Kk = task.shape
    part, fix = sd["pts.part"].float(), sd["pts.fix"].float()
    left, right = sd["pts.left"].float(), sd["pts.right"].float()
    Rt = tcp_R.transpose(1, 2)
    q = torch.where(mask[..., None], part_q, torch.tensor([1.0, 0, 0, 0]))
    Rp = quat_to_mat_torch(q)
    pw = torch.einsum("bsij,bskj->bski", Rp, part[task]) + part_p[:, :, None]
    p_part = torch.einsum("bij,bskj->bski", Rt, pw - tcp_p[:, None, None])
    p_fix = torch.einsum("bij,bskj->bski", Rt, fix[task] - tcp_p[:, None, None])
    y = torch.zeros(B, 1, 3)
    y[:, 0, 1] = 1.0
    p_l = left[None] + y * finger[:, 0, None, None]
    p_r = right[None] - y * finger[:, 1, None, None]
    grip = torch.cat([p_l, p_r], 1)[:, None].expand(B, Kk, -1, -1)
    pts = torch.cat([p_part, p_fix, grip], 2) * POINT_SCALE
    return pts.reshape(B, Kk, -1) * mask[..., None]


def inputs(sd, obs_window):
    """obs window [B, 5, 75] -> (tok_in [B, 3, 960], mask [B, 3] bool, proprio [B, 195]) as the deployed policy builds them."""
    W = torch.as_tensor(np.asarray(obs_window), dtype=torch.float32)
    if W.shape[-1] != OBS_DIM:
        raise ValueError(f"obs has {W.shape[-1]} channels, expected {OBS_DIM}")
    cur = W[:, -1]; B = W.shape[0]
    mask = torch.stack([cur[:, SL[f"s{s}_mask"]][:, 0] > 0.5 for s in range(K)], 1)
    task = torch.stack([cur[:, SL[f"s{s}_task"]][:, 0].round().long() for s in range(K)], 1).clamp_min(0)
    part_p = torch.stack([cur[:, SL[f"s{s}_part_p"]] for s in range(K)], 1)
    part_q = torch.stack([cur[:, SL[f"s{s}_part_q"]] for s in range(K)], 1)
    tok_in = slot_tokens(sd, task, mask, cur[:, SL["tcp_p"]], cur[:, SL["tcp_R"]].reshape(B, 3, 3), part_p, part_q, cur[:, SL["finger"]])
    return tok_in, mask, W[:, :, :FRAME].reshape(B, HISTORY * FRAME)


def norm_prop(sd, prop, eps=1e-5, clip=10.0):
    return ((prop - sd["norm.mean"]) / torch.sqrt(sd["norm.var"] + eps)).clamp(-clip, clip)


def actor_forward(P, tok_in, mask, prop_n, arch=None, E=None, return_nodes=False, lin=None):
    """P(name) -> tensor ("actor.enc.0.weight", ...). Returns mean [B, 8] [, nodes]. nodes: tok [B, K, 128], q [B, H, 32],
    logits [B, H, K], attn [B, H, K] (pooling weight of each slot per head), pooled_v [B, 128] (before pool.out), pooled,
    prop, x, z0, b0_h, z1, b1_h, z2, zl, mean."""
    if lin is None:
        lin = (lambda name, x: F.linear(x, P(name + ".weight"), P(name + ".bias"))) if E is None else E.Runtime(arch, P, prop_n).lin
    blk = lambda n, t: n[t]
    n = {"prop": prop_n}
    tok = F.elu(lin("actor.enc.2", F.elu(lin("actor.enc.0", tok_in))))
    n["tok"] = tok
    B, Kk, D = tok.shape; dh = D // HEADS
    q = (P("actor.pool.seed") + lin("actor.pool.q_prop", prop_n)).view(B, HEADS, dh)
    k = lin("actor.pool.k", tok).view(B, Kk, HEADS, dh)
    v = lin("actor.pool.v", tok).view(B, Kk, HEADS, dh)
    logits = torch.einsum("bhd,bkhd->bhk", q, k) / dh ** 0.5
    logits = logits.masked_fill(~mask[:, None, :], float("-inf"))
    w = torch.nan_to_num(torch.softmax(logits, -1), nan=0.0)
    n.update(q=q, logits=logits, attn=w)
    n["pooled_v"] = torch.einsum("bhk,bkhd->bhd", w, v).reshape(B, D)
    n["pooled"] = lin("actor.pool.out", n["pooled_v"]); n["pooled"] = blk(n, "pooled")
    n["x"] = torch.cat([n["pooled"], prop_n], -1)
    n["z0"] = lin("actor.inp", n["x"]); n["z0"] = blk(n, "z0")
    z = n["z0"]
    for i in range(2):
        b = f"actor.blocks.{i}"
        h = F.silu(lin(b + ".fc1", F.layer_norm(z, (z.shape[-1],), P(b + ".ln.weight"), P(b + ".ln.bias"), 1e-5)))
        n[f"b{i}_h"] = h
        n[f"z{i + 1}"] = z + lin(b + ".fc2", h)
        z = n[f"z{i + 1}"] = blk(n, f"z{i + 1}")
    n["zl"] = F.layer_norm(z, (z.shape[-1],), P("actor.ln.weight"), P("actor.ln.bias"), 1e-5); n["zl"] = blk(n, "zl")
    n["mean"] = lin("actor.head", n["zl"]); n["mean"] = blk(n, "mean")
    return (n["mean"], n) if return_nodes else n["mean"]


@torch.no_grad()
def linear_table(sd):
    """[(linear name, in width, out width, per_slot)] of every Linear of the actor in forward order (probe forward)."""
    calls = []

    def rec(name, x):
        y = F.linear(x, sd[name + ".weight"], sd[name + ".bias"])
        calls.append((name, int(x.shape[-1]), int(y.shape[-1]), x.dim() == 3))
        return y
    B = MIN_BATCH; D = sd["actor.enc.0.weight"].shape[1]
    actor_forward(lambda k: sd[k], torch.zeros(B, K, D), torch.ones(B, K, dtype=torch.bool), torch.zeros(B, HISTORY * FRAME), lin=rec)
    return calls


@torch.no_grad()
def forward(sd, obs_window, E=None, return_nodes=False, mask_override=None):
    """Kit model + obs window [B, 5, 75] -> mean [B, 8] [, nodes]. mask_override: optional bool [B, 3] replacing the
    logged slot mask (e.g. to evaluate the network with some slots emptied)."""
    nt = torch.get_num_threads(); torch.set_num_threads(1)
    try:
        W = np.asarray(obs_window); B = len(W)
        if mask_override is not None:
            W = W.copy(); mo = np.asarray(mask_override, bool)
            for s in range(K):
                W[:, -1, SL[f"s{s}_mask"].start] = np.where(mo[:, s], W[:, -1, SL[f"s{s}_mask"].start], 0.0)
        if B < MIN_BATCH:
            W = np.concatenate([W, np.repeat(W[-1:], MIN_BATCH - B, 0)])
        arch = None
        if "arch.json" in sd:
            assert E is not None, "extended model: pass E = the ext module (wslib/ext.py)"
            arch = E.get_arch(sd)
            if not E.LINEARS:
                E.configure_linears(linear_table(sd), HISTORY * FRAME)
        tok_in, mask, prop = inputs(sd, W)
        out = actor_forward(lambda k: sd[k], tok_in, mask, norm_prop(sd, prop), arch, E if arch is not None else None, return_nodes)
        if return_nodes:
            return out[0][:B], {k: v[:B] for k, v in out[1].items()}
        return out[:B]
    finally:
        torch.set_num_threads(nt)


def plan(sd, obs_window, E=None):
    return forward(sd, obs_window, E).double().numpy()[:, None, :]


def trace(sd, obs_window, E=None):
    return forward(sd, obs_window, E, return_nodes=True)[1]
